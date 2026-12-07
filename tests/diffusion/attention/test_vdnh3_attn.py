# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.attention.backends.vdnh3_attn import (
    VDNAttentionBackend,
    VDNAttentionImpl,
    VDNLayout,
    window_plan,
    windowed_attention,
)
from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _dense_mask(window: VDNLayout) -> torch.Tensor:
    """The documented window as a boolean [used, used] mask, built independently."""
    frame = torch.full((window.used,), -1)
    frame[window.video_start : window.video_end] = torch.arange(window.num_frames).repeat_interleave(
        window.tokens_per_frame
    )
    bounds = torch.tensor(window.window_bounds())
    q_frame, k_frame = frame[:, None], frame[None, :]
    lo, hi = bounds[q_frame.clamp(min=0), 0], bounds[q_frame.clamp(min=0), 1]
    keep = (q_frame < 0) | (k_frame < 0) | ((k_frame >= lo) & (k_frame <= hi))
    for anchor in window.dense_row_frames:
        keep |= q_frame == anchor
    for anchor in window.dense_column_frames:
        keep |= k_frame == anchor
    return keep


def _sdpa(q, k, v, mask=None):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
    return out.transpose(1, 2)


def test_vdn_backend_is_registered():
    assert DiffusionAttentionBackendEnum.VDNH3_ATTN.get_path().endswith("vdnh3_attn.VDNAttentionBackend")
    assert DiffusionAttentionBackendEnum.VDNH3_ATTN.get_class().supports_multi_doc_packed_varlen() is False


@pytest.mark.parametrize(
    ("provider", "sparsity", "fused_pool"),
    [("flash_attn", None, False), ("laser", None, False), ("eagle_bsa", None, False), ("eagle_bsa", 0.8, True)],
)
def test_vdn_provider_config_and_window_dispatch(monkeypatch, provider, sparsity, fused_pool):
    from vllm_omni.diffusion.attention.backends import vdnh3_attn, vdnh3_npu

    options = {"vdn_npu_provider": provider}
    if sparsity is not None:
        options["vdn_npu_sparsity"] = sparsity
    if fused_pool:
        options["vdn_npu_eagle_fused_pool"] = fused_pool
        options["vdn_npu_eagle_fused_postprocess"] = True
        options["vdn_npu_eagle_paged"] = True
        options["vdn_npu_eagle_pack_backend"] = "torch_npsd"
        options["vdn_npu_eagle_pack_q_view"] = True
        options["vdn_npu_eagle_mask_stats"] = True
        options["vdn_npu_eagle_require_paged"] = True
        options["vdn_npu_eagle_score_gather_once"] = True
    config = AttentionConfig(per_role={"minimax_h3": {"dit": {"backend": "VDNH3_ATTN", **options}}})
    spec, _ = config.resolve_with_source("minimax_h3.dit")
    assert spec.backend_kwargs() == options
    assert "npu" in VDNAttentionBackend.supported_platforms
    monkeypatch.setattr(vdnh3_attn.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(FlashAttentionImpl, "__init__", lambda self, **kw: vars(self).update(causal=False, **kw))
    impl = VDNAttentionImpl(num_heads=2, head_size=128, softmax_scale=0.125, backend_kwargs=spec.backend_kwargs())
    window = VDNLayout(5, 1, 2, 3, 1, 1, 1, 0)
    q = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    calls = []
    monkeypatch.setattr(vdnh3_npu, "vdn_window_attention_npu", lambda *args, **kw: calls.append((args, kw)) or q)
    gate = torch.ones(8, 2, dtype=torch.bfloat16) if fused_pool else None
    metadata = AttentionMetadata(extra={"vdn_window": window, "laser_input_scale": 8.0, "vdn_softmax_gate": gate})
    assert impl.forward_npu(q, q, q, metadata) is q
    args, kw = calls.pop()
    assert args[3] is window
    assert kw.pop("vdn_softmax_gate") is gate
    assert kw == dict(
        provider=provider,
        softmax_scale=0.125,
        laser_input_scale=8.0,
        sparsity=sparsity or 0.0,
        eagle_fused_pool=fused_pool,
        eagle_fused_postprocess=fused_pool,
        eagle_paged=fused_pool,
        eagle_pack_backend="torch_npsd" if fused_pool else "torch",
        eagle_pack_q_view=fused_pool,
        eagle_mask_stats=fused_pool,
        eagle_require_paged=fused_pool,
        eagle_score_gather_once=fused_pool,
    )
    dense_metadata = AttentionMetadata(extra={"valid_kv_length": 5})
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", lambda self, q, k, v, metadata: metadata)
    assert impl.forward_npu(q, q, q, dense_metadata) is dense_metadata
    assert not calls


@pytest.mark.parametrize(
    ("backend", "provider", "sparsity"),
    [
        ("FLASH_ATTN", "laser", None),
        ("VDNH3_ATTN", "unknown", None),
        ("VDNH3_ATTN", "laser", 0.8),
        ("VDNH3_ATTN", None, 0.8),
        ("VDNH3_ATTN", "eagle_bsa", float("nan")),
        ("VDNH3_ATTN", "eagle_bsa", True),
        ("VDNH3_ATTN", "eagle_bsa", 1.0),
        ("VDNH3_ATTN", "eagle_bsa", -0.1),
    ],
)
def test_vdn_invalid_provider_config(backend, provider, sparsity):
    with pytest.raises(ValueError, match="vdn_npu"):
        AttentionSpec(backend=backend, vdn_npu_provider=provider, vdn_npu_sparsity=sparsity)


@pytest.mark.parametrize(
    ("backend", "provider", "fused_pool"),
    [("FLASH_ATTN", "eagle_bsa", True), ("VDNH3_ATTN", "laser", True), ("VDNH3_ATTN", "eagle_bsa", "true")],
)
@pytest.mark.parametrize(
    "option",
    [
        "vdn_npu_eagle_fused_pool",
        "vdn_npu_eagle_fused_postprocess",
        "vdn_npu_eagle_paged",
        "vdn_npu_eagle_pack_q_view",
        "vdn_npu_eagle_mask_stats",
        "vdn_npu_eagle_require_paged",
        "vdn_npu_eagle_score_gather_once",
    ],
)
def test_vdn_invalid_eagle_fused_config(backend, provider, fused_pool, option):
    with pytest.raises(ValueError, match=option):
        AttentionSpec(backend=backend, vdn_npu_provider=provider, **{option: fused_pool})


@pytest.mark.parametrize(
    ("backend", "provider", "pack_backend"),
    [("FLASH_ATTN", "eagle_bsa", "torch"), ("VDNH3_ATTN", "laser", "torch"), ("VDNH3_ATTN", "eagle_bsa", "auto")],
)
def test_vdn_invalid_eagle_pack_backend(backend, provider, pack_backend):
    with pytest.raises(ValueError, match="vdn_npu_eagle_pack_backend"):
        AttentionSpec(backend=backend, vdn_npu_provider=provider, vdn_npu_eagle_pack_backend=pack_backend)


def test_vdn_strict_paging_requires_paged_consumer():
    with pytest.raises(ValueError, match="vdn_npu_eagle_require_paged requires"):
        AttentionSpec(backend="VDNH3_ATTN", vdn_npu_provider="eagle_bsa", vdn_npu_eagle_require_paged=True)


@pytest.mark.parametrize("frames", [6, 21])
def test_flash_npu_uses_only_valid_window_keys(monkeypatch, frames):
    from vllm_omni.diffusion.attention.backends import vdnh3_attn

    monkeypatch.setattr(vdnh3_attn.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    lengths = []

    def fusion(q, k, v, **kw):
        assert kw["input_layout"] == "BSND"
        assert kw["head_num"] == 2 and kw["scale"] == 0.125
        assert kw["sparse_mode"] == 0 and kw["atten_mask"] is None and kw["keep_prob"] == 1.0
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (q, k, v))
        lengths.append((q.shape[1], k.shape[1]))
        return (
            F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v)), scale=0.125)
            .transpose(1, 2)
            .bfloat16(),
        )

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=fusion))
    impl = VDNAttentionImpl(
        num_heads=2, head_size=128, softmax_scale=0.125, backend_kwargs={"vdn_npu_provider": "flash_attn"}
    )
    window = VDNLayout(7 + frames * 2, 2, 5, frames, 1, 2, 5, 1)
    q, k, v = [torch.randn(1, window.used + 3, 2, 128).bfloat16() for _ in range(3)]
    actual = impl.forward(q, k, v, AttentionMetadata(extra={"vdn_window": window}))
    expected = (
        F.scaled_dot_product_attention(
            *(t[:, : window.used].transpose(1, 2).float() for t in (q, k, v)),
            attn_mask=_dense_mask(window),
            scale=0.125,
        )
        .transpose(1, 2)
        .bfloat16()
    )
    torch.testing.assert_close(actual[:, : window.used], expected)
    assert not actual[:, window.used :].count_nonzero()
    if frames == 6:
        assert lengths == [(window.used, window.used)]
    else:
        assert any(sq != skv and skv < window.used for sq, skv in lengths)


@pytest.mark.parametrize("anchor_frames", ["none", "columns", "rows", "both"])
@pytest.mark.parametrize(("chunk", "radius"), [(3, 1), (0, 1), (2, 0)])
def test_vdn_window_matches_dense_mask(anchor_frames, chunk, radius):
    torch.manual_seed(0)
    # [text 5 | audio 4 | 9 frames of 2x3 | 7 padding rows]
    window = VDNLayout(
        used=63,
        text_len=5,
        video_start=9,
        num_frames=9,
        frame_height=2,
        frame_width=3,
        chunk=chunk,
        radius=radius,
        anchor_frames=anchor_frames,
    )
    q, k, v = (torch.randn(1, 70, 2, 8) for _ in range(3))
    out = windowed_attention(q, k, v, window, _sdpa)
    used = window.used
    ref = _sdpa(q[:, :used], k[:, :used], v[:, :used], _dense_mask(window))
    torch.testing.assert_close(out[:, :used], ref, atol=1e-5, rtol=1e-5)
    assert torch.all(out[:, used:] == 0)
    # Anything narrower than the clip is genuinely sparse.
    assert not torch.allclose(ref, _sdpa(q[:, :used], k[:, :used], v[:, :used]), atol=1e-3)


def test_vdn_window_full_cover_is_one_dense_call():
    window = VDNLayout(
        used=20, text_len=2, video_start=4, num_frames=4, frame_height=2, frame_width=2, chunk=0, radius=3
    )
    assert window.full_cover
    assert window_plan(window, torch.device("cpu")) == ((0, 20, None),)


def test_vdn_window_rejects_inconsistent_layout():
    with pytest.raises(ValueError, match="invalid VDN layout"):
        VDNLayout(used=10, text_len=0, video_start=4, num_frames=4, frame_height=2, frame_width=2, chunk=0, radius=1)


def test_vdnh3_attn_does_not_inherit_flash_attn_capabilities():
    context = ExecutionContext(platform="cuda", kernel_variant="fa4", dtype="bfloat16", causal=False)
    result = VDNAttentionBackend.resolve_capabilities(context)
    assert result.backend == "VDNH3_ATTN"
    assert result.support.status is SupportStatus.UNMIGRATED
