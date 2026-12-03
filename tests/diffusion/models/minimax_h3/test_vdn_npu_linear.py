# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.models.minimax_h3 import vdnh3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _LocalLinear(nn.Linear):
    """One rank of an unquantized vLLM linear, without a distributed engine."""

    def forward(self, x):
        return super().forward(x), None


@pytest.fixture
def local_projections(monkeypatch):
    def local_linear(in_features, out_features, *, bias=False, prefix):
        return _LocalLinear(in_features, out_features, bias=bias, dtype=torch.bfloat16)

    monkeypatch.setattr(vdnh3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vdnh3, "_column", local_linear)
    monkeypatch.setattr(vdnh3, "_replicated", local_linear)


@pytest.mark.cpu
@pytest.mark.parametrize("text_len", [0, 3])
def test_npu_frontend_receives_only_target_video_and_prompt_rows(monkeypatch, local_projections, text_len):
    # A CPU recording frontend exercises the integration through the ordinary branch forward.
    heads, dim = 2, 128
    hidden = heads * dim
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    frontend = Mock()
    monkeypatch.setattr(vdnh3, "_load_npu_vdn_frontend", lambda: frontend)
    config = vdnh3.VDNConfig(2, 1, "both", True, True, "alpha", ("k", "v"))
    branch = vdnh3.VDNLinearBranch(hidden, heads, dim, config, prefix="test")
    window = VDNLayout(82, text_len, 8, 12, 2, 3, 2, 1, "both")
    # Typical TP-local q/k/v are noncontiguous views into one packed projection.
    q, k, v = torch.randn(85, 3, heads, dim, dtype=torch.bfloat16).unbind(1)
    x = torch.randn(85, hidden, dtype=torch.bfloat16)
    beta_logits = torch.randn(85, heads, dtype=torch.bfloat16)
    readout = torch.randn(10, heads, 6, dim, dtype=torch.bfloat16)
    frontend.return_value = readout
    monkeypatch.setattr(branch.beta_proj, "forward", lambda x: (beta_logits, None))
    monkeypatch.setattr(branch.output_gate, "forward", lambda x: torch.full_like(x, 0.25))
    branch.norm.weight.data.fill_(0.75)

    with torch.inference_mode():
        rows, output = branch(x, q, k, v, window)

    assert rows == slice(14, 74)
    (qf, kf, vf, beta, bounds), kwargs = frontend.call_args
    for raw, packed in zip((q, k, v), (qf, kf, vf), strict=True):
        torch.testing.assert_close(packed.transpose(1, 2).reshape(-1, heads, dim), raw[rows])
        assert packed.transpose(1, 2).is_contiguous()
    assert beta.is_contiguous()
    torch.testing.assert_close(beta, beta_logits.sigmoid()[rows].reshape(10, 6, heads).transpose(1, 2))
    assert bounds.device.type == "cpu" and bounds.dtype == torch.int64
    assert bounds.tolist() == [[max(0, lo - 1), min(9, hi - 1)] for lo, hi in window.window_bounds()[1:-1]]
    torch.testing.assert_close(kwargs["frame_mean"], x[rows].view(10, 6, -1).float().mean(1))
    assert kwargs["frame_size"] == (2, 3)
    for name in ("k", "v"):
        spatial, temporal = kwargs["short_conv"][name]
        assert spatial is getattr(branch.short_conv, f"{name}_sp").weight
        weight = getattr(branch.short_conv, f"{name}_tm").weight
        assert temporal.shape == (hidden, 5) and temporal.data_ptr() == weight.data_ptr()
    assert kwargs["down_weight"] is branch.alpha.down.weight
    assert kwargs["up_weight"] is branch.alpha.up.weight
    assert kwargs["dt_bias"] is branch.alpha.dt_bias
    assert kwargs["a_log"] is branch.alpha.A_log
    if text_len:
        for name, expected in (("text_k", k), ("text_v", v), ("text_beta", beta_logits.sigmoid())):
            torch.testing.assert_close(kwargs[name], expected[:text_len])
    else:
        assert all(kwargs.get(key) is None for key in ("text_k", "text_v", "text_beta"))
    expected = readout.float()
    expected *= torch.rsqrt(expected.square().mean(-1, keepdim=True) + 1e-6) * 0.75 * 0.25
    torch.testing.assert_close(output, expected.transpose(1, 2).reshape(60, hidden).bfloat16())


@pytest.mark.cpu
@pytest.mark.parametrize(("bridge", "dim"), [("none", 128), ("alpha", 64)])
def test_unsupported_npu_vdn_contract_fails_at_initialization(monkeypatch, bridge, dim):
    monkeypatch.setattr(vdnh3.current_omni_platform, "is_npu", lambda: True)
    config = vdnh3.VDNConfig(5, 1, "both", True, True, bridge, ("k", "v"))
    with pytest.raises(ValueError, match="alpha.*128"):
        vdnh3.VDNLinearBranch(128, 1, dim, config, prefix="test")


@pytest.mark.A2
def test_npu_linear_branch_matches_torch_reference(monkeypatch, local_projections):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "910B" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 910B")
    monkeypatch.setattr(torch.npu.conv, "allow_hf32", False)
    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", False)
    rng = torch.Generator().manual_seed(98513)
    heads, dim, hidden = 1, 128, 128
    config = vdnh3.VDNConfig(2, 1, "both", True, True, "alpha", ("k", "v"))
    branch = vdnh3.VDNLinearBranch(hidden, heads, dim, config, prefix="test")
    with torch.no_grad():
        for parameter in branch.parameters():
            parameter.normal_(0, 0.1, generator=rng)
        branch.norm.weight.fill_(1.0)
    reference = copy.deepcopy(branch)
    reference._npu_frontend = None
    window = VDNLayout(82, 3, 8, 12, 2, 3, 2, 1, "both")
    x = torch.randn(85, hidden, generator=rng, dtype=torch.bfloat16)
    qkv = torch.randn(85, 3, heads, dim, generator=rng, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_rows, expected = reference(x, *qkv.unbind(1), window)
        rows, actual = branch.to("npu")(x.to("npu"), *qkv.to("npu").unbind(1), window)
    assert rows == ref_rows
    error = (actual.float().cpu() - expected.float()).norm() / expected.float().norm()
    assert error < 0.03
