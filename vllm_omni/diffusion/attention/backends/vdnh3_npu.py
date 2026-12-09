# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend providers for the VDN window softmax branch."""

import atexit
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan, windowed_attention
from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import _pool
from vllm_omni.diffusion.attention.ops.vdn_eagle_postprocess import (
    EaglePackedOutput,
    EagleRestorePlan,
    plan_eagle_restore,
    postprocess_eagle,
    restore_eagle_reference,
    restore_paged_eagle_gather,
)
from vllm_omni.diffusion.attention.ops.vdn_eagle_preprocess import BLOCK_SIZE as _EAGLE_BLOCK_SIZE
from vllm_omni.diffusion.attention.ops.vdn_eagle_preprocess import (
    EaglePreprocessPlan,
    eagle_grouped_score,
    eagle_pool_blocks,
    eagle_preprocess_npu_supported,
    eagle_select_mask,
    pack_eagle_qkv,
    plan_eagle_preprocess,
)
from vllm_omni.diffusion.attention.ops.vdn_eagle_rf import (
    eagle_rf_jobs,
    triton_eagle_grouped_score,
    triton_eagle_select,
)

logger = init_logger(__name__)
_LASER_ALIGNMENT = 256
_LASER_FULL_LENGTH = 2**31 - 1
_LASER_MAX_RETRIES = 4
_EAGLE_ENGAGEMENT: ContextVar[Counter[str] | None] = ContextVar("vdn_eagle_engagement", default=None)


@contextmanager
def log_eagle_engagement(steps: int) -> Iterator[None]:
    """Log successful Eagle dispatches for one full denoise pass."""
    counts = Counter(pack=0, pool=0, score=0, select=0, paged_bsa=0, per_window_bsa=0, restore=0, paged_fallback=0)
    token = _EAGLE_ENGAGEMENT.set(counts)
    try:
        yield
        logger.info("VDN Eagle engagement %s", json.dumps({"denoise_steps": steps, **counts}, sort_keys=True))
    finally:
        _EAGLE_ENGAGEMENT.reset(token)


def _record_eagle_engagement(*operations: str) -> None:
    counts = _EAGLE_ENGAGEMENT.get()
    if counts is not None:
        counts.update(operations)


@lru_cache(maxsize=16)
def _eagle_preprocess_plan(window: VDNLayout, device: torch.device, paged: bool = False) -> EaglePreprocessPlan | None:
    windows = window_plan(window, torch.device("cpu"), paged=paged)
    full_cover = window.full_cover
    full_jobs = (
        {
            i
            for i, (start, _, _) in enumerate(windows)
            if full_cover or start < window.video_start or start >= window.video_end
        }
        if paged
        else None
    )
    return plan_eagle_preprocess(
        windows,
        window.used,
        device,
        partial(_eagle_protection, window=window),
        paged=paged,
        full_jobs=full_jobs,
    )


atexit.register(_eagle_preprocess_plan.cache_clear)


@lru_cache(maxsize=16)
def _eagle_restore_plan(
    window: VDNLayout, device: torch.device, packed_jobs: tuple[int, ...] = (), sparse_gather: bool = False
) -> EagleRestorePlan:
    windows = window_plan(window, torch.device("cpu"), paged=bool(packed_jobs))
    if packed_jobs:
        # Sparse output follows the same grouped job order as the packed Q,
        # while dense output follows the original order of its own spans.
        spans = [(start, stop, True) for start, stop, indices in windows if indices is None]
        spans.extend((windows[job][0], windows[job][1], False) for job in packed_jobs)
    else:
        spans = [(start, stop, indices is None) for start, stop, indices in windows]
    return plan_eagle_restore(spans, window.used, device, sparse_gather=sparse_gather)


atexit.register(_eagle_restore_plan.cache_clear)


@lru_cache(maxsize=16)
def _eagle_paged_full_mask(window: VDNLayout, device: torch.device, heads: int) -> torch.Tensor:
    plan = _eagle_preprocess_plan(window, device, True)
    assert plan is not None
    jobs, qmax, kmax = plan.protection.shape
    mask = torch.zeros((jobs, heads, qmax, kmax), dtype=torch.int8, device="cpu")
    for job in plan.windows.values():
        mask[job.mask_index, :, : job.query_blocks, : job.key_blocks] = 1
    return mask.to(device)


atexit.register(_eagle_paged_full_mask.cache_clear)


def _mindie_ops():
    try:
        from mindiesd.layers import _custom_ops
    except ImportError as exc:
        raise ImportError("VDN Laser and Eagle BSA require MindIE-SD with Ascend custom operators") from exc
    return _custom_ops


def _laser_window(query, key, value, window, scale, input_scale):
    if query.shape[-1] != 128:
        raise ValueError("VDN Laser requires head dimension 128")
    if not math.isfinite(input_scale) or input_scale < 1:
        raise ValueError("VDN Laser requires a finite input scale >= 1")
    if query.device.type == "npu":
        from mindiesd.utils.get_platform import is_a5_device

        if is_a5_device():
            raise ValueError("VDN Laser is unavailable on Ascend A5. Select the flash_attn provider.")
    if os.getenv("K5_LO_POLICY") == "uniform":
        __import__("rsi_observe").capture_laser_inputs(query, key, value, window, scale, input_scale)
    laser_attention = _mindie_ops().laser_attention

    # Reuse the forward-local BNSD K/V bank across query groups. Keep FP16
    # headroom for the kernel output, even for a V larger than the FP16 range.
    used_value = value[:, : window.used]
    peak = used_value.abs().amax().item()
    if not math.isfinite(peak):
        raise FloatingPointError("VDN Laser received non-finite V in the valid prefix")
    v_scale = max(input_scale, 2.0 ** math.ceil(math.log2(max(peak / 32768, 1.0))))
    key_bank = (key[:, : window.used] / input_scale).transpose(1, 2).contiguous()
    value_bank = (used_value / v_scale).transpose(1, 2).to(torch.float16).contiguous()
    out = torch.zeros_like(query)

    for start, stop, indices in window_plan(window, query.device):
        q = (query[:, start:stop] / input_scale).transpose(1, 2)
        k = key_bank if indices is None else key_bank.index_select(2, indices)
        v = value_bank if indices is None else value_bank.index_select(2, indices)
        q_pad = (-q.shape[2]) % _LASER_ALIGNMENT
        kv_pad = (-k.shape[2]) % _LASER_ALIGNMENT
        q = F.pad(q, (0, 0, 0, q_pad)).contiguous()
        k = F.pad(k, (0, 0, 0, kv_pad)).contiguous()
        v = F.pad(v, (0, 0, 0, kv_pad)).contiguous()
        for attempt in range(_LASER_MAX_RETRIES + 1):
            q_scale = 2**attempt
            score_scale = scale * input_scale**2 * q_scale
            # The vector kernel converts its score multiplier to FP16.
            if not 0 < score_scale <= torch.finfo(torch.float16).max:
                raise FloatingPointError(f"VDN Laser score scale exceeds the FP16 range for Q rows [{start}, {stop})")
            _, result = laser_attention(
                q if attempt == 0 else q / q_scale,
                k,
                v,
                scale_value=score_scale,
                head_num=q.shape[1],
                input_layout="BNSD",
                pre_tokens=kv_pad or _LASER_FULL_LENGTH,
            )
            restored = (result[:, :, : stop - start].float() * v_scale).to(query.dtype)
            if torch.isfinite(restored).all().item():
                out[:, start:stop] = restored.transpose(1, 2)
                break
        else:
            raise FloatingPointError(f"VDN Laser produced non-finite output for Q rows [{start}, {stop})")
    return out


def _eagle_protection(key_rows: torch.Tensor, start: int, stop: int, *, window: VDNLayout) -> torch.Tensor:
    block = _EAGLE_BLOCK_SIZE
    kv_blocks = math.ceil(len(key_rows) / block)
    # A boundary block can contain protected and ordinary rows. Protect the
    # whole block here, after the VDN plan has removed every illegal key.
    protected = (key_rows < window.video_start) | (key_rows >= window.video_end)
    for frame in window.dense_column_frames:
        left, right = window.frame_rows(frame)
        protected |= (key_rows >= left) & (key_rows < right)
    protected_cols = F.pad(protected, (0, (-len(key_rows)) % block)).view(kv_blocks, block).any(dim=-1)

    # Protect keys from each query block's own frames. The original rows in
    # the local window are contiguous and known to the shared window plan.
    q_first = torch.arange(start, stop, block, device=key_rows.device)
    q_last = (q_first + block - 1).clamp(max=stop - 1)
    frame_size = window.tokens_per_frame
    left = ((q_first - window.video_start) // frame_size) * frame_size + window.video_start
    right = ((q_last - window.video_start) // frame_size + 1) * frame_size + window.video_start
    k_first = key_rows[::block]
    k_last = key_rows[(torch.arange(1, kv_blocks + 1, device=key_rows.device) * block - 1).clamp(max=len(key_rows) - 1)]
    local = (k_first[None, :] < right[:, None]) & (k_last[None, :] >= left[:, None])
    return local | protected_cols[None, :]


def _eagle_mask(query, key, key_rows, start, window, scale, sparsity, mask_stats):
    block = _EAGLE_BLOCK_SIZE
    q_blocks, kv_blocks = math.ceil(query.shape[1] / block), math.ceil(key.shape[1] / block)
    if not sparsity or key_rows is None:
        # Dense query groups include global rows, row anchors and full cover.
        return torch.ones((1, query.shape[2], q_blocks, kv_blocks), dtype=torch.int8, device=query.device)

    q_pool, k_pool = _pool(query, block), _pool(key, block)
    scores = (torch.einsum("bqhd,bkhd->bhqk", q_pool, k_pool) * scale).softmax(dim=-1)
    keep = math.ceil(kv_blocks * (1 - sparsity))
    threshold = scores.topk(keep, dim=-1).values[..., -1:]
    selected = scores >= threshold
    protected_blocks = _eagle_protection(key_rows, start, start + query.shape[1], window=window)
    selected |= protected_blocks[None, None]
    if mask_stats:
        logger.info(
            "VDN Eagle Q rows [%d, %d): protected=%d/%d blocks, actual sparsity=%.3f",
            start,
            start + query.shape[1],
            protected_blocks.sum().item(),
            protected_blocks.numel(),
            1 - selected.float().mean().item(),
        )
    return selected.to(torch.int8).contiguous()


def _flash_window_attention(query, key, value, scale):
    logger.debug("VDN Flash BSND Q/KV lengths: %d/%d", query.shape[1], key.shape[1])
    return FlashAttentionImpl._npu_fusion_attention(
        query, key, value, atten_mask=None, sparse_mode=0, softmax_scale=scale
    )


def _eagle_preprocess_masks(
    q_packed, k_bank, plan, scale, sparsity, mask_stats, *, kv_head_major=False, gather_once=False
):
    q_pool, k_pool = eagle_pool_blocks(q_packed, k_bank, plan.q_records, plan.k_records, kv_head_major)
    heads = q_packed.shape[1]
    fused_score = os.getenv("H3_VDN_EAGLE_RF_GROUPED_SCORE") == "1"
    fused_select = os.getenv("H3_VDN_EAGLE_RF_SELECT") == "1"
    supported = (fused_score or fused_select) and eagle_preprocess_npu_supported(q_pool, k_pool, k_pool)

    if supported and fused_score:
        jobs = eagle_rf_jobs(
            tuple(plan.groups), tuple(plan.full_groups), plan.protection.size(0), sparsity, q_pool.device
        )
        scores = triton_eagle_grouped_score(q_pool, k_pool, plan, jobs, scale)
        _record_eagle_engagement("triton_score")
    else:
        score_key_pages = plan.score_key_pages if gather_once else None
        scores = eagle_grouped_score(
            q_pool, k_pool, plan.block_table, plan.groups, scale, plan.score_elements, score_key_pages
        )
    if supported and fused_select:
        masks, counts = triton_eagle_select(scores, plan, heads, sparsity, mask_stats)
        _record_eagle_engagement("triton_select")
    else:
        masks, counts = eagle_select_mask(
            scores,
            plan.protection,
            plan.groups,
            heads,
            sparsity,
            return_counts=mask_stats,
            full_groups=plan.full_groups,
        )
    if counts is not None:
        kept = counts.sum().item()
        full_cells = sum(count * qb * kb for _, count, qb, kb in zip(*(iter(plan.full_groups),) * 4, strict=True))
        candidates = (plan.score_elements + full_cells) * heads
        logger.info(
            "VDN Eagle shared mask kept=%d/%d blocks, actual sparsity=%.3f", kept, candidates, 1 - kept / candidates
        )
    _record_eagle_engagement("pool", "score", "select")
    return masks


def _pack_eagle_plan(query, key, value, plan, backend, q_view, *, kv_head_major=False):
    # The planned span is in grouped Q order. Keep the view outside the
    # custom op, whose outputs must own storage independently of its inputs.
    use_view = q_view and backend != "triton" and plan.q_span is not None and query.is_contiguous()
    q_index = plan.q_index[:0] if use_view else plan.q_index
    q_packed, k_bank, v_bank = pack_eagle_qkv(
        query, key, value, q_index, plan.k_index, kv_head_major, backend, plan.k_page_runs
    )
    _record_eagle_engagement("pack")
    return (query[plan.q_span] if use_view else q_packed), k_bank, v_bank


def _resolve_paged_eagle(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[Callable[..., tuple[torch.Tensor, torch.Tensor]] | None, str | None]:
    if query.requires_grad or key.requires_grad or value.requires_grad:
        return None, "paged Eagle requires inference tensors"
    if query.device.type == "cpu":
        # CPU tests supply a reference consumer for the packed provider contract.
        reference = getattr(_mindie_ops(), "eagle_block_sparse_attention_paged", None)
        if callable(reference):
            return reference, None
        return None, "no CPU reference consumer for paged Eagle"
    if not eagle_preprocess_npu_supported(query, key, value):
        return None, "paged Eagle requires Triton Ascend and seven BF16 local heads of dimension 128"
    if torch.npu.is_current_stream_capturing():
        return None, "paged Eagle page-table validation requires an eager stream"
    if "910B4" not in torch.npu.get_device_name(query.device).upper():
        return None, "the current MindIE paged Eagle contract targets Ascend 910B4"

    paged = getattr(torch.ops.mindiesd, "eagle_block_sparse_attention_paged", None)
    if paged is None:
        try:
            # Importing the package loads its dispatcher registrations.
            _mindie_ops()
        except ImportError as exc:
            return None, f"could not load paged Eagle from MindIE-SD: {exc}"
        paged = getattr(torch.ops.mindiesd, "eagle_block_sparse_attention_paged", None)
    native = getattr(paged, "default", None)
    if native is None or not torch._C._dispatch_has_kernel_for_dispatch_key(native.name(), "PrivateUse1"):
        return None, "the MindIE-SD plugin has not registered the NPU kernel for eagle_block_sparse_attention_paged"
    return native, None


def _paged_eagle_window(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: VDNLayout,
    plan: EaglePreprocessPlan,
    paged_attention: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    scale: float,
    sparsity: float,
    fused_postprocess: bool,
    softmax_gate: torch.Tensor | None,
    pack_backend: str,
    pack_q_view: bool,
    mask_stats: bool,
    score_gather_once: bool,
) -> torch.Tensor:
    use_gather = os.getenv("H3_VDN_EAGLE_POSTPROCESS") == "gather"
    dense_spans = [
        (start, stop)
        for start, stop, indices in window_plan(window, torch.device("cpu"), paged=True)
        if indices is None
    ]

    def dense_attention():
        return [
            _flash_window_attention(query[:, start:stop], key, value, scale).squeeze(0)
            for start, stop in dense_spans
        ]

    if use_gather:
        dense_outputs = dense_attention()
    q_packed, k_bank, v_bank = _pack_eagle_plan(
        query[0, : window.used], key[0], value[0], plan, pack_backend, pack_q_view, kv_head_major=True
    )
    heads = q_packed.shape[1]
    masks = (
        _eagle_preprocess_masks(
            q_packed, k_bank, plan, scale, sparsity, mask_stats, kv_head_major=True, gather_once=score_gather_once
        )
        if sparsity and plan.groups
        else _eagle_paged_full_mask(window, query.device, heads)
    )
    attended, _ = paged_attention(
        query=q_packed,
        key=k_bank,
        value=v_bank,
        block_sparse_mask=masks,
        block_table=plan.block_table,
        block_shape=[_EAGLE_BLOCK_SIZE, _EAGLE_BLOCK_SIZE],
        q_input_layout="TND",
        kv_input_layout="NPSD",
        num_key_value_heads=k_bank.shape[0],
        scale_value=scale,
        actual_seq_lengths=list(plan.query_lengths),
        actual_seq_lengths_kv=list(plan.key_lengths),
    )
    _record_eagle_engagement("paged_bsa")
    restore_plan = _eagle_restore_plan(window, query.device, tuple(plan.windows), use_gather)
    if use_gather:
        gate = softmax_gate if fused_postprocess else None
        output = restore_paged_eagle_gather(
            attended, dense_spans, dense_outputs, restore_plan, gate, query.shape[1]
        )
        _record_eagle_engagement("restore", "gather_restore")
        return output.unsqueeze(0)

    dense_outputs = dense_attention()
    dense = torch.cat(dense_outputs) if dense_outputs else attended[:0]
    if fused_postprocess:
        output = postprocess_eagle(EaglePackedOutput(attended, dense, restore_plan), softmax_gate, query.shape[1])
        _record_eagle_engagement("restore")
    else:
        output = restore_eagle_reference(attended, dense, restore_plan.source, None, query.shape[1])
    return output.unsqueeze(0)


def _eagle_window(
    query,
    key,
    value,
    window,
    scale,
    sparsity,
    fused_pool,
    fused_postprocess,
    softmax_gate,
    paged,
    pack_backend,
    pack_q_view,
    mask_stats,
    require_paged,
    score_gather_once,
):
    if not 0 <= sparsity < 1:
        raise ValueError("VDN Eagle requires a sparsity in [0, 1)")
    key, value = key[:, : window.used], value[:, : window.used]
    if paged:
        paged_attention, reason = _resolve_paged_eagle(query, key, value)
        if paged_attention is not None:
            paged_plan = _eagle_preprocess_plan(window, query.device, True)
            if paged_plan is not None:
                logger.info_once(
                    "VDN Eagle uses one paged BSA call with shared KV for %d windows", len(paged_plan.windows)
                )
                return _paged_eagle_window(
                    query,
                    key,
                    value,
                    window,
                    paged_plan,
                    paged_attention,
                    scale,
                    sparsity,
                    fused_postprocess,
                    softmax_gate,
                    pack_backend,
                    pack_q_view,
                    mask_stats,
                    score_gather_once,
                )
            reason = "window geometry has no eligible sparse jobs or exceeds the shared page budget"
        if require_paged:
            raise RuntimeError(f"VDN Eagle paged preflight failed: {reason}")
        logger.warning_once("VDN Eagle uses per-window BSA because %s", reason)
        _record_eagle_engagement("paged_fallback")

    eagle_attention = _mindie_ops().eagle_block_sparse_attention
    restore_plan = _eagle_restore_plan(window, query.device) if fused_postprocess else None
    out = torch.zeros_like(query) if restore_plan is None else None
    sparse_outputs, dense_outputs = [], []
    plan = None
    if (
        fused_pool
        and sparsity
        and not (query.requires_grad or key.requires_grad or value.requires_grad)
        and (query.device.type == "cpu" or eagle_preprocess_npu_supported(query, key, value))
    ):
        plan = _eagle_preprocess_plan(window, query.device)
    if plan is not None:
        q_packed, k_bank, v_bank = _pack_eagle_plan(
            query[0, : window.used], key[0], value[0], plan, pack_backend, pack_q_view
        )
        masks = _eagle_preprocess_masks(
            q_packed, k_bank, plan, scale, sparsity, mask_stats, gather_once=score_gather_once
        )
        logger.info_once("VDN Eagle uses four-stage RF preprocessing with shared KV pages")
    elif fused_pool and sparsity:
        logger.info_once("VDN Eagle uses per-window preprocessing for unsupported input or window geometry")

    for index, (start, stop, indices) in enumerate(window_plan(window, query.device)):
        if plan is not None and indices is not None:
            job = plan.windows[index]
            assert job.key_rows is not None
            q = q_packed[job.query_rows].unsqueeze(0)
            k = k_bank.index_select(0, job.key_rows).unsqueeze(0)
            v = v_bank.index_select(0, job.key_rows).unsqueeze(0)
            mask = masks[job.mask_index : job.mask_index + 1, :, : job.query_blocks, : job.key_blocks].contiguous()
        else:
            q = query[:, start:stop]
            k = key if indices is None else key.index_select(1, indices)
            v = value if indices is None else value.index_select(1, indices)
            mask = _eagle_mask(q, k, indices, start, window, scale, sparsity, mask_stats)
        result, _ = eagle_attention(
            q[0].contiguous(),
            k[0].contiguous(),
            v[0].contiguous(),
            block_sparse_mask=mask,
            block_shape=[_EAGLE_BLOCK_SIZE, _EAGLE_BLOCK_SIZE],
            q_input_layout="TND",
            kv_input_layout="TND",
            num_key_value_heads=k.shape[2],
            scale_value=scale,
            actual_seq_lengths=[q.shape[1]],
            actual_seq_lengths_kv=[k.shape[1]],
        )
        _record_eagle_engagement("per_window_bsa")
        if out is not None:
            out[:, start:stop] = result.unsqueeze(0)
        else:
            (dense_outputs if indices is None else sparse_outputs).append(result)
    if out is not None:
        return out

    assert restore_plan is not None
    empty = query.new_empty((0, *query.shape[2:]))
    attended = torch.cat(sparse_outputs) if len(sparse_outputs) > 1 else next(iter(sparse_outputs), empty)
    dense = torch.cat(dense_outputs) if len(dense_outputs) > 1 else next(iter(dense_outputs), empty)
    packed = EaglePackedOutput(attended, dense, restore_plan)
    output = postprocess_eagle(packed, softmax_gate, query.shape[1])
    _record_eagle_engagement("restore")
    return output.unsqueeze(0)


def vdn_window_attention_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: VDNLayout,
    *,
    provider: str,
    softmax_scale: float,
    laser_input_scale: float = 1.0,
    sparsity: float = 0.0,
    eagle_fused_pool: bool = False,
    eagle_fused_postprocess: bool = False,
    vdn_softmax_gate: torch.Tensor | None = None,
    eagle_paged: bool = False,
    eagle_pack_backend: str = "torch",
    eagle_pack_q_view: bool = False,
    eagle_mask_stats: bool = False,
    eagle_require_paged: bool = False,
    eagle_score_gather_once: bool = False,
) -> torch.Tensor:
    """Apply the VDN window to one packed BSND request."""
    if (
        query.ndim != 4
        or query.shape[0] != 1
        or query.shape != key.shape
        or query.shape != value.shape
        or not 0 < window.used <= query.shape[1]
    ):
        raise ValueError("VDNH3_ATTN on NPU expects one packed BSND document with matching Q/K/V shapes")
    if any(t.dtype != torch.bfloat16 or t.device != query.device for t in (query, key, value)):
        raise ValueError("VDNH3_ATTN on NPU requires BF16 Q/K/V on the same device")

    if provider == "flash_attn":
        return windowed_attention(query, key, value, window, partial(_flash_window_attention, scale=softmax_scale))
    if provider == "laser":
        return _laser_window(query, key, value, window, softmax_scale, laser_input_scale)
    if provider == "eagle_bsa":
        if eagle_require_paged and not eagle_paged:
            raise ValueError("eagle_require_paged requires eagle_paged=true")
        return _eagle_window(
            query,
            key,
            value,
            window,
            softmax_scale,
            sparsity,
            eagle_fused_pool,
            eagle_fused_postprocess,
            vdn_softmax_gate,
            eagle_paged,
            eagle_pack_backend,
            eagle_pack_q_view,
            eagle_mask_stats,
            eagle_require_paged,
            eagle_score_gather_once,
        )
    raise ValueError(f"Unsupported VDN NPU provider {provider!r}")



_BASELINE_LASER_WINDOW = _laser_window
_LASER_REQUEST_PROVIDERS = {"BASE": _BASELINE_LASER_WINDOW}
_LASER_VARIANT_SHA256 = {'TILEQ': '0624bda9bfec3b6c7ecdfaf692b9c07675ced41ab0b5d51f68310ec44f9d6a27', 'TILE': '620bc75e3b8ef34036cd2cf9d424e8e516667bc466ca104d7afa4fa7b0bcb546', 'BOTH': '4b676e6ec385ffd00f09b37d829ea9c9e9ef1ceb1c00f19ad4fdcf1ef4db24a3', 'P0': '2364836f1592d1dc605c04ef8f493379c7a0f34d901871a85df9ef441139c61d', 'P02': '9f0bedd345ae85e39cdd368784bd6adf176513d5c27877f3cae6a93006b2fe9f'}


def select_laser_for_request(variant):
    import hashlib
    import importlib.util
    from pathlib import Path

    global _laser_window
    if variant not in _LASER_REQUEST_PROVIDERS:
        expected = _LASER_VARIANT_SHA256[variant]
        name = f"_rsi_{variant.lower()}"
        path = Path(__file__).with_name(f"vdnh3_npu{name}.py")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        spec = importlib.util.spec_from_file_location(f"{__package__}.{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LASER_REQUEST_PROVIDERS[variant] = module._laser_window
    _laser_window = _LASER_REQUEST_PROVIDERS[variant]
