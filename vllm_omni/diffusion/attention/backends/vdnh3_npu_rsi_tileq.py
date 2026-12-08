# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend providers for the VDN window softmax branch."""

import logging
import functools
import math
import os

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan, windowed_attention
from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import _pool

logger = init_logger(__name__)
_LASER_ALIGNMENT = 256
_LASER_FULL_LENGTH = 2**31 - 1
_LASER_MAX_RETRIES = 4
_EAGLE_BLOCK_SIZE = 128


def _mindie_ops():
    try:
        from mindiesd.layers import _custom_ops
    except ImportError as exc:
        raise ImportError("VDN Laser and Eagle BSA require MindIE-SD with Ascend custom operators") from exc
    return _custom_ops


@functools.lru_cache(maxsize=16)
def _padded_gather_plan(window, device):
    plan = []
    for start, stop, indices in window_plan(window, device):
        rows = window.used if indices is None else indices.numel()
        padding = (-rows) % _LASER_ALIGNMENT
        if indices is not None and padding:
            indices = F.pad(indices, (0, padding), value=window.used)
        plan.append((start, stop, indices, padding))
    return tuple(plan)


from .vdnh3_npu_rsi_q_tile_kernel import prepare_query as _prepare_query
from .vdnh3_npu_rsi_tile_kernel import restore_window
from rsi_observe import record_q_tile, record_tile
from frame_reduce_arrivals import mark
from .vdnh3_laser_guard import output_all_finite, prepare_during_output_guard


def value_scale(peak, input_scale):
    if not math.isfinite(peak):
        raise FloatingPointError("VDN Laser received non-finite V in the valid prefix")
    return max(input_scale, 2.0 ** math.ceil(math.log2(max(peak / 32768, 1.0))))


_guard_copy_streams = {}


def _read_laser_guard(checks):
    mark("laser_output_wait_begin")
    if checks.device.type != "npu" or os.environ.get("K5_SP8_GUARD_READBACK_STREAM") != "1":
        return checks.cpu().tolist()
    compute_stream = torch.accelerator.current_stream(checks.device)
    stream = _guard_copy_streams.get(checks.device)
    if stream is None:
        stream = torch.Stream(device=checks.device)
        _guard_copy_streams[checks.device] = stream
    host = torch.empty_like(checks, device="cpu", pin_memory=True)
    stream.wait_stream(compute_stream)
    with stream:
        checks.record_stream(stream)
        host.copy_(checks, non_blocking=True)
        copied = torch.Event(device=checks.device)
        copied.record(stream)
    copied.synchronize()
    return host.tolist()


def _laser_window(query, key, value, window, scale, input_scale, *, validated_v_scale=None):
    if query.shape[-1] != 128:
        raise ValueError("VDN Laser requires head dimension 128")
    if not math.isfinite(input_scale) or input_scale < 1:
        raise ValueError("VDN Laser requires a finite input scale >= 1")
    if query.device.type == "npu":
        from mindiesd.utils.get_platform import is_a5_device

        if is_a5_device():
            raise ValueError("VDN Laser is unavailable on Ascend A5. Select the flash_attn provider.")
    if validated_v_scale is None:
        __import__("rsi_observe").capture_laser_inputs(query, key, value, window, scale, input_scale)

    laser_attention = _mindie_ops().laser_attention

    # Reuse the forward-local BNSD K/V bank across query groups. Keep FP16
    # headroom for the kernel output, even for a V larger than the FP16 range.
    used_value = value[:, : window.used]
    prepare = prepare_during_output_guard.get()
    defer_peak = (
        validated_v_scale is None
        and query.device.type == "npu"
        and os.environ.get("K5_COALESCE_LASER_GUARDS") == "1"
        and (prepare is None or os.environ.get("K5_SP8_GUARD_PREP") == "1")
    )
    if defer_peak:
        mark("laser_value_speculative")
        mark("laser_value_check_begin")
        peak_tensor = used_value.abs().amax()
        mark("laser_value_check_end")
        v_scale = input_scale
    elif validated_v_scale is None:
        mark("laser_value_check_begin")
        peak = used_value.abs().amax().item()
        mark("laser_value_check_end")
        v_scale = value_scale(peak, input_scale)
    else:
        v_scale = validated_v_scale
    key_bank = (key[:, : window.used] / input_scale).transpose(1, 2).contiguous()
    scaled_value = used_value / v_scale
    if defer_peak:
        # Keep the provisional Laser call within FP16 headroom on every input.
        # At most one discarded pass is needed when the checked scale differs.
        scaled_value.nan_to_num_(nan=0.0, posinf=32768.0, neginf=-32768.0).clamp_(-32768.0, 32768.0)
    value_bank = scaled_value.transpose(1, 2).to(torch.float16).contiguous()
    del scaled_value
    # Dense calls share the same padded bank. Indexed calls gather its first
    # zero row at the tail, so the gathered buffers already have Laser's shape.
    bank_padding = (-window.used) % _LASER_ALIGNMENT
    if bank_padding == 0:
        bank_padding = _LASER_ALIGNMENT
    key_bank = F.pad(key_bank, (0, 0, 0, bank_padding))
    value_bank = F.pad(value_bank, (0, 0, 0, bank_padding))
    out = torch.zeros_like(query)

    def run_group(start, stop, indices, kv_pad, attempt):
        # Rebuild only failed groups on the slow path instead of retaining
        # every group's padded Q/K/V until the batched finite check.
        if indices is None:
            k = key_bank if kv_pad else key_bank[:, :, :window.used].contiguous()
            v = value_bank if kv_pad else value_bank[:, :, :window.used].contiguous()
        else:
            k = key_bank.index_select(2, indices)
            v = value_bank.index_select(2, indices)
        q_pad = (start - stop) % _LASER_ALIGNMENT
        q = _prepare_query(query, start, stop, stop - start + q_pad, input_scale)
        record_q_tile(q is not None)
        if q is None:
            q = (query[:, start:stop] / input_scale).transpose(1, 2)
            q = F.pad(q, (0, 0, 0, q_pad)).contiguous()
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
        if attempt == 0:
            written = restore_window(result, out, start, stop, v_scale)
            record_tile(written)
            if written:
                return None
        return (result[:, :, : stop - start].float() * v_scale).to(query.dtype)

    plan = _padded_gather_plan(window, query.device)
    for start, stop, indices, kv_pad in plan:
        restored = run_group(start, stop, indices, kv_pad, 0)
        if restored is not None:
            out[:, start:stop] = restored.transpose(1, 2)
        del restored

    # Every valid row is written once, and the aligned tail stays zero.
    # Recover the original retry order only when the assembled output is invalid.
    if defer_peak:
        mark("laser_output_check_begin")
        finite = torch.isfinite(out).all()
        checks = torch.stack((peak_tensor.to(torch.float32), finite.to(torch.float32)))
        mark("laser_guard_flags_ready", device=True)
        if prepare is None:
            peak, valid = _read_laser_guard(checks)
        else:
            host_checks = torch.empty(checks.shape, dtype=checks.dtype, device="cpu", pin_memory=True)
            host_checks.copy_(checks, non_blocking=True)
            guard_ready = torch.Event(device=checks.device)
            guard_ready.record(torch.accelerator.current_stream(checks.device))
            mark("laser_coalesced_prepare_begin")
            try:
                prepare()
            finally:
                mark("laser_output_wait_begin")
                guard_ready.synchronize()
            peak, valid = host_checks.tolist()
        mark("laser_output_check_end")
        required_scale = value_scale(peak, input_scale)
        if required_scale != v_scale:
            mark("laser_value_speculative_retry")
            del out, value_bank, key_bank
            return _laser_window(query, key, value, window, scale, input_scale, validated_v_scale=required_scale)
        if valid:
            return out
    elif output_all_finite(out):
        return out
    for start, stop, indices, kv_pad in plan:
        if torch.isfinite(out[:, start:stop]).all().item():
            continue
        for attempt in range(1, _LASER_MAX_RETRIES + 1):
            restored = run_group(start, stop, indices, kv_pad, attempt)
            if torch.isfinite(restored).all().item():
                out[:, start:stop] = restored.transpose(1, 2)
                break
        else:
            raise FloatingPointError(f"VDN Laser produced non-finite output for Q rows [{start}, {stop})")
    return out


def _eagle_mask(query, key, key_rows, start, window, scale, sparsity):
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

    # A boundary block can contain protected and ordinary rows. Protect the
    # whole block here, after the VDN plan has removed every illegal key.
    protected = (key_rows < window.video_start) | (key_rows >= window.video_end)
    for frame in window.dense_column_frames:
        left, right = window.frame_rows(frame)
        protected |= (key_rows >= left) & (key_rows < right)
    protected_cols = F.pad(protected, (0, (-len(key_rows)) % block)).view(kv_blocks, block).any(dim=-1)

    # Protect keys from each query block's own frames. The original rows in
    # the local window are contiguous and known to the shared window plan.
    q_first = start + torch.arange(0, query.shape[1], block, device=query.device)
    q_last = (q_first + block - 1).clamp(max=start + query.shape[1] - 1)
    frame_size = window.tokens_per_frame
    left = ((q_first - window.video_start) // frame_size) * frame_size + window.video_start
    right = ((q_last - window.video_start) // frame_size + 1) * frame_size + window.video_start
    k_first = key_rows[::block]
    k_last = key_rows[(torch.arange(1, kv_blocks + 1, device=query.device) * block - 1).clamp(max=len(key_rows) - 1)]
    local = (k_first[None, :] < right[:, None]) & (k_last[None, :] >= left[:, None])
    protected_blocks = local | protected_cols[None, :]
    selected |= protected_blocks[None, None]
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "VDN Eagle Q rows [%d, %d): protected=%d/%d blocks, actual sparsity=%.3f",
            start,
            start + query.shape[1],
            protected_blocks.sum().item(),
            protected_blocks.numel(),
            1 - selected.float().mean().item(),
        )
    return selected.to(torch.int8).contiguous()


def _eagle_window(query, key, value, window, scale, sparsity):
    if not 0 <= sparsity < 1:
        raise ValueError("VDN Eagle requires a sparsity in [0, 1)")
    eagle_attention = _mindie_ops().eagle_block_sparse_attention
    out = torch.zeros_like(query)
    key, value = key[:, : window.used], value[:, : window.used]
    for start, stop, indices in window_plan(window, query.device):
        q = query[:, start:stop]
        k = key if indices is None else key.index_select(1, indices)
        v = value if indices is None else value.index_select(1, indices)
        mask = _eagle_mask(q, k, indices, start, window, scale, sparsity)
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
        out[:, start:stop] = result.unsqueeze(0)
    return out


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

        def attend(q, k, v):
            logger.debug("VDN Flash BSND Q/KV lengths: %d/%d", q.shape[1], k.shape[1])
            return FlashAttentionImpl._npu_fusion_attention(
                q, k, v, atten_mask=None, sparse_mode=0, softmax_scale=softmax_scale
            )

        return windowed_attention(query, key, value, window, attend)
    if provider == "laser":
        return _laser_window(query, key, value, window, softmax_scale, laser_input_scale)
    if provider == "eagle_bsa":
        return _eagle_window(query, key, value, window, softmax_scale, sparsity)
    raise ValueError(f"Unsupported VDN NPU provider {provider!r}")
