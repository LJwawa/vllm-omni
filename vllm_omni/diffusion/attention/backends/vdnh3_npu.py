# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend providers for the VDN window softmax branch."""

import atexit
import logging
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan, windowed_attention
from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import _pool
from vllm_omni.diffusion.attention.ops.vdn_eagle_pool import BLOCK_SIZE as _EAGLE_BLOCK_SIZE
from vllm_omni.diffusion.attention.ops.vdn_eagle_pool import (
    eagle_pool_npu_supported,
    plan_eagle_pool,
    pool_eagle_blocks,
)

logger = init_logger(__name__)
_LASER_ALIGNMENT = 256
_LASER_FULL_LENGTH = 2**31 - 1
_LASER_MAX_RETRIES = 4


@lru_cache(maxsize=16)
def _eagle_pool_plan(window: VDNLayout, device: torch.device):
    return plan_eagle_pool(window_plan(window, torch.device("cpu")), window.used, device)


atexit.register(_eagle_pool_plan.cache_clear)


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


def _eagle_mask(query, key, key_rows, start, window, scale, sparsity, pooled=None):
    block = _EAGLE_BLOCK_SIZE
    q_blocks, kv_blocks = math.ceil(query.shape[1] / block), math.ceil(key.shape[1] / block)
    if not sparsity or key_rows is None:
        # Dense query groups include global rows, row anchors and full cover.
        return torch.ones((1, query.shape[2], q_blocks, kv_blocks), dtype=torch.int8, device=query.device)

    q_pool, k_pool = pooled if pooled is not None else (_pool(query, block), _pool(key, block))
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
    if pooled is None and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "VDN Eagle Q rows [%d, %d): protected=%d/%d blocks, actual sparsity=%.3f",
            start,
            start + query.shape[1],
            protected_blocks.sum().item(),
            protected_blocks.numel(),
            1 - selected.float().mean().item(),
        )
    return selected.to(torch.int8).contiguous()


def _eagle_window(query, key, value, window, scale, sparsity, fused_pool):
    if not 0 <= sparsity < 1:
        raise ValueError("VDN Eagle requires a sparsity in [0, 1)")
    eagle_attention = _mindie_ops().eagle_block_sparse_attention
    out = torch.zeros_like(query)
    key, value = key[:, : window.used], value[:, : window.used]
    plan = None
    if (
        fused_pool
        and sparsity
        and not (query.requires_grad or key.requires_grad)
        and (query.device.type == "cpu" or eagle_pool_npu_supported(query, key))
    ):
        plan = _eagle_pool_plan(window, query.device)
    if plan is not None:
        bank = pool_eagle_blocks(query[0], key[0], plan.rows, plan.num_query_blocks)
        key_bank = bank[plan.num_query_blocks :]
        logger.info_once("VDN Eagle uses layer-wide shared Q/K block pooling")
    elif fused_pool and sparsity:
        logger.info_once("VDN Eagle uses per-window pooling for unsupported input or window geometry")

    for index, (start, stop, indices) in enumerate(window_plan(window, query.device)):
        q = query[:, start:stop]
        k = key if indices is None else key.index_select(1, indices)
        v = value if indices is None else value.index_select(1, indices)
        pooled = None
        if plan is not None and indices is not None:
            query_blocks, key_pages = plan.windows[index]
            pooled = (bank[query_blocks].unsqueeze(0), key_bank.index_select(0, key_pages).unsqueeze(0))
        mask = _eagle_mask(q, k, indices, start, window, scale, sparsity, pooled)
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
    eagle_fused_pool: bool = False,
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
        return _eagle_window(query, key, value, window, softmax_scale, sparsity, eagle_fused_pool)
    raise ValueError(f"Unsupported VDN NPU provider {provider!r}")
