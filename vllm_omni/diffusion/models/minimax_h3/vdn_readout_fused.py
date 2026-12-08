# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental inference-only readout epilogue for the frozen VDN workload."""
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _fused_readout_kernel(
    X, G, W, Y, INV,
    F: tl.constexpr, H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, INPUT_ORDER: tl.constexpr, EAGER_INV: tl.constexpr,
):
    cols = tl.arange(0, D)
    weight = tl.load(W + cols).to(tl.float32)
    num_rows: tl.constexpr = F * H * S
    num_tiles: tl.constexpr = triton.cdiv(num_rows, BLOCK_ROWS)
    # Persistent grid: 40/80 default programs, not one program per RMS row.
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        row = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        valid = row < num_rows
        if INPUT_ORDER:
            frame = row // (H * S)
            head = (row // S) % H
            token = row % S
        else:
            frame = row // (S * H)
            token = (row // H) % S
            head = row % H
        x_row = (frame * H + head) * S + token
        out_row = (frame * S + token) * H + head
        x = tl.load(X + x_row[:, None] * D + cols[None, :],
                    mask=valid[:, None], other=0).to(tl.float32)
        gate = tl.load(G + out_row[:, None] * D + cols[None, :],
                       mask=valid[:, None], other=0).to(tl.float32)
        # Preserve eager pointwise order; sum tree and rsqrt still need validation.
        if EAGER_INV:
            inv = tl.load(INV + x_row, mask=valid, other=0).to(tl.float32)
        else:
            square = x * x
            mean_square = tl.sum(square, axis=1) * (1.0 / D)
            inv = tl.rsqrt(mean_square + 1.0e-6)
        normalized = x * inv[:, None]
        weighted = normalized * weight[None, :]
        result = weighted * gate
        tl.store(Y + out_row[:, None] * D + cols[None, :], result,
                 mask=valid[:, None])


_STATS = {"calls": 0, "selected": 0, "fallback": 0}


def reset_stats():
    for key in _STATS:
        _STATS[key] = 0


def snapshot_stats():
    return dict(_STATS)


def can_fuse_readout(readout, gate, weight, output_dtype):
    if torch.is_grad_enabled() or readout.device.type != "npu":
        return False
    if readout.ndim != 4 or any(n <= 0 for n in readout.shape) or readout.shape[-1] != 128:
        return False
    frames, heads, tokens, dim = readout.shape
    if gate.shape != (frames * tokens, heads * dim) or weight.shape != (dim,):
        return False
    return (
        output_dtype == readout.dtype == gate.dtype == weight.dtype == torch.bfloat16
        and readout.device == gate.device == weight.device
        and readout.is_contiguous() and gate.is_contiguous() and weight.is_contiguous()
    )


def fused_readout(readout, gate, weight, output_dtype):
    _STATS["calls"] += 1
    if not can_fuse_readout(readout, gate, weight, output_dtype):
        _STATS["fallback"] += 1
        return None
    frames, heads, tokens, dim = readout.shape
    output = torch.empty((frames * tokens, heads * dim), device=readout.device, dtype=output_dtype)
    _fused_readout_kernel[(40,)](
        readout, gate, weight, output, readout,
        F=frames, H=heads, S=tokens, D=dim,
        BLOCK_ROWS=8, INPUT_ORDER=True, EAGER_INV=False,
        num_warps=4, enable_fp_fusion=False,
    )
    _STATS["selected"] += 1
    return output

_ENABLED = False
