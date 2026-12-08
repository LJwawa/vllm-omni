"""Prepare aligned Laser Q from strided token-major BF16 projections."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_query(
    source, destination, inverse_scale, start,
    ROW_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    ROWS: tl.constexpr, PADDED_ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    head = tl.arange(0, 8)
    channel = tl.arange(0, 128)
    source_offset = (start + row[:, None, None]) * ROW_STRIDE + head[None, :, None] * HEAD_STRIDE + channel[None, None, :]
    source_valid = (row[:, None, None] < ROWS) & (head[None, :, None] < 7)
    q = tl.load(source + source_offset, source_valid, other=0).to(tl.float32)
    packed = tl.permute((q * inverse_scale).to(tl.bfloat16), (1, 0, 2))
    offset = (head[:, None, None] * PADDED_ROWS + row[None, :, None]) * 128 + channel[None, None, :]
    target_valid = (head[:, None, None] < 7) & (row[None, :, None] < PADDED_ROWS)
    tl.store(destination + offset, packed, target_valid)


def prepare_query(source, start, stop, padded_rows, scale):
    if not (
        source.device.type == 'npu' and source.dtype == torch.bfloat16
        and source.ndim == 4 and source.size(0) == 1 and source.shape[2:] == (7, 128)
        and source.stride(-1) == 1 and source.stride(1) > 0 and source.stride(2) > 0
        and 0 <= start < stop <= source.size(1) and padded_rows >= stop - start
        and math.isfinite(scale) and 1 <= scale <= 2**64 and math.frexp(scale)[0] == 0.5
    ):
        return None
    result = torch.empty((1, 7, padded_rows, 128), dtype=source.dtype, device=source.device)
    rows_per_program = 16
    _prepare_query[(triton.cdiv(padded_rows, rows_per_program),)](
        source, result, 1.0 / scale, start, source.stride(1), source.stride(2),
        stop - start, padded_rows, rows_per_program,
    )
    return result
