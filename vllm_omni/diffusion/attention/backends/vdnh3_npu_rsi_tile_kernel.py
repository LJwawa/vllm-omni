"""Write scaled Laser output in token tiles with regular vector loads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _restore_tiled(
    source, destination, scale, start_row,
    REAL_ROWS: tl.constexpr, PADDED_ROWS: tl.constexpr, HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr, ROW_TILE: tl.constexpr,
):
    head = tl.arange(0, HEAD_TILE)
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    channel = tl.arange(0, 128)
    src = (head[:, None, None] * PADDED_ROWS + row[None, :, None]) * 128 + channel[None, None, :]
    source_mask = (head[:, None, None] < HEADS) & (row[None, :, None] < REAL_ROWS)
    tile = tl.load(source + src, source_mask, other=0).to(tl.float32)
    tile = tl.permute((tile * scale).to(tl.bfloat16), (1, 0, 2))
    dst = ((start_row + row[:, None, None]) * HEADS + head[None, :, None]) * 128 + channel[None, None, :]
    target_mask = (row[:, None, None] < REAL_ROWS) & (head[None, :, None] < HEADS)
    tl.store(destination + dst, tile, target_mask)


def restore_window(result, out, start, stop, scale):
    count = stop - start
    if (
        out.device.type == "npu" and result.device == out.device
        and out.is_contiguous() and out.dtype == torch.bfloat16
        and result.is_contiguous() and result.dtype in (torch.bfloat16, torch.float16)
        and out.ndim == result.ndim == 4 and out.shape[0] == result.shape[0] == 1
        and result.shape[1] == out.shape[2] == 7 and result.shape[-1] == out.shape[-1] == 128
        and 0 <= start < stop <= out.shape[1] and result.shape[2] >= count
    ):
        _restore_tiled[(triton.cdiv(count, 16),)](result, out, scale, start, count, result.shape[2], 7, 8, 16)
        return True
    return False
