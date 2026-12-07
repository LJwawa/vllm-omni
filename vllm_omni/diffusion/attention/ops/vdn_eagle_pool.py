# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pool VDN query blocks and shared legal key pages from natural TND storage."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

BLOCK_SIZE = 128
_CHANNEL_TILE = 32
# Keep the 28 channel tiles per block within Ascend's 16-bit launch grid.
_MAX_BLOCKS = 2048
_MAX_INDEXED_ROWS = 2**20


@dataclass(frozen=True)
class EaglePoolPlan:
    # Query blocks precede deduplicated key pages. -1 marks the end of a short block.
    rows: torch.Tensor
    num_query_blocks: int
    windows: dict[int, tuple[slice, torch.Tensor]]


def plan_eagle_pool(
    windows: Sequence[tuple[int, int, torch.Tensor | None]],
    used: int,
    device: torch.device,
) -> EaglePoolPlan | None:
    """Build bounded metadata from the CPU window plan, excluding dense groups."""
    if not 0 < used < 2**31:
        return None
    sparse = [(index, start, stop, keys) for index, (start, stop, keys) in enumerate(windows) if keys is not None]
    if not sparse or sum(stop - start + keys.numel() for _, start, stop, keys in sparse) > _MAX_INDEXED_ROWS:
        return None

    queries: list[tuple[int, ...]] = []
    pages: dict[tuple[int, ...], int] = {}
    window_pages: dict[int, tuple[slice, list[int]]] = {}
    for index, start, stop, keys in sparse:
        if (
            not 0 <= start < stop <= used
            or keys.device.type != "cpu"
            or keys.dtype not in (torch.int32, torch.int64)
            or keys.ndim != 1
            or not keys.numel()
            or int(keys.min()) < 0
            or int(keys.max()) >= used
        ):
            raise ValueError("Invalid query or key rows in the CPU VDN window plan")
        query_start = len(queries)
        for offset in range(start, stop, BLOCK_SIZE):
            queries.append(tuple(range(offset, min(offset + BLOCK_SIZE, stop))))
        page_ids = []
        for block in keys.split(BLOCK_SIZE):
            # A page can cross a gap in the natural sequence. Its entire
            # ordered row list, including its true length, identifies it.
            rows = tuple(block.tolist())
            page_ids.append(pages.setdefault(rows, len(pages)))
        if len(queries) + len(pages) > _MAX_BLOCKS:
            return None
        window_pages[index] = (slice(query_start, len(queries)), page_ids)

    rows = torch.tensor(
        [block + (-1,) * (BLOCK_SIZE - len(block)) for block in (*queries, *pages)],
        dtype=torch.int32,
        device=device,
    )
    return EaglePoolPlan(
        rows,
        len(queries),
        {
            index: (query_slice, torch.tensor(ids, dtype=torch.int32, device=device))
            for index, (query_slice, ids) in window_pages.items()
        },
    )


if HAS_TRITON:

    @triton.jit
    def _eagle_pool_kernel(
        query,
        key,
        rows,
        output,
        q_stride_row: tl.constexpr,
        q_stride_head: tl.constexpr,
        k_stride_row: tl.constexpr,
        k_stride_head: tl.constexpr,
        q_length,
        k_length,
        num_query_blocks,
        row_tile: tl.constexpr,
        channel_tile: tl.constexpr,
        channels_per_head: tl.constexpr,
        tiles_per_block: tl.constexpr,
    ):
        program = tl.program_id(0)
        block = program // tiles_per_block
        channel = (program % tiles_per_block) * channel_tile + tl.arange(0, channel_tile)
        head = channel // channels_per_head
        dim = channel % channels_per_head
        row = tl.load(rows + block * row_tile + tl.arange(0, row_tile)).to(tl.int64)
        if block < num_query_blocks:
            valid = (row >= 0) & (row < q_length)
            offsets = row[:, None] * q_stride_row + head[None, :] * q_stride_head + dim[None, :]
            values = tl.load(query + offsets, valid[:, None], other=0)
        else:
            valid = (row >= 0) & (row < k_length)
            offsets = row[:, None] * k_stride_row + head[None, :] * k_stride_head + dim[None, :]
            values = tl.load(key + offsets, valid[:, None], other=0)
        block_mean = tl.sum(values.to(tl.float32), axis=0) / tl.maximum(tl.sum(valid.to(tl.float32), axis=0), 1.0)
        tl.store(output + block * tiles_per_block * channel_tile + channel, block_mean)


def _pool_rows(source: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Bound intermediate tensors in the Torch reference implementation."""
    output = source.new_empty((rows.shape[0], *source.shape[1:]))
    for offset in range(0, rows.shape[0], 64):
        indices = rows[offset : offset + 64]
        valid = (indices >= 0) & (indices < source.shape[0])
        gathered = source.index_select(0, indices.masked_fill(~valid, 0).flatten()).unflatten(0, indices.shape)
        total = gathered.float().masked_fill(~valid[..., None, None], 0).sum(dim=1)
        output[offset : offset + indices.shape[0]] = total / valid.sum(dim=1).clamp_min(1)[:, None, None]
    return output


def eagle_pool_npu_supported(query: torch.Tensor, key: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and query.device.type == "npu"
        and query.shape[-2:] == (7, 128)
        and query.dtype == torch.bfloat16
        and query.stride(-1) == key.stride(-1) == 1
    )


@torch.library.custom_op("vllm_omni::vdn_eagle_pool", mutates_args=())
def pool_eagle_blocks(
    query: torch.Tensor, key: torch.Tensor, rows: torch.Tensor, num_query_blocks: int
) -> torch.Tensor:
    """Fuse row gather and FP32 block means in one NPU launch.

    The caller owns the static row table. Every block has at least one valid
    row and all nonnegative indices address their respective Q or K input.
    """
    if (
        query.ndim != 3
        or key.ndim != 3
        or min(query.shape[0], key.shape[0]) == 0
        or query.shape[1:] != key.shape[1:]
        or query.dtype != key.dtype
        or query.device != key.device
        or rows.device != query.device
        or rows.ndim != 2
        or rows.shape[1] != BLOCK_SIZE
        or rows.dtype != torch.int32
        or not rows.is_contiguous()
        or not 0 < num_query_blocks < rows.shape[0] <= _MAX_BLOCKS
    ):
        raise ValueError("Invalid TND tensors or int32 row table for VDN Eagle pooling")
    if not eagle_pool_npu_supported(query, key):
        return torch.cat((_pool_rows(query, rows[:num_query_blocks]), _pool_rows(key, rows[num_query_blocks:])))

    output = query.new_empty((rows.shape[0], *query.shape[1:]))
    tiles_per_block = 7 * 128 // _CHANNEL_TILE
    _eagle_pool_kernel[(rows.shape[0] * tiles_per_block,)](
        query,
        key,
        rows,
        output,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        query.shape[0],
        key.shape[0],
        num_query_blocks,
        BLOCK_SIZE,
        _CHANNEL_TILE,
        128,
        tiles_per_block,
    )
    return output


@pool_eagle_blocks.register_fake
def _(query: torch.Tensor, key: torch.Tensor, rows: torch.Tensor, num_query_blocks: int) -> torch.Tensor:
    return query.new_empty((rows.shape[0], *query.shape[1:]))
