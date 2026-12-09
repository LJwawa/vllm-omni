# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared-page RF preprocessing for the VDN Eagle attention provider."""

import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

BLOCK_SIZE = 128
_MAX_BLOCKS = 2560
# K5 Ref2VA can require 560 query blocks and 2,018 shared KV pages.
_MAX_PAGED_BLOCKS = 2688
_MAX_INDEXED_ROWS = 2**20
# Applies per head, before allocating the padded protection and mask tensors.
_MAX_MASK_CELLS = 2**20
_VECTOR_CORES = 40


@dataclass(frozen=True)
class EagleJob:
    mask_index: int
    query_rows: slice
    key_rows: torch.Tensor | None
    query_blocks: int
    key_blocks: int


@dataclass(frozen=True)
class EaglePreprocessPlan:
    q_index: torch.Tensor
    k_index: torch.Tensor
    q_records: torch.Tensor
    k_records: torch.Tensor
    groups: list[int]
    block_table: torch.Tensor
    protection: torch.Tensor
    score_elements: int
    query_lengths: tuple[int, ...]
    key_lengths: tuple[int, ...]
    windows: dict[int, EagleJob]
    q_span: slice | None
    k_page_runs: torch.Tensor | None
    score_key_pages: torch.Tensor
    full_groups: list[int]


def _describe_eagle_page_runs(pages: Sequence[tuple[int, ...]]) -> list[tuple[int, int, int, int]] | None:
    """Describe each physical page as up to two runs in its existing row order."""
    records = []
    for page in pages:
        breaks = [i for i in range(1, len(page)) if page[i] != page[i - 1] + 1]
        if len(breaks) > 1:
            return None
        if breaks:
            split = breaks[0]
            records.append((page[0], split, page[split], len(page) - split))
        else:
            records.append((page[0], len(page), 0, 0))
    return records


def plan_eagle_preprocess(
    windows: Sequence[tuple[int, int, torch.Tensor | None]],
    used: int,
    device: torch.device,
    protected_blocks: Callable[[torch.Tensor, int, int], torch.Tensor],
    *,
    paged: bool = False,
    full_jobs: set[int] | None = None,
) -> EaglePreprocessPlan | None:
    """Group compatible jobs and intern ordered key pages using only CPU geometry."""
    if not 0 < used < 2**31:
        return None
    buckets: dict[tuple[bool, int, int], list[tuple[int, int, int, torch.Tensor]]] = {}
    validated_keys: set[int] = set()
    indexed_rows = jobs = qmax = kmax = 0
    for index, (start, stop, keys) in enumerate(windows):
        if keys is None:
            continue
        if not 0 <= start < stop <= used:
            raise ValueError("Invalid query or key rows in the CPU VDN window plan")
        if id(keys) not in validated_keys:
            if (
                keys.device.type != "cpu"
                or keys.dtype not in (torch.int32, torch.int64)
                or keys.ndim != 1
                or not keys.numel()
                or int(keys.min()) < 0
                or int(keys.max()) >= used
            ):
                raise ValueError("Invalid query or key rows in the CPU VDN window plan")
            validated_keys.add(id(keys))
            indexed_rows += keys.numel()
        qb, kb = math.ceil((stop - start) / BLOCK_SIZE), math.ceil(keys.numel() / BLOCK_SIZE)
        full = full_jobs is not None and index in full_jobs
        buckets.setdefault((full, qb, kb), []).append((index, start, stop, keys))
        indexed_rows += stop - start
        jobs += 1
        qmax, kmax = max(qmax, qb), max(kmax, kb)
    if not jobs or indexed_rows > _MAX_INDEXED_ROWS or jobs * qmax * kmax > _MAX_MASK_CELLS:
        return None

    max_blocks = _MAX_PAGED_BLOCKS if paged else _MAX_BLOCKS
    pages: dict[tuple[int, ...], int] = {}
    page_ids_by_keys: dict[int, list[int]] = {}
    q_records, q_index, groups, window_data = [], [], [], []
    score_key_pages = []
    full_groups = []
    block_table = torch.zeros((jobs, kmax), dtype=torch.int32)
    protection = torch.zeros((jobs, qmax, kmax), dtype=torch.bool)
    job_start = score_elements = 0
    for (full, qb, kb), entries in buckets.items():
        if full:
            full_groups.extend((job_start, len(entries), qb, kb))
        else:
            groups.extend((job_start, len(entries), qb, kb, len(q_records), score_elements))
            score_elements += len(entries) * qb * kb
        for index, start, stop, keys in entries:
            query_start = len(q_index)
            q_index.extend(range(start, stop))
            if not full:
                for offset in range(query_start, len(q_index), BLOCK_SIZE):
                    q_records.append((offset, min(len(q_index) - offset, BLOCK_SIZE)))
            page_ids = page_ids_by_keys.get(id(keys))
            if page_ids is None:
                page_ids = []
                for block in keys.split(BLOCK_SIZE):
                    rows = tuple(block.tolist())
                    page_ids.append(pages.setdefault(rows, len(pages)))
                page_ids_by_keys[id(keys)] = page_ids
            if len(q_records) + len(pages) > max_blocks:
                return None
            block_table[job_start, :kb] = torch.tensor(page_ids, dtype=torch.int32)
            if not full:
                score_key_pages.extend(page_ids)
                protection[job_start, :qb, :kb] = protected_blocks(keys, start, stop)
            window_data.append((index, job_start, slice(query_start, len(q_index)), keys.numel(), qb, kb))
            job_start += 1

    k_records = [(page * BLOCK_SIZE, len(rows)) for rows, page in pages.items()]
    k_index = [row for rows in pages for row in (*rows, *([-1] * (BLOCK_SIZE - len(rows))))]
    page_offsets = torch.arange(BLOCK_SIZE, dtype=torch.int32)
    planned_windows = {}
    for index, job, q_slice, kv_len, qb, kb in window_data:
        key_rows = None
        if not paged:
            key_rows = (block_table[job, :kb, None] * BLOCK_SIZE + page_offsets).flatten()[:kv_len].to(device)
        planned_windows[index] = EagleJob(job, q_slice, key_rows, qb, kb)
    q_start = q_index[0]
    q_span = (
        slice(q_start, q_start + len(q_index)) if all(row == q_start + i for i, row in enumerate(q_index)) else None
    )
    page_runs = _describe_eagle_page_runs(list(pages)) if paged else None
    return EaglePreprocessPlan(
        torch.tensor(q_index, dtype=torch.int32, device=device),
        torch.tensor(k_index, dtype=torch.int32, device=device),
        torch.tensor(q_records, dtype=torch.int32, device=device).reshape(-1, 2),
        torch.tensor(k_records, dtype=torch.int32, device=device),
        groups,
        block_table.to(device),
        protection.to(device),
        score_elements,
        tuple(q_slice.stop - q_slice.start for _, _, q_slice, _, _, _ in window_data),
        tuple(kv_len for _, _, _, kv_len, _, _ in window_data),
        planned_windows,
        q_span,
        torch.tensor(page_runs, dtype=torch.int32, device=device) if page_runs is not None else None,
        torch.tensor(score_key_pages, dtype=torch.int32, device=device),
        full_groups,
    )


def eagle_preprocess_npu_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and query.device.type == "npu"
        and query.shape[-2:] == (7, 128)
        and query.dtype == torch.bfloat16
        and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
    )


if HAS_TRITON:

    @triton.jit
    def _copy_eagle_page_run(
        source, output, start, length, write_rows, row_stride: tl.constexpr, head_stride: tl.constexpr, head
    ):
        row = tl.arange(0, 128)
        dim = tl.arange(0, 128)
        # After forming the run base, all addresses are affine in row and dim.
        source_base = source + start.to(tl.int64) * row_stride + head * head_stride
        data = tl.load(source_base + row[:, None] * row_stride + dim[None, :], row[:, None] < length, other=0)
        tl.store(output + row[:, None] * 128 + dim[None, :], data, row[:, None] < write_rows)

    @triton.jit
    def _pack_eagle_kv_pages_kernel(
        key,
        value,
        page_runs,
        k_out,
        v_out,
        pages,
        k_stride_t: tl.constexpr,
        k_stride_h: tl.constexpr,
        v_stride_t: tl.constexpr,
        v_stride_h: tl.constexpr,
    ):
        task = tl.program_id(0)
        page, head = task // 7, task % 7
        record = page_runs + page * 4
        start = tl.load(record)
        length = tl.load(record + 1)
        remaining = tl.load(record + 3)
        offset = (head * pages + page).to(tl.int64) * (128 * 128)
        first_write_rows = tl.where(remaining == 0, 128, length)
        _copy_eagle_page_run(key, k_out + offset, start, length, first_write_rows, k_stride_t, k_stride_h, head)
        _copy_eagle_page_run(value, v_out + offset, start, length, first_write_rows, v_stride_t, v_stride_h, head)
        if remaining > 0:
            start = tl.load(record + 2)
            offset += length * 128
            _copy_eagle_page_run(key, k_out + offset, start, remaining, 128 - length, k_stride_t, k_stride_h, head)
            _copy_eagle_page_run(value, v_out + offset, start, remaining, 128 - length, v_stride_t, v_stride_h, head)

    @triton.jit
    def _pack_eagle_qkv_kernel(
        query,
        key,
        value,
        q_index,
        k_index,
        q_out,
        k_out,
        v_out,
        q_stride_t: tl.constexpr,
        q_stride_h: tl.constexpr,
        k_stride_t: tl.constexpr,
        k_stride_h: tl.constexpr,
        v_stride_t: tl.constexpr,
        v_stride_h: tl.constexpr,
        source_rows,
        q_rows,
        k_rows,
        q_tiles,
        total_tiles,
        kv_head_major: tl.constexpr,
        grid_size: tl.constexpr,
        tile_rows: tl.constexpr,
    ):
        dim = tl.arange(0, 128)
        lane = tl.arange(0, tile_rows)
        # Each task owns one of the seven heads, keeping stores disjoint.
        for task in range(tl.program_id(0), total_tiles * 7, grid_size):
            tile, head = task // 7, task % 7
            if tile < q_tiles:
                dest = tile * tile_rows + lane
                write = dest < q_rows
                safe_dest = tl.where(write, dest, 0)
                row = tl.load(q_index + safe_dest, write, other=-1)
                valid = (row >= 0) & (row < source_rows)
                safe = tl.where(valid, row, 0).to(tl.int64)
                offset = safe[:, None] * q_stride_t + head * q_stride_h + dim[None, :]
                q_data = tl.load(query + offset, valid[:, None], other=0)
                tl.store(q_out + (safe_dest[:, None] * 7 + head) * 128 + dim[None, :], q_data, write[:, None])
            else:
                dest = (tile - q_tiles) * tile_rows + lane
                write = dest < k_rows
                safe_dest = tl.where(write, dest, 0)
                row = tl.load(k_index + safe_dest, write, other=-1)
                valid = (row >= 0) & (row < source_rows)
                safe = tl.where(valid, row, 0).to(tl.int64)
                k_offset = safe[:, None] * k_stride_t + head * k_stride_h + dim[None, :]
                v_offset = safe[:, None] * v_stride_t + head * v_stride_h + dim[None, :]
                k_data = tl.load(key + k_offset, valid[:, None], other=0)
                v_data = tl.load(value + v_offset, valid[:, None], other=0)
                if kv_head_major:
                    dest_offset = (head * k_rows + safe_dest[:, None]) * 128 + dim[None, :]
                else:
                    dest_offset = (safe_dest[:, None] * 7 + head) * 128 + dim[None, :]
                tl.store(k_out + dest_offset, k_data, write[:, None])
                tl.store(v_out + dest_offset, v_data, write[:, None])

    @triton.jit
    def _pool_eagle_tile(
        source, records, output, task, source_rows, head_major: tl.constexpr, tile_channels: tl.constexpr
    ):
        begin = tl.load(records + task * 2)
        length = tl.load(records + task * 2 + 1)
        channel = tl.arange(0, tile_channels)
        acc = tl.full((tile_channels,), 0, tl.float32)
        for offset in range(0, 128, 8):
            row = offset + tl.arange(0, 8)
            valid = row < length
            # Masking the load alone can still compute an invalid address on Ascend.
            safe_row = begin + tl.where(valid, row, 0)
            if head_major:
                offsets = (
                    (channel[None, :] // 128) * source_rows * 128 + safe_row[:, None] * 128 + channel[None, :] % 128
                )
            else:
                offsets = safe_row[:, None] * 896 + channel[None, :]
            values = tl.load(source + offsets, valid[:, None] & (channel[None, :] < 896), other=0)
            acc += tl.sum(values.to(tl.float32), axis=0)
        tl.store(output + task * 896 + channel, acc / length.to(tl.float32), channel < 896)

    @triton.jit
    def _eagle_pool_kernel(
        query,
        key,
        q_records,
        k_records,
        q_pool,
        k_pool,
        q_blocks,
        total_blocks,
        key_rows,
        kv_head_major: tl.constexpr,
        grid_size: tl.constexpr,
        tile_channels: tl.constexpr,
    ):
        for task in range(tl.program_id(0), total_blocks, grid_size):
            if task < q_blocks:
                _pool_eagle_tile(query, q_records, q_pool, task, 0, False, tile_channels)
            else:
                _pool_eagle_tile(key, k_records, k_pool, task - q_blocks, key_rows, kv_head_major, tile_channels)

    @triton.jit
    def _pool_eagle_head(source, records, output, block, head, source_rows, head_major: tl.constexpr):
        begin = tl.load(records + block * 2).to(tl.int64)
        length = tl.load(records + block * 2 + 1)
        row = tl.arange(0, 128)
        dim = tl.arange(0, 128)
        if head_major:
            base = source + head.to(tl.int64) * source_rows * 128
            stride: tl.constexpr = 128
        else:
            base = source + head * 128
            stride: tl.constexpr = 896
        base += begin * stride
        if length == 128:
            values = tl.load(base + row[:, None] * stride + dim[None, :])
        else:
            valid = row < length
            safe = tl.where(valid, row, 0)
            values = tl.load(base + safe[:, None] * stride + dim[None, :], valid[:, None], other=0)
        mean = tl.sum(values.to(tl.float32), axis=0) / length.to(tl.float32)
        tl.store(output + (block * 7 + head) * 128 + dim, mean)

    @triton.jit
    def _eagle_pool_head_kernel(
        query, key, q_records, k_records, q_pool, k_pool, q_blocks, total_blocks, key_rows, grid_size: tl.constexpr
    ):
        for task in range(tl.program_id(0), total_blocks * 7, grid_size):
            block, head = task // 7, task % 7
            if block < q_blocks:
                _pool_eagle_head(query, q_records, q_pool, block, head, 0, False)
            else:
                _pool_eagle_head(key, k_records, k_pool, block - q_blocks, head, key_rows, True)


@torch.library.custom_op("vllm_omni::pack_eagle_qkv", mutates_args=())
def pack_eagle_qkv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_index: torch.Tensor,
    k_index: torch.Tensor,
    kv_head_major: bool = False,
    backend: str = "torch",
    k_page_runs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack TND queries and KV in TND or head-contiguous NPSD."""
    if backend not in ("torch", "torch_npsd", "triton", "triton_page"):
        raise ValueError(f"Unsupported Eagle pack backend {backend!r}")
    triton_supported = (
        backend in ("triton", "triton_page")
        and eagle_preprocess_npu_supported(query, key, value)
        and query.size(0) == key.size(0) == value.size(0)
    )
    pages, extra_rows = divmod(k_index.numel(), BLOCK_SIZE)
    if (
        backend == "triton_page"
        and triton_supported
        and kv_head_major
        and pages
        and not extra_rows
        and k_page_runs is not None
        and k_page_runs.shape == (pages, 4)
        and k_page_runs.dtype == torch.int32
        and k_page_runs.device == key.device
        and k_page_runs.is_contiguous()
    ):
        k_out = key.new_empty((7, pages * BLOCK_SIZE, 128))
        v_out = value.new_empty(k_out.shape)
        _pack_eagle_kv_pages_kernel[(pages * 7,)](
            key, value, k_page_runs, k_out, v_out, pages, *key.stride()[:2], *value.stride()[:2]
        )
        return _gather_eagle_query(query, q_index), k_out, v_out
    if backend != "triton" or not triton_supported:
        invalid = k_index < 0
        safe = k_index.clamp_min(0)
        transpose_first = (
            backend == "torch_npsd" and kv_head_major and k_index.numel() > max(key.size(0), value.size(0))
        )
        packed_key = _gather_eagle_kv(key, safe, invalid, kv_head_major, transpose_first)
        packed_value = _gather_eagle_kv(value, safe, invalid, kv_head_major, transpose_first)
        return _gather_eagle_query(query, q_index), packed_key, packed_value
    q_out, k_out, v_out = _pack_shapes(query, key, value, q_index, k_index, kv_head_major)
    tile_rows = 32
    q_tiles, k_tiles = triton.cdiv(q_index.numel(), tile_rows), triton.cdiv(k_index.numel(), tile_rows)
    grid = min(_VECTOR_CORES, (q_tiles + k_tiles) * 7)
    _pack_eagle_qkv_kernel[(grid,)](
        query,
        key,
        value,
        q_index,
        k_index,
        q_out,
        k_out,
        v_out,
        *query.stride()[:2],
        *key.stride()[:2],
        *value.stride()[:2],
        query.size(0),
        q_index.numel(),
        k_index.numel(),
        q_tiles,
        q_tiles + k_tiles,
        kv_head_major,
        grid,
        tile_rows,
    )
    return q_out, k_out, v_out


def _gather_eagle_query(query: torch.Tensor, q_index: torch.Tensor) -> torch.Tensor:
    return query.index_select(0, q_index) if q_index.numel() else query.new_empty((0, *query.shape[1:]))


def _gather_eagle_kv(
    source: torch.Tensor,
    indices: torch.Tensor,
    invalid: torch.Tensor,
    kv_head_major: bool,
    transpose_first: bool,
) -> torch.Tensor:
    if transpose_first:
        # Layout-convert the smaller source before expanding it into physical pages.
        npsd = source.transpose(0, 1).contiguous()
        return npsd.index_select(1, indices).masked_fill_(invalid[None, :, None], 0)
    packed = source.index_select(0, indices).masked_fill_(invalid[:, None, None], 0)
    return packed.transpose(0, 1).contiguous() if kv_head_major else packed


@pack_eagle_qkv.register_fake
def _pack_shapes(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_index: torch.Tensor,
    k_index: torch.Tensor,
    kv_head_major: bool = False,
    backend: str = "torch",
    k_page_runs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def kv_shape(tensor: torch.Tensor) -> tuple[int, int, int]:
        heads, dim = tensor.shape[1:]
        return (heads, k_index.numel(), dim) if kv_head_major else (k_index.numel(), heads, dim)

    return (
        query.new_empty((q_index.numel(), *query.shape[1:])),
        key.new_empty(kv_shape(key)),
        value.new_empty(kv_shape(value)),
    )


def _pool_reference(source: torch.Tensor, records: torch.Tensor) -> torch.Tensor:
    # Keep temporaries bounded. Each record describes an independent contiguous
    # block and accounts for query tails without padding one job into the next.
    output = source.new_empty((records.size(0), *source.shape[1:]))
    block_offsets = torch.arange(BLOCK_SIZE, dtype=torch.int32, device=source.device)
    for start in range(0, records.size(0), 64):
        begins, lengths = records[start : start + 64].unbind(1)
        valid = block_offsets[None, :] < lengths[:, None]
        rows = begins[:, None] + torch.where(valid, block_offsets[None, :], 0)
        data = source.index_select(0, rows.flatten()).unflatten(0, rows.shape)
        total = data.float().masked_fill(~valid[..., None, None], 0).sum(dim=1)
        output[start : start + begins.numel()] = total / lengths[:, None, None]
    return output


@torch.library.custom_op("vllm_omni::eagle_pool_blocks", mutates_args=())
def eagle_pool_blocks(
    query: torch.Tensor,
    key: torch.Tensor,
    q_records: torch.Tensor,
    k_records: torch.Tensor,
    kv_head_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce whole packed Q and K blocks in FP32, using their actual lengths."""
    key_tnd = key.transpose(0, 1) if kv_head_major else key
    if not (eagle_preprocess_npu_supported(query, key_tnd, key_tnd) and query.is_contiguous() and key.is_contiguous()):
        return _pool_reference(query, q_records), _pool_reference(key_tnd, k_records)
    q_pool, k_pool = _pool_shapes(query, key, q_records, k_records, kv_head_major)
    tasks = q_records.size(0) + k_records.size(0)
    if kv_head_major and os.getenv("H3_VDN_EAGLE_POOL_BACKEND") == "head":
        grid = min(_VECTOR_CORES, tasks * 7)
        _eagle_pool_head_kernel[(grid,)](
            query, key, q_records, k_records, q_pool, k_pool, q_records.size(0), tasks, key_tnd.size(0), grid
        )
        return q_pool, k_pool
    grid = min(_VECTOR_CORES, tasks)
    _eagle_pool_kernel[(grid,)](
        query,
        key,
        q_records,
        k_records,
        q_pool,
        k_pool,
        q_records.size(0),
        tasks,
        key_tnd.size(0),
        kv_head_major,
        grid,
        1024,
    )
    return q_pool, k_pool


@eagle_pool_blocks.register_fake
def _pool_shapes(
    query: torch.Tensor,
    key: torch.Tensor,
    q_records: torch.Tensor,
    k_records: torch.Tensor,
    kv_head_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    key_heads = key.size(0 if kv_head_major else 1)
    return query.new_empty((q_records.size(0), *query.shape[1:])), key.new_empty(
        (k_records.size(0), key_heads, key.size(2))
    )


def _score_groups(groups: Sequence[int]) -> Iterator[tuple[int, int, int, int, int, int]]:
    return zip(*(iter(groups),) * 6, strict=True)


@torch.library.custom_op("vllm_omni::eagle_grouped_score", mutates_args=())
def eagle_grouped_score(
    q_pool: torch.Tensor,
    k_pool: torch.Tensor,
    block_table: torch.Tensor,
    groups: list[int],
    scale: float,
    score_elements: int,
    score_key_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply batched QK and scale for each same-geometry group."""
    heads, dim = q_pool.shape[1:]
    gathered = k_pool.index_select(0, score_key_pages) if score_key_pages is not None else None
    key_start = 0
    scores = []
    for job, count, qb, kb, q_start, _ in _score_groups(groups):
        q = q_pool[q_start : q_start + count * qb].view(count, qb, heads, dim).transpose(1, 2)
        if gathered is None:
            indices = block_table[job : job + count, :kb].reshape(-1)
            k = k_pool.index_select(0, indices)
        else:
            key_end = key_start + count * kb
            k = gathered[key_start:key_end]
            key_start = key_end
        k = k.view(count, kb, heads, dim).permute(0, 2, 3, 1)
        scores.append((torch.matmul(q, k) * scale).flatten())
    return torch.cat(scores)


@eagle_grouped_score.register_fake
def _score_shape(
    q_pool: torch.Tensor,
    k_pool: torch.Tensor,
    block_table: torch.Tensor,
    groups: list[int],
    scale: float,
    score_elements: int,
    score_key_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    return q_pool.new_empty((score_elements * q_pool.size(1),))


@torch.library.custom_op(
    "vllm_omni::eagle_select_mask",
    mutates_args=(),
    schema="(Tensor scores, Tensor protection, SymInt[] groups, SymInt heads, float sparsity, "
    "bool return_counts=True, SymInt[]? full_groups=None) -> (Tensor, Tensor?)",
)
def eagle_select_mask(
    scores: torch.Tensor,
    protection: torch.Tensor,
    groups: list[int],
    heads: int,
    sparsity: float,
    return_counts: bool = True,
    full_groups: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Retain threshold ties, OR in structural protection and clear padded cells."""
    mask = torch.zeros((protection.size(0), heads, *protection.shape[1:]), dtype=torch.int8, device=scores.device)
    if full_groups:
        for job, count, qb, kb in zip(*(iter(full_groups),) * 4, strict=True):
            mask[job : job + count, :, :qb, :kb] = 1
    for job, count, qb, kb, _, offset in _score_groups(groups):
        probs = scores.narrow(0, offset * heads, count * heads * qb * kb).view(count, heads, qb, kb).softmax(dim=-1)
        keep = math.ceil(kb * (1 - sparsity))
        threshold = probs.topk(keep, dim=-1).values[..., -1:]
        selected = (probs >= threshold) | protection[job : job + count, None, :qb, :kb]
        mask[job : job + count, :, :qb, :kb] = selected
    return mask, mask.sum(dim=-1, dtype=torch.int32) if return_counts else None


@eagle_select_mask.register_fake
def _mask_shapes(
    scores: torch.Tensor,
    protection: torch.Tensor,
    groups: list[int],
    heads: int,
    sparsity: float,
    return_counts: bool = True,
    full_groups: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    jobs, qb, kb = protection.shape
    mask = scores.new_empty((jobs, heads, qb, kb), dtype=torch.int8)
    counts = scores.new_empty((jobs, heads, qb), dtype=torch.int32) if return_counts else None
    return mask, counts
