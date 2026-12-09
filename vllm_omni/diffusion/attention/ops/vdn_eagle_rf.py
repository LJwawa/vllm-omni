# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental Ascend RF scoring and selection for shared-page VDN attention."""

import atexit
import math
from functools import lru_cache

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from .vdn_eagle_preprocess import EaglePreprocessPlan, _score_groups

_VECTOR_CORES = 40
_SCORE_PACK_ROWS = 8
_SELECT_TILE = 256


@lru_cache(maxsize=16)
def eagle_rf_jobs(
    groups: tuple[int, ...],
    full_groups: tuple[int, ...],
    num_jobs: int,
    sparsity: float,
    device: torch.device,
) -> torch.Tensor:
    """Describe each job once per geometry, outside the attention hot path."""
    jobs = [(0, 0, 0, 0, 0)] * num_jobs
    for job, count, qb, kb, q_start, offset in _score_groups(groups):
        keep = math.ceil(kb * (1 - sparsity))
        for i in range(count):
            jobs[job + i] = (qb, kb, q_start + i * qb, offset + i * qb * kb, keep)
    for job, count, qb, kb in zip(*(iter(full_groups),) * 4, strict=True):
        jobs[job : job + count] = [(qb, kb, 0, 0, 0)] * count
    return torch.tensor(jobs, device="cpu", dtype=torch.int32).to(device)


atexit.register(eagle_rf_jobs.cache_clear)


if HAS_TRITON:

    @triton.jit
    def _eagle_rf_score_pack_kernel(
        q,
        k,
        table,
        jobs,
        qout,
        kout,
        n: tl.constexpr,
        qsize: tl.constexpr,
        ksize: tl.constexpr,
        stride: tl.constexpr,
        block: tl.constexpr,
        grid: tl.constexpr,
        heads: tl.constexpr,
    ):
        d = tl.arange(0, 128)
        i = tl.arange(0, block)
        nqt = qsize // block
        nkt = ksize // block
        for task in range(tl.program_id(0), n * heads * (nqt + nkt), grid):
            batch = task // (nqt + nkt)
            j, h = batch // heads, batch % heads
            tile = task % (nqt + nkt)
            active = tl.load(jobs + j * 5 + 4) > 0
            if tile < nqt:
                row = tile * block + i
                qb = tl.load(jobs + j * 5)
                start = tl.load(jobs + j * 5 + 2)
                valid = active & (row < qb)
                gather = tl.where(valid, start + row, 0)
                value = tl.load(q + (gather[:, None] * heads + h) * 128 + d[None, :], valid[:, None], other=0)
                tl.store(qout + (batch * qsize + row[:, None]) * 128 + d[None, :], value)
            else:
                row = (tile - nqt) * block + i
                kb = tl.load(jobs + j * 5 + 1)
                valid = active & (row < kb)
                gather = tl.load(table + j * stride + tl.where(valid, row, 0), valid, other=0)
                value = tl.load(k + (gather[:, None] * heads + h) * 128 + d[None, :], valid[:, None], other=0)
                tl.store(kout + (batch * ksize + row[:, None]) * 128 + d[None, :], value)

    @triton.jit
    def _eagle_rf_select_compact_kernel(
        probs,
        ranked,
        protection,
        mask,
        size: tl.constexpr,
        keys: tl.constexpr,
        keep: tl.constexpr,
        block: tl.constexpr,
        grid: tl.constexpr,
    ):
        lane = tl.arange(0, block)
        for tile in range(tl.program_id(0), tl.cdiv(size, block), grid):
            index = tile * block + lane
            valid = index < size
            row = tl.where(valid, index // keys, 0)
            value = tl.load(probs + index, valid, other=0)
            threshold = tl.load(ranked + row * keep + keep - 1, valid, other=0)
            protected = tl.load(protection + index, valid, other=0)
            tl.store(mask + index, (value >= threshold) | (protected != 0), valid)


def triton_eagle_grouped_score(
    q_pool: torch.Tensor, k_pool: torch.Tensor, plan: EaglePreprocessPlan, jobs: torch.Tensor, scale: float
) -> torch.Tensor:
    """Pack one regular batch for the Ascend Cube and restore compact BF16 scores."""
    groups = tuple(_score_groups(plan.groups))
    heads = q_pool.size(1)
    num_jobs, _, table_width = plan.protection.shape
    tile = _SCORE_PACK_ROWS
    q_pad = triton.cdiv(max(qb for _, _, qb, _, _, _ in groups), tile) * tile
    k_pad = triton.cdiv(max(kb for _, _, _, kb, _, _ in groups), tile) * tile
    batch = num_jobs * heads
    q_packed = q_pool.new_empty((batch, q_pad, 128))
    k_packed = k_pool.new_empty((batch, k_pad, 128))
    grid = min(_VECTOR_CORES, batch * ((q_pad + k_pad) // tile))
    _eagle_rf_score_pack_kernel[(grid,)](
        q_pool,
        k_pool,
        plan.block_table,
        jobs,
        q_packed,
        k_packed,
        num_jobs,
        q_pad,
        k_pad,
        table_width,
        tile,
        grid,
        heads,
    )
    # The native batched matmul rounds to BF16 before applying the scale.
    scores = torch.bmm(q_packed, k_packed.transpose(1, 2))
    compact = [scores[job * heads : (job + count) * heads, :qb, :kb].reshape(-1) for job, count, qb, kb, _, _ in groups]
    return torch.cat(compact).mul_(scale)


@lru_cache(maxsize=8)
def _select_protection(protection: torch.Tensor, groups: tuple[int, ...], heads: int) -> tuple[torch.Tensor, ...]:
    # Store geometry constants in the score layout. Blocking transfers make the
    # cache safe to reuse on a different NPU stream.
    host = protection.cpu()
    return tuple(
        host[job : job + count, None, :qb, :kb].expand(count, heads, qb, kb).contiguous().to(protection.device)
        for job, count, qb, kb, _, _ in _score_groups(groups)
    )


atexit.register(_select_protection.cache_clear)


def triton_eagle_select(
    scores: torch.Tensor, plan: EaglePreprocessPlan, heads: int, sparsity: float, return_counts: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Use native BF16 softmax and TopK, then fuse the compact mask write."""
    num_jobs, qmax, kmax = plan.protection.shape
    mask = scores.new_zeros((num_jobs, heads, qmax, kmax), dtype=torch.int8)
    for job, count, qb, kb in zip(*(iter(plan.full_groups),) * 4, strict=True):
        mask[job : job + count, :, :qb, :kb] = 1

    guards = _select_protection(plan.protection, tuple(plan.groups), heads)
    for (job, count, qb, kb, _, offset), guard in zip(_score_groups(plan.groups), guards, strict=True):
        rows = count * heads * qb
        size = rows * kb
        probabilities = scores.narrow(0, offset * heads, size).view(rows, kb).softmax(dim=-1)
        keep = math.ceil(kb * (1 - sparsity))
        ranked = probabilities.topk(keep, dim=-1).values
        target = mask[job : job + count, :, :qb, :kb]
        contiguous = (qb, kb) == (qmax, kmax)
        out = target if contiguous else scores.new_empty((count, heads, qb, kb), dtype=torch.int8)
        grid = min(_VECTOR_CORES, triton.cdiv(size, _SELECT_TILE))
        _eagle_rf_select_compact_kernel[(grid,)](probabilities, ranked, guard, out, size, kb, keep, _SELECT_TILE, grid)
        if not contiguous:
            target.copy_(out)
    return mask, mask.sum(dim=-1, dtype=torch.int32) if return_counts else None
