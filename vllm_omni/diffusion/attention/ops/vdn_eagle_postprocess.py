# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Restore packed Eagle attention output in natural VDN query order."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)


@dataclass(frozen=True)
class EagleRestorePlan:
    # Dense rows index a compact dense bank as -1 - row. Sparse rows index
    # the packed BSA bank directly. Padding is beyond the end of this map.
    source: torch.Tensor
    verified: dict[tuple[int, int, int, tuple[int, ...] | None], bool] = field(default_factory=dict, compare=False)
    sparse_gather: torch.Tensor | None = None


@dataclass(frozen=True)
class EaglePackedOutput:
    attended: torch.Tensor
    dense: torch.Tensor
    plan: EagleRestorePlan


def plan_eagle_restore(
    spans: Sequence[tuple[int, int, bool]], used: int, device: torch.device, *, sparse_gather: bool = False
) -> EagleRestorePlan:
    """Allocate an inverse ownership map from the execution order of the spans."""
    if not 0 < used < 2**31:
        raise ValueError("VDN Eagle restore requires a positive int32 row count")
    cursor = 0
    for start, stop, _ in sorted(spans):
        if start != cursor or not start < stop <= used:
            raise ValueError("VDN Eagle output spans must each own a disjoint range")
        cursor = stop
    if cursor != used:
        raise ValueError("VDN Eagle output spans must cover every used row")

    source = torch.empty(used, dtype=torch.int32, device="cpu")
    sparse_offset = dense_offset = 0
    for start, stop, dense in spans:
        count = stop - start
        if dense:
            source[start:stop] = -1 - torch.arange(dense_offset, dense_offset + count, dtype=torch.int32, device="cpu")
            dense_offset += count
        else:
            source[start:stop] = torch.arange(sparse_offset, sparse_offset + count, dtype=torch.int32, device="cpu")
            sparse_offset += count
    gather = source.clamp_min(0).to(device) if sparse_gather else None
    return EagleRestorePlan(source.to(device), sparse_gather=gather)


def restore_paged_eagle_gather(
    attended: torch.Tensor,
    dense_spans: Sequence[tuple[int, int]],
    dense_outputs: Sequence[torch.Tensor],
    plan: EagleRestorePlan,
    gate: torch.Tensor | None,
    total: int,
) -> torch.Tensor:
    """Gather sparse rows, write dense anchors back in place, then apply the gate."""
    assert plan.sparse_gather is not None
    output = attended.index_select(0, plan.sparse_gather)
    for (start, stop), dense in zip(dense_spans, dense_outputs, strict=True):
        output[start:stop].copy_(dense)
    used = output.size(0)
    if gate is not None:
        output.mul_(gate[:used].unsqueeze(-1))
    if used < total:
        output = torch.cat((output, output.new_zeros((total - used, *output.shape[1:]))))
    return output


def restore_eagle_reference(
    attended: torch.Tensor, dense: torch.Tensor, source: torch.Tensor, gate: torch.Tensor | None, total: int
) -> torch.Tensor:
    if attended.size(0) and dense.size(0):
        indices = torch.where(source < 0, attended.size(0) - 1 - source, source)
        used = torch.cat((attended, dense)).index_select(0, indices)
    elif dense.size(0):
        used = dense.index_select(0, -1 - source)
    else:
        used = attended.index_select(0, source)
    if gate is not None:
        used.mul_(gate[: source.numel()].unsqueeze(-1))
    return torch.cat((used, used.new_zeros((total - source.numel(), *used.shape[1:])))) if total > len(used) else used


if HAS_TRITON:

    @triton.jit
    def _eagle_postprocess_kernel(
        attended,
        dense,
        source,
        gate,
        output,
        sparse_rows,
        dense_rows,
        used,
        total,
        heads: tl.constexpr,
        gate_stride_row: tl.constexpr,
        gate_stride_head: tl.constexpr,
        has_gate: tl.constexpr,
        has_sparse: tl.constexpr,
        has_dense: tl.constexpr,
        grid_size: tl.constexpr,
        tile_rows: tl.constexpr,
    ):
        dim = tl.arange(0, 128)
        for task in range(tl.program_id(0), tl.cdiv(total, tile_rows) * heads, grid_size):
            # A task owns one real head. With a flattened power-of-two channel
            # tile, head 7 in an H=7 row addresses head 0 in the following row.
            head = task % heads
            channel = head * 128 + dim
            row = (task // heads) * tile_rows + tl.arange(0, tile_rows)
            src = tl.load(source + row, row < used, other=0)
            active = row[:, None] < used
            data = tl.full((tile_rows, 128), 0, tl.float32)
            if has_sparse:
                keep = (src >= 0) & (src < sparse_rows)
                safe = tl.where(keep, src, 0).to(tl.int64)
                data = tl.load(
                    attended + safe[:, None] * (heads * 128) + channel[None, :],
                    active & keep[:, None],
                    other=0,
                ).to(tl.float32)
            if has_dense:
                dense_src = -1 - src
                keep = (dense_src >= 0) & (dense_src < dense_rows)
                safe = tl.where(keep, dense_src, 0).to(tl.int64)
                dense_data = tl.load(
                    dense + safe[:, None] * (heads * 128) + channel[None, :],
                    active & keep[:, None],
                    other=0,
                ).to(tl.float32)
                data = tl.where(keep[:, None], dense_data, data)
            if has_gate:
                safe_row = tl.where(row < used, row, 0)
                g = tl.load(gate + safe_row[:, None] * gate_stride_row + head * gate_stride_head, active, other=0)
                data *= g.to(tl.float32)
            tl.store(
                output + row[:, None].to(tl.int64) * (heads * 128) + channel[None, :],
                data,
                row[:, None] < total,
            )


def _native_supported(attended: torch.Tensor, dense: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and attended.device.type == "npu"
        and attended.dtype == torch.bfloat16
        and 1 <= attended.size(1) <= 8
        and attended.size(2) == 128
        and attended.is_contiguous()
        and dense.is_contiguous()
    )


@torch.library.custom_op("vllm_omni::eagle_restore_gate", mutates_args=())
def eagle_restore_gate(
    attended: torch.Tensor, dense: torch.Tensor, source: torch.Tensor, gate: torch.Tensor | None, total: int
) -> torch.Tensor:
    """Restore sparse and dense rows, apply the BF16 gate, and zero the padding."""
    used = source.numel()
    if (
        attended.ndim != 3
        or dense.ndim != 3
        or attended.shape[1:] != dense.shape[1:]
        or attended.dtype != dense.dtype
        or attended.device != dense.device
        or source.device != attended.device
        or source.ndim != 1
        or source.dtype != torch.int32
        or not source.is_contiguous()
        or not 0 < used <= total
        or attended.size(0) + dense.size(0) != used
        or (
            gate is not None
            and (
                gate.ndim != 2
                or gate.size(0) < used
                or gate.size(1) != attended.size(1)
                or gate.device != attended.device
                or gate.dtype != attended.dtype
            )
        )
    ):
        raise ValueError("Invalid packed VDN Eagle restore inputs")
    if not _native_supported(attended, dense):
        return restore_eagle_reference(attended, dense, source, gate, total)
    output = _restore_shape(attended, dense, source, gate, total)
    heads = attended.size(1)
    tile_rows = 32
    grid = min(40, triton.cdiv(total, tile_rows) * heads)
    _eagle_postprocess_kernel[(grid,)](
        attended,
        dense,
        source,
        gate if gate is not None else attended,
        output,
        attended.size(0),
        dense.size(0),
        used,
        total,
        heads,
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        gate is not None,
        bool(attended.size(0)),
        bool(dense.size(0)),
        grid,
        tile_rows,
    )
    return output


@eagle_restore_gate.register_fake
def _restore_shape(
    attended: torch.Tensor, dense: torch.Tensor, source: torch.Tensor, gate: torch.Tensor | None, total: int
) -> torch.Tensor:
    return attended.new_empty((total, *attended.shape[1:]))


def postprocess_eagle(packed: EaglePackedOutput, gate: torch.Tensor | None, total: int) -> torch.Tensor:
    """Keep a per-geometry bitwise check off the recurring forward path."""
    attended, dense, plan = packed.attended, packed.dense, packed.plan
    source = plan.source
    if not _native_supported(attended, dense):
        return eagle_restore_gate(attended, dense, source, gate, total)
    signature = (total, attended.size(1), attended.size(2), tuple(gate.stride()) if gate is not None else None)
    verified = plan.verified.get(signature)
    if verified is False or (verified is None and torch.npu.is_current_stream_capturing()):
        return restore_eagle_reference(attended, dense, source, gate, total)
    result = eagle_restore_gate(attended, dense, source, gate, total)
    if verified is None:
        reference = restore_eagle_reference(attended, dense, source, gate, total)
        # Compare BF16 storage bits so NaNs and signed zeros are checked too.
        matched = torch.equal(result.view(torch.int16), reference.view(torch.int16))
        plan.verified[signature] = matched
        if not matched:
            logger.warning_once("VDN Eagle postprocessing failed its bitwise comparison and is using Torch restore")
            return reference
        logger.info_once("VDN Eagle uses fused restore, softmax gate and padding")
    return result
