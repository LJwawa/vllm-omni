# SPDX-License-Identifier: Apache-2.0
"""Ulysses collectives and branch scheduling for row-sharded VDN attention."""

import os

from same_service_control import enabled as framework_enabled
from dataclasses import dataclass

import torch

from frame_reduce_arrivals import mark
from vllm_omni.diffusion.attention.backends.vdnh3_laser_guard import prepare_during_output_guard
import torch.distributed as dist


@dataclass
class PendingExchange:
    receive: torch.Tensor
    _send: torch.Tensor
    _work: dist.Work

    def wait(self) -> torch.Tensor:
        self._work.wait()
        return self.receive


@dataclass
class RedistributedLinearInput:
    beta: torch.Tensor
    output_gate: torch.Tensor
    frame_mean: torch.Tensor
    head_start: int


def _exchange(send: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    receive = torch.empty_like(send)
    # Explicit counts select AllToAllV on HCCL. Each peer is one equal row shard.
    splits = [send.shape[1]] * send.shape[0]
    work = dist.all_to_all_single(receive.flatten(0, 1), send.flatten(0, 1), splits, splits, group, async_op=True)
    return PendingExchange(receive, send, work)


def start_head_exchange(local_rows: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    """[local rows, all heads, fields] -> [peers, local rows, local heads, fields]."""
    rows, heads, fields = local_rows.shape
    size = dist.get_world_size(group)
    if heads % size:
        raise ValueError(f"Cannot split {heads} VDN heads across {size} Ulysses ranks")
    send = local_rows.view(rows, size, heads // size, fields).transpose(0, 1).contiguous()
    return _exchange(send, group)


def start_qkv_exchange(qkv: torch.Tensor, heads: int, head_dim: int, group: dist.ProcessGroup) -> PendingExchange:
    """Pack Q, K and V for one forward exchange, preserving the fused RoPE input layout."""
    size = dist.get_world_size(group)
    if heads % size:
        raise ValueError(f"Cannot split {heads} VDN heads across {size} Ulysses ranks")
    send = qkv.view(qkv.shape[0], 3, size, heads // size, head_dim).permute(2, 0, 1, 3, 4).contiguous()
    return _exchange(send, group)


def start_row_exchange(global_rows: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    """[all rows, local heads, fields] -> [peers, local rows, local heads, fields]."""
    size = dist.get_world_size(group)
    return _exchange(global_rows.contiguous().unflatten(0, (size, -1)), group)


def restore_heads(exchange: PendingExchange) -> torch.Tensor:
    """[peers, local rows, local heads, fields] -> [local rows, all heads, fields]."""
    return exchange.wait().transpose(0, 1).flatten(1, 2)


def start_frame_mean(
    x: torch.Tensor,
    row_start: int,
    video: slice,
    per_frame: int,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, dist.Work]:
    """Sum complete and split frames in FP32 and start one counts-plus-sums reduction."""
    stats = x.new_zeros(((video.stop - video.start) // per_frame, x.shape[1] + 1), dtype=torch.float32)
    start = max(video.start, row_start)
    end = min(video.stop, row_start + x.shape[0])
    if start < end:
        first_frame, first_offset = divmod(start - video.start, per_frame)
        if first_offset:
            partial_end = min(end, start + per_frame - first_offset)
            stats[first_frame, :-1] = x[start - row_start : partial_end - row_start].sum(0, dtype=torch.float32)
            stats[first_frame, -1] = partial_end - start
            start = partial_end
            first_frame += 1
        complete_frames, tail_rows = divmod(end - start, per_frame)
        if complete_frames:
            complete_end = start + complete_frames * per_frame
            full = x[start - row_start : complete_end - row_start].unflatten(0, (complete_frames, per_frame))
            stats[first_frame : first_frame + complete_frames, :-1] = full.sum(1, dtype=torch.float32)
            stats[first_frame : first_frame + complete_frames, -1] = per_frame
            start = complete_end
        if tail_rows:
            last_frame = first_frame + complete_frames
            stats[last_frame, :-1] = x[start - row_start : end - row_start].sum(0, dtype=torch.float32)
            stats[last_frame, -1] = tail_rows
    from frame_reduce_arrivals import record_ready

    record_ready(stats)
    work = dist.all_reduce(stats, group=group, async_op=True)
    mark("allreduce_host_return")
    return stats, work


def finish_frame_mean(reduction: tuple[torch.Tensor, dist.Work]) -> torch.Tensor:
    stats, work = reduction
    work.wait()
    return (stats[:, :-1] / stats[:, -1:]).contiguous()


def linear_rows(window) -> slice:
    skip = int(window.anchor_frames == "both") * window.tokens_per_frame
    return slice(window.video_start + skip, window.video_end - skip)


def run_attention(block, x, rope_table, window, group, *, return_group=None, **packed):
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

    rank, size = dist.get_rank(group), dist.get_world_size(group)
    mark("attention_enter", device=True, sched=True)
    local_rows = x.shape[0]
    row_start = rank * local_rows
    heads, dim = block.num_heads, block.head_dim
    local_heads = heads // size
    total_rows = size * local_rows
    if rope_table is not None and rope_table.shape[0] != total_rows:
        raise ValueError(f"VDN SP8 needs global RoPE rows, got {rope_table.shape[0]} for {total_rows}")
    vdn = block.vdn
    linear = vdn.linear_attention
    rows = linear_rows(window)
    has_linear = not window.full_cover and rows.stop > rows.start
    overlap = os.environ.get("VDN_SP_SERIAL") != "1"
    if has_linear:
        mark("frame_stats_enter", device=True)
        stats = start_frame_mean(x, row_start, rows, window.tokens_per_frame, group)
        if not overlap:
            stats[1].wait()

    qkv = block.qkv_proj(x)[0]
    mark("qkv_exchange_enter")
    main = start_qkv_exchange(qkv, heads, dim, group)
    mark("qkv_exchange_exit")
    if not overlap:
        main.wait()
    del qkv

    softmax_gate = vdn.softmax_gate(x) if vdn.softmax_gate is not None else None
    if has_linear:
        beta = torch.sigmoid(linear.beta_proj(x)[0])
        output_gate = linear.output_gate(x).view(local_rows, heads, dim)
        aux_fields = [output_gate, beta.unsqueeze(-1)]
        if softmax_gate is not None:
            aux_fields.append(softmax_gate.unsqueeze(-1))
        auxiliary = start_head_exchange(torch.cat(aux_fields, dim=-1), group)
        if not overlap:
            auxiliary.wait()

    mark("qkv_wait_enter", device=True)
    received = main.wait().flatten(0, 1).flatten(1)
    mark("qkv_wait_exit", device=True)
    raw = received.view(total_rows, 3, local_heads, dim)
    reuse_qkv = (rope_table is not None and x.device.type == "npu"
                 and os.environ.get("K5_REUSE_SPLIT_QKV") == "1")
    q_raw, k_raw, v = raw.unbind(1)
    if not reuse_qkv:
        q_raw, k_raw, v = (tensor.contiguous() for tensor in (q_raw, k_raw, v))
    if rope_table is None:
        q, k = block.q_norm(q_raw), block.k_norm(k_raw)
    else:
        q, k, split_v, fallback_raw_q, _ = fused_qkv_split_norm_rope(
            received,
            block.q_norm.weight,
            block.k_norm.weight,
            rope_table,
            block.q_norm.variance_epsilon,
            num_heads=local_heads,
            num_kv_heads=local_heads,
            head_dim=dim,
        )
        if reuse_qkv:
            if fallback_raw_q is None:
                v = split_v.contiguous()
            else:
                q_raw, k_raw, v = (tensor.contiguous() for tensor in (q_raw, k_raw, v))
    del main, received, raw

    prepared = None

    def prepare_independent_linear_input() -> None:
        nonlocal prepared
        mark("laser_linear_prep_enter")
        mark("aux_wait_enter", device=True)
        aux = auxiliary.wait().flatten(0, 1)
        mark("aux_wait_exit", device=True)
        prepared = (
            aux,
            RedistributedLinearInput(
                beta=aux[:, :, dim].contiguous(),
                output_gate=aux[rows, :, :dim].contiguous().view(-1, local_heads * dim),
                frame_mean=finish_frame_mean(stats),
                head_start=rank * local_heads,
            ),
        )
        mark("laser_linear_prep_exit")

    if has_linear and overlap and os.environ.get("K5_LINEAR_PREP_WHILE_GUARD") == "1":
        token = prepare_during_output_guard.set(prepare_independent_linear_input)
        try:
            softmax = block._run_packed_attention(q, k, v, vdn_window=window, **packed)
        finally:
            prepare_during_output_guard.reset(token)
    else:
        softmax = block._run_packed_attention(q, k, v, vdn_window=window, **packed)
    if not has_linear:
        local_softmax = restore_heads(start_row_exchange(softmax, group))
        if softmax_gate is not None:
            local_softmax = local_softmax * softmax_gate.unsqueeze(-1).to(local_softmax.dtype)
        return block.out_proj(local_softmax.flatten(1))[0]

    if prepared is None:
        mark("aux_wait_enter", device=True)
        aux = auxiliary.wait().flatten(0, 1)
        mark("aux_wait_exit", device=True)
    else:
        aux, redistributed = prepared
    if softmax_gate is not None:
        softmax = softmax * aux[:, :, dim + 1 :].to(softmax.dtype)
    mark("softmax_return_submit_enter")
    if return_group is None or not (framework_enabled("K5_SOFTMAX_RETURN_AICPU")):
        return_group = group
    softmax_return = start_row_exchange(softmax, return_group)
    mark("softmax_return_submit_exit")
    if not overlap:
        softmax_return.wait()
    if prepared is None:
        redistributed = RedistributedLinearInput(
            beta=aux[:, :, dim].contiguous(),
            output_gate=aux[rows, :, :dim].contiguous().view(-1, local_heads * dim),
            frame_mean=finish_frame_mean(stats),
            head_start=rank * local_heads,
        )
    mark("linear_frontend_enter", device=True, sched=True)
    readout_rows, readout = linear(x, q_raw, k_raw, v, window, redistributed=redistributed)
    mark("linear_frontend_exit", device=True, sched=True)
    linear_output = readout.new_zeros((total_rows, local_heads, dim))
    linear_output[readout_rows] = readout.unflatten(1, (local_heads, dim))
    mark("linear_return_submit_enter", device=True)
    linear_return = start_row_exchange(linear_output, group)
    mark("linear_return_submit_exit")
    if not overlap:
        linear_return.wait()

    mark("softmax_return_wait_enter", device=True)
    projected = block.out_proj(restore_heads(softmax_return).flatten(1))[0]
    mark("softmax_return_projected", device=True)
    mark("linear_return_wait_enter", device=True)
    local_linear = restore_heads(linear_return).flatten(1)
    mark("linear_return_wait_exit", device=True)
    local_begin = max(0, readout_rows.start - row_start)
    local_end = min(local_rows, readout_rows.stop - row_start)
    if local_begin < local_end:
        local = slice(local_begin, local_end)
        projected[local] += vdn.to_out_linear(local_linear[local])[0]
    mark("attention_exit", device=True, sched=True)
    return projected
