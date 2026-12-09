# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure Ulysses for both VDN attention branches."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

from .vdnh3 import VDNRedistributedLinearInput


def arm_step4_profile(directory: str):
    """Consume a local marker and profile only step four of this denoise pass."""
    root = Path(directory)
    try:
        (root / "step4.request").unlink()
    except FileNotFoundError:
        return None

    from torch_npu import profiler

    @contextmanager
    def capture():
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1, aic_metrics=profiler.AiCMetrics.PipeUtilization
            ),
            record_shapes=True,
            on_trace_ready=profiler.tensorboard_trace_handler(str(root), analyse_flag=False),
        ) as active:
            with torch.profiler.record_function("VDN_Eagle_DiT_step_4"):
                yield
            active.step()

    def step_profile(step):
        return capture() if step == 3 else nullcontext()

    return step_profile


@dataclass
class _PendingExchange:
    # Keep both buffers alive until the collective's wait.
    _send: torch.Tensor
    _receive: torch.Tensor
    _work: dist.Work

    def wait(self) -> torch.Tensor:
        self._work.wait()
        return self._receive


def _start_exchange(send: torch.Tensor, group: dist.ProcessGroup) -> _PendingExchange:
    receive = torch.empty_like(send)
    counts = [send.size(1)] * send.size(0)
    work = dist.all_to_all_single(receive.flatten(0, 1), send.flatten(0, 1), counts, counts, group, async_op=True)
    return _PendingExchange(send, receive, work)


def _start_sequence_to_heads(rows: torch.Tensor, group: dist.ProcessGroup) -> _PendingExchange:
    """Submit the exchange from row owners to head owners."""
    size = dist.get_world_size(group)
    send = rows.unflatten(1, (size, -1)).transpose(0, 1).contiguous()
    return _start_exchange(send, group)


def _start_heads_to_sequence(rows: torch.Tensor, group: dist.ProcessGroup) -> _PendingExchange:
    """Submit the exchange back to the original row owners."""
    size = dist.get_world_size(group)
    send = rows.contiguous().unflatten(0, (size, -1))
    return _start_exchange(send, group)


def _finish_heads_to_sequence(exchange: _PendingExchange) -> torch.Tensor:
    return exchange.wait().transpose(0, 1).flatten(1, 2)


def _local_frame_stats(x: torch.Tensor, row_start: int, rows: slice, frame_tokens: int) -> torch.Tensor:
    """Pack each frame's local sum and token count for one AllReduce."""
    stats = x.new_zeros(((rows.stop - rows.start) // frame_tokens, x.size(1) + 1), dtype=torch.float32)
    start, stop = max(row_start, rows.start), min(row_start + x.size(0), rows.stop)
    if start >= stop:
        return stats
    frame, offset = divmod(start - rows.start, frame_tokens)
    if offset:
        end = min(stop, start + frame_tokens - offset)
        stats[frame, :-1] = x[start - row_start : end - row_start].sum(0, dtype=torch.float32)
        stats[frame, -1] = end - start
        start, frame = end, frame + 1
    complete, tail = divmod(stop - start, frame_tokens)
    end = start + complete * frame_tokens
    if complete:
        full = x[start - row_start : end - row_start].unflatten(0, (complete, frame_tokens))
        stats[frame : frame + complete, :-1] = full.sum(1, dtype=torch.float32)
        stats[frame : frame + complete, -1] = frame_tokens
    if tail:
        stats[frame + complete, :-1] = x[end - row_start : stop - row_start].sum(0, dtype=torch.float32)
        stats[frame + complete, -1] = tail
    return stats


@torch.compiler.disable
def run_vdn_ulysses(block, x, rope_table, window, *, cu_seqlens, max_seqlen, packed_total, num_requests, video_layout):
    group = get_sp_group().ulysses_group
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    local_rows = x.size(0)
    heads, dim = block.num_heads, block.head_dim
    if (
        size != 8
        or heads != block.num_kv_heads
        or heads % size
        or packed_total != size * local_rows
        or num_requests != 1
        or (rope_table is not None and rope_table.size(0) != packed_total)
    ):
        raise ValueError("VDN USP8 needs equal sequence shards, global RoPE and matching Q/KV heads")
    local_heads = heads // size
    vdn = block.vdn
    linear = vdn.linear_attention
    trim = window.tokens_per_frame if window.anchor_frames == "both" else 0
    video_rows = slice(window.video_start + trim, window.video_end - trim)
    has_linear = not window.full_cover and video_rows.start < video_rows.stop
    row_start = rank * local_rows
    if has_linear:
        frame_stats = _local_frame_stats(x, row_start, video_rows, window.tokens_per_frame)
        frame_reduce = dist.all_reduce(frame_stats, group=group, async_op=True)

    qkv = block.qkv_proj(x)[0]
    qkv_dtype = qkv.dtype
    send = qkv.reshape(local_rows, 3, size, local_heads, dim).permute(2, 0, 1, 3, 4).contiguous()
    qkv_exchange = _start_exchange(send, group)
    del qkv, send

    spec = block.attention.effective_attention()[2]
    fuse_gate = spec is not None and spec.vdn_npu_eagle_fused_postprocess
    softmax_gate = vdn.softmax_gate(x).to(qkv_dtype) if vdn.softmax_gate is not None else None
    aux = []
    if has_linear:
        aux.extend(
            (linear.output_gate(x).reshape(local_rows, heads, dim), linear.beta_proj(x)[0].sigmoid().unsqueeze(-1))
        )
    if fuse_gate and softmax_gate is not None:
        aux.append(softmax_gate.unsqueeze(-1))
    aux_exchange = _start_sequence_to_heads(torch.cat(aux, dim=-1), group) if aux else None

    received = qkv_exchange.wait().flatten(0, 1)
    del qkv_exchange
    q_raw, k_raw, v = (part.contiguous() for part in received.unbind(1))
    if rope_table is None:
        q, k = block.q_norm(q_raw), block.k_norm(k_raw)
    else:
        q, k, _, _, _ = fused_qkv_split_norm_rope(
            received.flatten(1),
            block.q_norm.weight,
            block.k_norm.weight,
            rope_table,
            block.q_norm.variance_epsilon,
            num_heads=local_heads,
            num_kv_heads=local_heads,
            head_dim=dim,
        )
    del received

    # The fused Eagle postprocess consumes the redistributed softmax gate.
    exchanged = aux_exchange.wait().flatten(0, 1) if aux_exchange is not None else None
    del aux_exchange
    gate = exchanged[..., -1].contiguous() if exchanged is not None and fuse_gate and softmax_gate is not None else None
    softmax = block._run_packed_attention(
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        packed_total=packed_total,
        num_requests=num_requests,
        video_layout=video_layout,
        vdn_window=window,
        vdn_softmax_gate=gate,
        already_redistributed=True,
    )
    softmax_return = _start_heads_to_sequence(softmax, group)
    del softmax

    if has_linear:
        assert exchanged is not None
        frame_reduce.wait()
        redistributed = VDNRedistributedLinearInput(
            beta=exchanged[..., dim].contiguous(),
            output_gate=exchanged[video_rows, :, :dim].contiguous(),
            frame_mean=frame_stats[:, :-1] / frame_stats[:, -1:],
            head_start=rank * local_heads,
        )
        readout_rows, readout = linear(x, q_raw, k_raw, v, window, redistributed=redistributed)
        full = readout.new_zeros((packed_total, local_heads, dim))
        full[readout_rows] = readout.unflatten(1, (local_heads, dim))
        linear_return = _start_heads_to_sequence(full, group)
        del full

    softmax = _finish_heads_to_sequence(softmax_return)
    del softmax_return
    if softmax_gate is not None and not fuse_gate:
        softmax = softmax * softmax_gate.unsqueeze(-1)
    projected = block.out_proj(softmax.flatten(1))[0]
    if not has_linear:
        return projected

    local = _finish_heads_to_sequence(linear_return).flatten(1)
    start = max(0, readout_rows.start - row_start)
    stop = min(local_rows, readout_rows.stop - row_start)
    if start < stop:
        projected[start:stop] += vdn.to_out_linear(local[start:stop])[0]
    return projected
