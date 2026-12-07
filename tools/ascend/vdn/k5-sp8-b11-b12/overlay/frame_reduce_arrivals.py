"""One compute-stream marker per frame-statistics collective on denoise step 4."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

_markers = None
_suppress = ContextVar("k5_suspend_prefetch_markers", default=False)


@contextmanager
def suspend_markers():
    token = _suppress.set(True)
    try:
        yield
    finally:
        _suppress.reset(token)


_current_block = 0
_detail = None
# Include both sides of the Block 8 -> 9 boundary, with neighboring controls.
_watched = range(6, 13)
_prefetch_markers = frozenset((
    "lo_queue_submit", "lo_b11_b12_dedicated_lane",
    "layer_enter", "lo_submit_enter", "lo_worker_enter", "lo_h2d_start",
    "lo_h2d_end", "lo_layout_ready", "lo_worker_exit", "lo_future_done",
    "lo_weights_visible", "softmax_return_submit_enter", "linear_return_submit_enter",
    "lo_first_prefetch_carried", "laser_output_check_begin", "laser_output_wait_begin",
    "laser_output_check_end", "laser_guard_flags_ready", "qkv_exchange_exit",
))


def enter_layer(index):
    global _current_block
    _current_block = index + 1
    mark("layer_enter", device=True, sched=True, index=index)


def mark(name, *, device=False, index=None, stream=None, sched=False):
    detail = _detail
    block = _current_block if index is None else index + 1
    if detail is None or _suppress.get() or (block not in _watched and name not in _prefetch_markers):
        return
    timestamp = time.perf_counter_ns()
    cpu_ns = time.thread_time_ns()
    counters = None
    if sched and block in _watched:
        try:
            counters = [int(value) for value in Path("/proc/thread-self/schedstat").read_text().split()]
        except OSError:
            pass
    event = None
    if device:
        event = torch.Event(device=torch.accelerator.current_stream().device, enable_timing=True)
        event.record(stream)
    detail.append((block, name, timestamp, cpu_ns, counters, event))


def _anchor():
    npu_event = torch.Event(device=torch.accelerator.current_stream().device, enable_timing=True)
    stream = torch.accelerator.current_stream()
    stream.synchronize()
    before_wall_ns = time.time_ns()
    before_ns = time.perf_counter_ns()
    npu_event.record(stream)
    npu_event.synchronize()
    after_ns = time.perf_counter_ns()
    after_wall_ns = time.time_ns()
    return npu_event, {
        "before_ns": before_ns,
        "after_ns": after_ns,
        "before_wall_ns": before_wall_ns,
        "after_wall_ns": after_wall_ns,
    }


def record_ready(stats):
    if _markers is None:
        return
    event = torch.Event(device=torch.accelerator.current_stream().device, enable_timing=True)
    mark("allreduce_host_submit")
    submitted_ns = time.perf_counter_ns()
    event.record()
    _markers.append((event, stats.numel(), submitted_ns))


@contextmanager
def observe(index, profile, *, receipt_dir=None):
    global _markers, _detail
    if index != 3 or not profile:
        yield
        return
    rank = dist.get_rank()
    begin, begin_clock = _anchor()
    markers = []
    _markers = markers
    details = []
    _detail = details
    try:
        yield
    finally:
        _markers = None
        _detail = None
    end, end_clock = _anchor()
    samples = [
        {"block": block, "elapsed_ms": begin.elapsed_time(event), "count": count, "submitted_ns": submitted_ns}
        for block, (event, count, submitted_ns) in enumerate(markers, 1)
    ]
    directory = Path(os.environ["K5_CAPTURE_CONTROL"]).parent if receipt_dir is None else receipt_dir
    path = directory / f"frame-arrivals-rank{rank}.json"
    path.write_text(json.dumps({
        "rank": rank,
        "step": index + 1,
        "begin": begin_clock,
        "end": end_clock,
        "anchor_elapsed_ms": begin.elapsed_time(end),
        "samples": samples,
    }, indent=2))


    detail = [
        {"block": block, "name": name, "host_ns": host_ns, "cpu_ns": cpu_ns,
         "schedstat_ns": counters, "device_elapsed_ms": None if event is None else begin.elapsed_time(event)}
        for block, name, host_ns, cpu_ns, counters, event in details
    ]
    path.with_name(f"block9-timeline-rank{rank}.json").write_text(json.dumps({
        "rank": rank,
        "step": index + 1,
        "begin": begin_clock,
        "end": end_clock,
        "anchor_elapsed_ms": begin.elapsed_time(end),
        "main_affinity": sorted(os.sched_getaffinity(0)),
        "detailed_blocks": list(_watched),
        "events": detail,
    }, indent=2))
