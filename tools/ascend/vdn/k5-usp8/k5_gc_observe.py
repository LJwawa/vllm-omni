"""Request-scoped generation-2 observation for the K5 diagnostic clone."""
import gc
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import get_native_id
from time import perf_counter_ns, time_ns


_request = None
_step_index = None
_root = Path("/run-h3/vdn-usp8.TQChra/lab/results")


def _record_generation_two(phase, info):
    if info["generation"] != 2 or _request is None:
        return
    timestamp = perf_counter_ns()
    _request["events"].append([
        phase, timestamp, _step_index, get_native_id(), info["collected"], info["uncollectable"]
    ])


@contextmanager
def trace_step(index, control, rank):
    global _request, _step_index
    if not control.get("profile"):
        yield
        return
    if index == 0:
        if _record_generation_two in gc.callbacks:
            gc.callbacks.remove(_record_generation_two)
        _request = {
            "pid": os.getpid(),
            "rank": rank,
            "python": sys.version,
            "gc_enabled": gc.isenabled(),
            "threshold": gc.get_threshold(),
            "freeze_count": gc.get_freeze_count(),
            "gen2_before": gc.get_stats()[2]["collections"],
            "wall_anchor": [perf_counter_ns(), time_ns(), perf_counter_ns()],
            "steps": [],
            "events": [],
        }
        gc.callbacks.append(_record_generation_two)
    _step_index = index + 1
    started = perf_counter_ns()
    try:
        yield
    finally:
        _request["steps"].append([_step_index, started, perf_counter_ns(), get_native_id()])
        _step_index = None


def flush(control):
    global _request
    if not control.get("profile") or _request is None:
        return
    gc.callbacks.remove(_record_generation_two)
    record, _request = _request, None
    record["gen2_after"] = gc.get_stats()[2]["collections"]
    assert record["gen2_after"] - record["gen2_before"] == sum(
        row[0] == "stop" for row in record["events"]
    ), f"GC2 collection counter mismatch on rank {record['rank']}"
    destination = _root / control["attempt"] / f"gc2-rank{record['rank']}.json"
    destination.write_text(json.dumps(record, indent=2) + "\n")
