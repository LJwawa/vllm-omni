"""Keep the Laser finite-output fallback while dispatching independent branch prep."""

from collections.abc import Callable
from contextvars import ContextVar

import torch

from frame_reduce_arrivals import mark


prepare_during_output_guard: ContextVar[Callable[[], None] | None] = ContextVar(
    "prepare_during_output_guard", default=None
)


def output_all_finite(out: torch.Tensor) -> bool:
    mark("laser_output_check_begin")
    ready_flag = torch.isfinite(out).all()
    prepare = prepare_during_output_guard.get()
    if prepare is None or out.device.type != "npu":
        mark("laser_output_wait_begin")
        valid = bool(ready_flag.item())
    else:
        host_flag = torch.empty((), dtype=ready_flag.dtype, device="cpu", pin_memory=True)
        host_flag.copy_(ready_flag, non_blocking=True)
        guard_ready = torch.Event(device=out.device)
        guard_ready.record(torch.accelerator.current_stream(out.device))
        mark("laser_output_prepare_begin")
        try:
            prepare()
        finally:
            # Wait only through the scalar transfer. Independent work queued
            # afterwards can continue, including when preparation raises.
            mark("laser_output_wait_begin")
            guard_ready.synchronize()
        valid = bool(host_flag.item())
    mark("laser_output_check_end")
    return valid
