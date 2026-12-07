"""Carry the existing first weight slot from the previous DiT forward."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import time

from torch.distributed import get_rank

from frame_reduce_arrivals import mark, suspend_markers


step_identity = ContextVar("k5_cross_step_identity", default=None)
next_prefetch = ContextVar("k5_next_first_weight_identity", default=None)


def bind_euler_pass(step_profiler, *, total_steps, sampler):
    if os.environ.get("K5_CROSS_STEP_PREFETCH") != "1" or sampler != "euler" or total_steps < 2:
        return step_profiler
    trigger = int(os.environ.get("K5_CROSS_STEP_TRIGGER_BLOCK", "49"))
    if trigger not in (49, 50):
        raise ValueError(f"Unsupported K5 first-weight prefetch trigger {trigger}")
    pass_identity = object()

    @contextmanager
    def step_context(index):
        today = step_identity.set((pass_identity, index))
        following = ((pass_identity, index + 1), trigger - 1) if index + 1 < total_steps else None
        tomorrow = next_prefetch.set(following)
        try:
            with step_profiler(index):
                yield
        finally:
            next_prefetch.reset(tomorrow)
            step_identity.reset(today)

    return step_context


class CrossStepFirstWeight:
    _carried_first = None

    def _prefetch_next_first(self, previous_use):
        with suspend_markers():
            ready = self._prefetch(0, previous_use)
        return ready

    def _submit(self, index):
        if index != 0 or self._carried_first is None:
            return super()._submit(index)
        expected, submitted_ns, future, trigger = self._carried_first
        self._carried_first = None
        if step_identity.get() != expected:
            if not future.cancel():
                future.result()
            return super()._submit(index)
        mark("lo_submit_enter", index=0)
        mark("lo_first_prefetch_carried", index=0)
        self.futures[0] = future
        print(f"K5_CROSS_STEP_USE rank={get_rank()} previous_submit_ns={submitted_ns} "
              f"adopt_ns={time.perf_counter_ns()} submitted={int(future.done())} trigger={trigger+1} "
              f"step={expected[-1]+1}", flush=True)

    @contextmanager
    def layer(self, index):
        with super().layer(index) as layer:
            yield layer
        next_trial = next_prefetch.get()
        if next_trial is not None and index == next_trial[1]:
            next_identity, trigger = next_trial
            previous_use = self.compute_done[trigger % self.num_slots]
            if (self._carried_first is not None or len(self.blocks) != 50
                    or self.num_slots not in (2, 3) or trigger % self.num_slots != 0):
                raise RuntimeError("Cross-step Block 1 must reuse the slot just released by Block 49")
            assert self.executor is not None and previous_use is not None
            submitted_ns = time.perf_counter_ns()
            future = self.executor.submit(self._prefetch_next_first, previous_use)
            self._carried_first = (next_identity, submitted_ns, future, trigger)

    def deactivate(self):
        try:
            super().deactivate()
        finally:
            self._carried_first = None
