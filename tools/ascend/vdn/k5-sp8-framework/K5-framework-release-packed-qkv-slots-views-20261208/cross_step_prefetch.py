"""Carry the first weight across consecutive Euler steps using its last slot use."""

from contextlib import contextmanager
from contextvars import ContextVar

from frame_reduce_arrivals import mark, suspend_markers
from uniform_lo_policy import carry_after


step_identity = ContextVar("k5_cross_step_identity", default=None)
next_prefetch = ContextVar("k5_next_first_weight_identity", default=None)
# The shared host staging module imports this for its legacy copy path.
native_for_carry = ContextVar("k5_native_first_weight_for_carry", default=False)


def bind_euler_pass(step_profiler, *, total_steps, sampler):
    if sampler != "euler" or total_steps < 2:
        return step_profiler
    pass_identity = object()

    @contextmanager
    def step_context(index):
        today = step_identity.set((pass_identity, index))
        following = (pass_identity, index + 1) if index + 1 < total_steps else None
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
            return self._prefetch(0, previous_use)

    def _submit(self, index):
        if index == 0 and self._carried_first is not None:
            expected, future = self._carried_first
            self._carried_first = None
            if step_identity.get() == expected:
                mark("lo_submit_enter", index=index)
                mark("lo_first_prefetch_carried", index=index)
                self.futures[index] = future
                return
            if not future.cancel():
                future.result()
        super()._submit(index)

    @contextmanager
    def layer(self, index):
        with super().layer(index) as layer:
            yield layer
        following = next_prefetch.get()
        if following is None or index != carry_after(len(self.blocks), self.num_slots):
            return
        previous_use = self.compute_done[0]
        if self._carried_first is not None or self.executor is None or previous_use is None:
            raise RuntimeError("The first slot must be released before submitting a cross-step prefetch")
        self._carried_first = (following, self.executor.submit(self._prefetch_next_first, previous_use))

    def deactivate(self):
        try:
            super().deactivate()
        finally:
            self._carried_first = None
