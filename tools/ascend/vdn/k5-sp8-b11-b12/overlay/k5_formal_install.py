from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist

from check_dit_lo import attach_offload
from frame_reduce_arrivals import mark
from frozen_adaln import FrozenAdaLN
from queued_weight_h2d import verify_persistent_sources
from prepare_weights import ADAPTER, BASE
from vdn_lo import VDNLayerOffloader, branch_sources, indexed_sources
from vdn_lo_tail_native import NativeTailHostStaging
from vdn_w8a8 import enable_w8a8

from cross_step_prefetch import CrossStepFirstWeight


class PinnedFullVDNLayerOffloader(CrossStepFirstWeight, NativeTailHostStaging, VDNLayerOffloader):
    use_pinned_sources = True
    _lane_blocks = frozenset({10, 11})
    _lane_executor = None
    _lane_stream = None

    def _uses_lane(self, index):
        return index in self._lane_blocks and os.environ.get("K5_SP8_TARGETED_H2D_QUEUE") == "1"

    def _submit(self, index):
        if not self._uses_lane(index):
            return super()._submit(index)
        assert self._lane_executor is not None
        mark("lo_submit_enter", index=index)
        mark("lo_b11_b12_dedicated_lane", index=index)
        self.futures[index] = self._lane_executor.submit(
            self._prefetch, index, self.compute_done[index % self.num_slots],
        )
        mark("lo_submit_exit", index=index)

    def _weight_copy_stream(self, index):
        return self._lane_stream if self._uses_lane(index) else self.copy_stream

    def _close_lane(self):
        if self._lane_executor is not None:
            self._lane_executor.shutdown(wait=True, cancel_futures=True)
            self._lane_executor = None
        if self._lane_stream is not None:
            self._lane_stream.synchronize()
            self._lane_stream = None

    # Keep the same physical buffers for either logical rotation.
    def activate(self):
        logical_slots = self.num_slots
        self.num_slots = 3
        try:
            super().activate()
            if self._lane_executor is None:
                self._lane_stream = torch.Stream(device=self.device)
                self._lane_stream.wait_stream(self.copy_stream)
                self._lane_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="b11-b12-weight-copy")
                self._lane_executor.submit(torch.npu.set_device, self.device).result()
        except BaseException:
            self.deactivate()
            raise
        finally:
            self.num_slots = logical_slots

    def deactivate(self):
        logical_slots = self.num_slots
        self.num_slots = 3
        try:
            try:
                self._close_lane()
            finally:
                super().deactivate()
        finally:
            self.num_slots = logical_slots

    def park_device(self):
        # Release GPU slots and wait for their consumers before reusing the
        # same immutable, prechecked host allocations in the next request.
        try:
            try:
                self._close_lane()
            finally:
                VDNLayerOffloader.deactivate(self)
        finally:
            self._carried_first = None

    @contextmanager
    def run(self):
        self.activate()
        try:
            self.prepare_pinned_sources(range(len(self.blocks)))
        except BaseException:
            self.deactivate()
            raise
        with super().run():
            yield


def install(model, checkpoint, device):
    if Path(checkpoint.root).resolve() != ADAPTER.resolve():
        raise ValueError("K5 prebuilt overlay belongs to a different VDN adapter")
    work = ADAPTER.parents[2] / "K5-sp8"
    fused = work / "bake-full-01/fused"
    branch = ADAPTER / "linear_branch/model.safetensors"
    quant = work / "bake-w8a8-01/weights"
    fused_names, _ = indexed_sources(fused)
    branch_names, _ = branch_sources(branch)
    if set(checkpoint._loras) - fused_names.keys():
        raise ValueError("K5 overlay must cover every adapter target")
    if set(branch_names) != model.vdn_parameter_names():
        raise ValueError("K5 linear branch weights do not match the service model")
    enable_w8a8(model)
    FrozenAdaLN(model, device)

    placement = os.environ["K5_CACHE_PLACEMENT"]
    if placement != "all" or len(model.blocks) != 50:
        raise ValueError(f"Expected full prefetch of 50 DiT blocks: {placement}, {len(model.blocks)}")
    offload = PinnedFullVDNLayerOffloader(model, BASE, fused, branch, device, w8a8=quant, num_slots=3)
    print(
        f"K5_RESIDENT rank={dist.get_rank()} placement={placement} n=0 bytes=0 "
        f"lo={list(range(len(model.blocks)))}", flush=True,
    )
    offload._fixed_queue_indexes = (
        offload._lane_blocks | ({25} if dist.get_rank() in (6, 7) else set())
    )
    offload._targeted_queue_indexes = frozenset()
    attach_offload(model, offload)
    model.post_load_weights()
    from joint_replay import install as install_joint_replay

    install_joint_replay(model, device, offload)
    import rsi_observe

    forward = model.forward

    @wraps(forward)
    def forward_with_request_mode(*args, **kwargs):
        mode = rsi_observe._control().get("midblock_native_prefetch")
        if mode is None:
            return forward(*args, **kwargs)
        if mode not in (0, 1):
            raise ValueError(f"Invalid H2D mode {mode}")
        previous = offload.num_slots
        offload.num_slots = 3
        try:
            return forward(*args, **kwargs)
        finally:
            offload.num_slots = previous

    model.forward = forward_with_request_mode
    offload.prepare_pinned_sources(range(len(model.blocks)))
    verified = verify_persistent_sources(offload.pinned_sources)
    print(f"K5_QUEUE_PERSISTENT_H2D_READY rank={dist.get_rank()} buffers={verified}", flush=True)
    names = {*dict(model.named_parameters()), *dict(model.named_buffers())}
    checkpoint._loras.clear()
    print(f"K5_PROFILE_READY rank={dist.get_rank()} sp=8 tp=1 w8a8=1 adaln=1 blocks={len(model.blocks)}", flush=True)
    return names, offload
