"""Cache selected offloaded blocks in immutable rank-local pinned host buffers."""

from contextlib import contextmanager
import os
import math
import time
from pathlib import Path

import torch

from frame_reduce_arrivals import mark
from queued_weight_h2d import copy_persistent_weight
import torch.distributed as dist

from vdn_lo_resident import ResidentVDNLayerOffloader


class PinnedHostStaging:
    hot_layers = (10, 24, 30, 41, 44)
    pinned_sources = None
    use_pinned_sources = False

    def prepare_pinned_sources(self, offload_order):
        if self.pinned_sources is not None:
            return
        assert set(self.hot_layers) <= set(offload_order)
        size = sum(self.blocks[index]["bytes"] for index in self.hot_layers)
        available_kib = next(
            int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        required = (128 * 1024**3) + size * dist.get_world_size()
        can_fit = torch.tensor(int(available_kib * 1024 >= required), dtype=torch.int32, device=self.device)
        dist.all_reduce(can_fit, op=dist.ReduceOp.MIN)
        if not can_fit.item():
            raise RuntimeError("Insufficient host memory for 128 GiB headroom after pinned LO allocation")

        started = time.perf_counter()
        stats = self.stats.copy()
        sources = {}
        for index in self.hot_layers:
            block = self.blocks[index]
            storage = torch.empty(block["bytes"], dtype=torch.uint8, device="cpu", pin_memory=True)
            assert storage.is_pinned()
            with memoryview(storage.numpy()) as target:
                for entry in block["parameters"]:
                    row_bytes = math.prod(entry["shape"][1:]) * 2
                    for source in entry["sources"]:
                        start = entry["buffer_offset"] + source["concat_offset"] * row_bytes
                        self._read_into(source, target[start : start + source["bytes"]])
            sources[index] = storage.view(torch.bfloat16)
        disk_bytes = self.stats["bytes_read"] - stats["bytes_read"]
        self.stats.update(stats)
        self.pinned_sources = sources
        print(f"K5_PINNED_SETUP rank={dist.get_rank()} bytes={size} payload_bytes={disk_bytes} "
              f"seconds={time.perf_counter() - started:.6f}", flush=True)

    @torch.inference_mode()
    def _prefetch(self, index, compute_done):
        source = self.pinned_sources.get(index) if self.use_pinned_sources else None
        if source is None:
            return super()._prefetch(index, compute_done)
        mark("lo_worker_enter", index=index)
        copy_stream = self._weight_copy_stream(index)
        assert copy_stream is not None
        slot = index % self.num_slots
        block = self.blocks[index]
        ready = torch.Event(device=self.device)
        with copy_stream:
            if compute_done is not None:
                copy_stream.wait_event(compute_done)
            mark("lo_h2d_start", device=True, index=index, stream=copy_stream)
            destination = self.gpu_slots[slot][: source.numel()]
            # Keep the carried first block identical in both frozen arms.
            queue_all = os.environ.get("K5_QUEUE_PERSISTENT_H2D_ACTIVE") == "1"
            queue_target = (
                os.environ.get("K5_SP8_TARGETED_H2D_QUEUE") == "1"
                and index in self._targeted_queue_indexes
            )
            queue_fixed = index in getattr(self, '_fixed_queue_indexes', ())
            if index != 0 and (queue_all or queue_target or queue_fixed):
                mark("lo_queue_submit", index=index)
                copy_persistent_weight(destination, source)
            else:
                destination.copy_(source, non_blocking=True)
            mark("lo_h2d_end", device=True, index=index, stream=copy_stream)
            for entry in block["parameters"]:
                self._convert_weight_layout(entry, self._block_tensor(entry, slot))
            mark("lo_layout_ready", device=True, index=index, stream=copy_stream)
            ready.record(copy_stream)
        self.h2d_done[slot] = ready
        self.stats["blocks_read"] += 1
        mark("lo_worker_exit", index=index)
        return ready

    def deactivate(self):
        try:
            super().deactivate()
        finally:
            self.pinned_sources = None



class PinnedResidentVDNLayerOffloader(PinnedHostStaging, ResidentVDNLayerOffloader):
    use_pinned_sources = True

    @contextmanager
    def run(self):
        self.activate()
        try:
            self.prepare_pinned_sources(self.offload_order)
        except BaseException:
            self.deactivate()
            raise
        with super().run():
            yield
