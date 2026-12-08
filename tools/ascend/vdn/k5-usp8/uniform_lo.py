"""One rank-local submission queue for every offloaded K5 DiT block."""

import ctypes
import json
import os
from pathlib import Path
import re
import subprocess

import torch
import torch.distributed as dist

from cross_step_prefetch import CrossStepFirstWeight
from frame_reduce_arrivals import mark
from queued_weight_h2d import copy_persistent_weight, verify_persistent_sources
from uniform_lo_policy import (
    NODE_HEADROOM_BYTES, STRIPE_BYTES, cache_plan, cpu_list, device_numa_nodes, native_cache_plan,
)
from vdn_lo import VDNLayerOffloader
from vdn_lo_numa_pinned import NUMAPinnedHostStaging


_NODE_PATH = Path("/sys/devices/system/node")


def _worker_topology(device):
    # torch uses CANN's user-visible ID, which can be remapped by device visibility.
    acl = ctypes.CDLL("libascendcl.so")
    lookup = acl.aclrtGetLogicDevIdByUserDevId
    lookup.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    lookup.restype = ctypes.c_int
    logic = ctypes.c_int32(-1)
    error = lookup(device.index, ctypes.byref(logic))
    if error or logic.value < 0:
        raise RuntimeError(f"CANN logic-device lookup failed for {device}: {error}")
    allowed_memory = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                          if line.startswith("Mems_allowed_list:"))
    allowed_cpus = os.sched_getaffinity(0)
    permitted = []
    for node in cpu_list(allowed_memory):
        cpus = cpu_list((_NODE_PATH / f"node{node}" / "cpulist").read_text().strip())
        if cpus & allowed_cpus:
            permitted.append(node)
    return logic.value, permitted


def _plan_replicas(workers, stripes):
    devices, permissions = zip(*workers, strict=True)
    if len(set(devices)) != len(devices):
        raise RuntimeError(f"Single-host SP8 requires distinct CANN logic devices: {devices}")
    paths = {int(path.name[4:]): path for path in _NODE_PATH.glob("node[0-9]*") if (path / "meminfo").is_file()}
    cpus = {node: cpu_list((path / "cpulist").read_text().strip()) for node, path in paths.items()}
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=10)
    topology = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True, timeout=10)
    homes = device_numa_nodes(mapping, topology, cpus)
    node_by_rank = [homes[device] for device in devices]
    allowed = set.intersection(*(set(nodes) for nodes in permissions))
    capacity = {}
    for node in sorted(allowed):
        meminfo = (paths[node] / "meminfo").read_text()
        free_bytes = int(re.search(r"\bMemFree:\s*(\d+)\s*kB", meminfo)[1]) * 1024
        capacity[node] = max(0, (free_bytes - NODE_HEADROOM_BYTES) // STRIPE_BYTES)
    distance = {node: dict(zip(sorted(paths), map(int, (paths[node] / "distance").read_text().split()), strict=True))
                for node in set(node_by_rank)}
    mode = os.environ["K5_NUMA_CACHE_POLICY"]
    if mode == "native_preferred":
        return native_cache_plan(node_by_rank, capacity, distance, stripes)
    if mode == "registered":
        groups, placement = cache_plan(node_by_rank, capacity, distance, stripes)
        return groups, placement, ()
    raise ValueError(f"Unknown K5 NUMA cache policy: {mode}")



class UniformLO(CrossStepFirstWeight, NUMAPinnedHostStaging, VDNLayerOffloader):
    def prepare_pinned_sources(self, offload_order):
        if self.pinned_sources is not None:
            return
        indexes = tuple(offload_order)
        packed_bytes = sum(self.blocks[index]["bytes"] for index in indexes)
        stripes = (packed_bytes + STRIPE_BYTES - 1) // STRIPE_BYTES
        rank, world = dist.get_rank(), dist.get_world_size()
        try:
            worker = (_worker_topology(self.device), None)
        except (AttributeError, OSError, RuntimeError, ValueError) as error:
            worker = (None, str(error))
        gathered = [None] * world
        dist.all_gather_object(gathered, worker)
        errors = {rank: error for rank, (_, error) in enumerate(gathered) if error is not None}
        if errors:
            raise RuntimeError(f"Cannot determine K5 worker topology: {errors}")

        response = [None]
        if rank == 0:
            try:
                response[0] = (_plan_replicas([topology for topology, _ in gathered], stripes), None)
            except (OSError, KeyError, TypeError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                response[0] = (None, str(error))
        dist.broadcast_object_list(response, src=0)
        plan, error = response[0]
        if error is not None:
            raise RuntimeError(f"Cannot allocate uniform K5 host caches: {error}")
        self.replica_ranks, self.replica_nodes, self.native_groups = plan
        self.local_groups = tuple(range(len(self.replica_ranks)))
        super().prepare_pinned_sources(indexes)
        try:
            verified = verify_persistent_sources(self.pinned_sources)
        except BaseException:
            self.deactivate()
            raise
        group = next(group for group, ranks in enumerate(self.replica_ranks) if rank in ranks)
        print("K5_UNIFORM_LO_READY " + json.dumps({
            "rank": rank, "logic_device": worker[0][0], "group": group, "slots": self.num_slots,
            "blocks": verified, "workers": 1, "copy_streams": 1, "h2d": "acl_queued",
            "source": "native" if group in self.native_groups else "registered",
        }), flush=True)

    def activate(self):
        if self.executor is not None:
            return
        super().activate()
        try:
            self.executor.submit(torch.npu.set_device, self.device).result()
        except BaseException:
            self.deactivate()
            raise

    def _copy_block_weights(self, index, slot, source):
        copy_persistent_weight(self.gpu_slots[slot][:source.numel()], source)

    @torch.inference_mode()
    def _prefetch(self, index, compute_done):
        source = self.pinned_sources[index]
        slot = index % self.num_slots
        assert self.copy_stream is not None
        ready = torch.Event(device=self.device)
        mark("lo_worker_enter", index=index)
        with self.copy_stream:
            if compute_done is not None:
                self.copy_stream.wait_event(compute_done)
            mark("lo_h2d_start", device=True, index=index, stream=self.copy_stream)
            mark("lo_queue_submit", index=index)
            self._copy_block_weights(index, slot, source)
            mark("lo_h2d_end", device=True, index=index, stream=self.copy_stream)
            for entry in self.blocks[index]["parameters"]:
                self._convert_weight_layout(entry, self._block_tensor(entry, slot))
            mark("lo_layout_ready", device=True, index=index, stream=self.copy_stream)
            ready.record(self.copy_stream)
        self.h2d_done[slot] = ready
        self.stats["blocks_read"] += 1
        mark("lo_worker_exit", index=index)
        return ready

    def park_device(self):
        try:
            # Release device slots, keeping immutable registered weights for the next request.
            VDNLayerOffloader.deactivate(self)
        finally:
            self._carried_first = None
