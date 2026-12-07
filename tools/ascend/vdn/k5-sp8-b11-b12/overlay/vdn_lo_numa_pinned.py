"""Prepare three identical K5 host weight caches near the devices that read them."""

import ctypes
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from vdn_lo_shared_pinned import SharedPinnedHostStaging


def place_host_pages(address, size, nodes):
    allowed = os.sched_getaffinity(0)
    node_cpus = {}
    for node in set(nodes):
        ranges = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
        cpus = set()
        for item in ranges.split(","):
            first, _, last = item.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
        node_cpus[node] = cpus & allowed
        if not node_cpus[node]:
            raise RuntimeError(f"No permitted CPU on NUMA node {node}")

    stripe_bytes = 256 * 1024**2
    try:
        for stripe, offset in enumerate(range(0, size, stripe_bytes)):
            os.sched_setaffinity(0, node_cpus[nodes[stripe % len(nodes)]])
            ctypes.memset(address + offset, 0, min(stripe_bytes, size - offset))
    finally:
        os.sched_setaffinity(0, allowed)


def shmem_huge_kib(address):
    start = f"{address:x}-"
    matched = False
    with Path("/proc/self/smaps").open() as source:
        for line in source:
            if line.startswith(start):
                matched = True
            elif matched and line.startswith("ShmemPmdMapped:"):
                return int(line.split()[1])
    raise RuntimeError(f"K5 host mapping {address:#x} missing from smaps")


class NUMAPinnedHostStaging(SharedPinnedHostStaging):
    # The first two pairs use their PCIe-local sockets. The remaining four ranks
    # share a third replica without forcing 22 GiB into the low-memory node 2/3 pair.
    replica_ranks = ((0, 1), (2, 3), (4, 5, 6, 7))
    replica_nodes = ((6, 7), (4, 5), (1, 5, 7, 1, 5, 7, 0, 1))
    huge_page_groups = ()
    native_groups = ()
    local_groups = (0, 1)
    _native_allocations = None

    def prepare_pinned_sources(self, offload_order):
        if self.pinned_sources is not None:
            return
        indexes = tuple(offload_order)
        rank, world = dist.get_rank(), dist.get_world_size()
        if indexes != tuple(range(50)) or len(self.blocks) != 50 or world != 8:
            raise ValueError("NUMA host prefetch requires all 50 DiT blocks with SP8")
        group = next(i for i, ranks in enumerate(self.replica_ranks) if rank in ranks)
        leader = self.replica_ranks[group][0]
        nodes = self.replica_nodes[group]
        native = group in self.native_groups

        offsets = {}
        payload_bytes = 0
        for index in indexes:
            offsets[index] = payload_bytes
            payload_bytes += self.blocks[index]["bytes"]
        mapped_bytes = math.ceil(payload_bytes / mmap.PAGESIZE) * mmap.PAGESIZE
        required_bytes = mapped_bytes * len(self.replica_ranks) + 128 * 1024**3
        started = time.perf_counter()
        available = [None]
        if rank == 0:
            available[0] = next(
                int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        dist.broadcast_object_list(available, src=0)
        if available[0] < required_bytes:
            raise RuntimeError(f"Insufficient host memory for NUMA prepack: {available[0]} < {required_bytes}")

        file = None
        try:
            path = None
            if rank == leader and not native:
                file = os.fdopen(os.memfd_create(f"k5-weights-numa-{group}", os.MFD_CLOEXEC), "r+b")
                file.truncate(mapped_bytes)
                path = f"/proc/{os.getpid()}/fd/{file.fileno()}"
            paths = [None] * world
            dist.all_gather_object(paths, path)
            if not native:
                with open(paths[leader], "r+b") as backing:
                    self._mapping = mmap.mmap(backing.fileno(), mapped_bytes, access=mmap.ACCESS_WRITE)
                if group in self.huge_page_groups:
                    self._mapping.madvise(mmap.MADV_HUGEPAGE)
            dist.barrier()
            if file is not None:
                file.close()
                file = None

            digest = None
            read_bytes = 0
            sources = None
            address = None
            if native:
                if self.replica_ranks[group] != (rank,):
                    raise ValueError("The native host cache requires a private rank")
                sources, read_bytes, digest = self._pack_native(indexes, nodes[0], mapped_bytes - payload_bytes)
                print(f"K5_NATIVE_PINNED_REPLICA group={group} rank={rank} allocations={len(sources)} "
                      f"sha256={digest}", flush=True)
            else:
                address = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
            if rank == leader and not native:
                place_host_pages(address, mapped_bytes, nodes)
                read_bytes, digest = self._pack_replica(indexes, offsets)
                pages = next(
                    (line.split() for line in Path("/proc/self/numa_maps").read_text().splitlines()
                     if int(line.split()[0], 16) == address),
                    [],
                )
                placed = {
                    int(field[1:].split("=")[0]): int(field.split("=")[1])
                    for field in pages if field.startswith("N") and "=" in field
                }
                print(f"K5_NUMA_PINNED_REPLICA group={group} nodes={nodes} pages={json.dumps(placed)} sha256={digest}",
                      flush=True)
                page_count = mapped_bytes // mmap.PAGESIZE
                if sum(placed.values()) != page_count:
                    raise RuntimeError(f"NUMA replica {group} pages do not cover the packed weights: {placed}")
                # The third group intentionally shares a fallback cache across remote sockets.
                if group in self.local_groups and sum(placed.get(node, 0) for node in set(nodes)) < 0.9 * page_count:
                    raise RuntimeError(f"NUMA replica {group} was not allocated on the requested nodes: {placed}")
            checksums = [None] * world
            dist.all_gather_object(checksums, digest)
            if len({checksums[ranks[0]] for ranks in self.replica_ranks}) != 1:
                raise RuntimeError(f"K5 pinned replicas differ: {checksums}")

            if not native:
                acl = ctypes.CDLL("libascendcl.so")
                acl.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
                acl.aclrtHostRegisterV2.restype = ctypes.c_int
                acl.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
                acl.aclrtHostUnregister.restype = ctypes.c_int
                error = acl.aclrtHostRegisterV2(address, mapped_bytes, 0x10000000)
                if error:
                    raise RuntimeError(f"aclrtHostRegisterV2 on rank {rank} failed: {error}")
                self._registration = (acl, address)
                if rank == leader and self.huge_page_groups:
                    print(f"K5_NUMA_PINNED_THP group={group} shmem_pmd_kib={shmem_huge_kib(address)}", flush=True)
                sources = {
                    index: torch.frombuffer(self._mapping, dtype=torch.bfloat16,
                                            count=self.blocks[index]["bytes"] // 2, offset=offsets[index])
                    for index in indexes
                }
            self.pinned_sources = sources
            print(f"K5_SHARED_PINNED_READY rank={rank} bytes={payload_bytes} payload_bytes={read_bytes} "
                  f"blocks=50 seconds={time.perf_counter() - started:.6f}", flush=True)
        except BaseException:
            self._release_packed_weights()
            raise
        finally:
            if file is not None:
                file.close()

    def _pack_layer(self, index, payload):
        for entry in self.blocks[index]["parameters"]:
            row_bytes = math.prod(entry["shape"][1:]) * 2
            for source in entry["sources"]:
                start = entry["buffer_offset"] + source["concat_offset"] * row_bytes
                self._read_into(source, payload[start : start + source["bytes"]])

    def _finish_packing(self, saved_stats):
        read_bytes = self.stats["bytes_read"] - saved_stats["bytes_read"]
        self.stats.update(saved_stats)
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
        return read_bytes

    def _pack_replica(self, indexes, offsets):
        saved_stats = self.stats.copy()
        with memoryview(self._mapping) as payload:
            for index in indexes:
                start = offsets[index]
                self._pack_layer(index, payload[start : start + self.blocks[index]["bytes"]])
            digest = hashlib.sha256(payload).hexdigest()
        return self._finish_packing(saved_stats), digest

    def _pack_native(self, indexes, node, tail_padding, *, from_packed=False):
        acl = ctypes.CDLL("libascendcl.so")
        acl.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        acl.aclrtMallocHost.restype = ctypes.c_int
        acl.aclrtFreeHost.argtypes = [ctypes.c_void_p]
        acl.aclrtFreeHost.restype = ctypes.c_int
        if self._native_allocations is None:
            self._native_allocations = (acl, [])
        allowed = os.sched_getaffinity(0)
        ranges = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(",")
        cpus = set()
        for item in ranges:
            first, _, last = item.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
        saved_stats = self.stats.copy()
        digest = hashlib.sha256()
        sources = {}
        os.sched_setaffinity(0, cpus & allowed)
        try:
            for index in indexes:
                size = self.blocks[index]["bytes"]
                ptr = ctypes.c_void_p()
                error = acl.aclrtMallocHost(ctypes.byref(ptr), size)
                if error or ptr.value is None:
                    raise RuntimeError(f"aclrtMallocHost for block {index} failed: {error}")
                self._native_allocations[1].append(ptr)
                ctypes.memset(ptr, 0, size)
                backing = (ctypes.c_ubyte * size).from_address(ptr.value)
                with memoryview(backing).cast("B") as view:
                    if from_packed:
                        with memoryview(self._registered_block_sources[index].view(torch.uint8).numpy()) as packed:
                            view[:] = packed
                    else:
                        self._pack_layer(index, view)
                    digest.update(view)
                sources[index] = torch.frombuffer(backing, dtype=torch.bfloat16)
        finally:
            os.sched_setaffinity(0, allowed)
        # The mmap replica includes zero padding up to its last page.
        digest.update(bytes(tail_padding))
        read_bytes = 0 if from_packed else self._finish_packing(saved_stats)
        return sources, read_bytes, digest.hexdigest()

    def _release_packed_weights(self):
        super()._release_packed_weights()
        if self._native_allocations is not None:
            acl, allocations = self._native_allocations
            while allocations:
                error = acl.aclrtFreeHost(allocations[-1])
                if error:
                    raise RuntimeError(f"aclrtFreeHost failed: {error}")
                allocations.pop()
            self._native_allocations = None


class HugeNUMAPinnedHostStaging(NUMAPinnedHostStaging):
    # The fallback replica spans tight-memory nodes, where huge-page faults delay startup.
    huge_page_groups = (0, 1)


class NativeNUMAPinnedHostStaging(NUMAPinnedHostStaging):
    # Keep three replicas within the measured host memory budget.
    replica_ranks = ((0,), (1, 2, 3), (4, 5, 6, 7))
    replica_nodes = ((6,), (7, 4, 5), (1, 5, 7, 1, 5, 7, 0, 1))
    native_groups = (0,)
    local_groups = (1,)


class NativeBlock9HostStaging(NativeNUMAPinnedHostStaging):
    """Prepack matching native host backings for Block 9 on the late PCIe pair."""

    _registered_block_sources = None
    _block9_native = None
    _block9_index = 8
    _block9_ranks = (2, 3)
    _block9_node = 4

    def prepare_pinned_sources(self, offload_order):
        if self._registered_block_sources is None:
            super().prepare_pinned_sources(offload_order)
            rank = dist.get_rank()
            index = self._block9_index
            size = self.blocks[index]["bytes"]
            dist.barrier()
            if rank in self._block9_ranks:
                assert self._native_allocations is None
                lines = Path(f"/sys/devices/system/node/node{self._block9_node}/meminfo").read_text().splitlines()
                free = next(int(line.split()[-2]) * 1024 for line in lines if " MemFree:" in line)
                if free < size + 128 * 1024**2:
                    raise RuntimeError(f"Host NUMA node {self._block9_node}: {free} bytes free for {size} native bytes")
                source = self.pinned_sources[index]
                native, _, digest = self._pack_native((index,), self._block9_node, 0)
                # Hash the existing registered backing without copying it.
                with memoryview(source.view(torch.uint8).numpy()) as old_payload:
                    if hashlib.sha256(old_payload).hexdigest() != digest:
                        raise RuntimeError(f"Native Block 9 payload differs on rank {rank}")
                self._block9_native = native[index]
                print(f"K5_NATIVE_BLOCK9 rank={rank} block={index+1} node={self._block9_node} "
                      f"bytes={size} sha256={digest}", flush=True)
            self._registered_block_sources = self.pinned_sources
            dist.barrier()

        if self._block9_native is not None and os.environ.get("K5_NATIVE_BLOCK9_ACTIVE") == "1":
            self.pinned_sources = {**self._registered_block_sources,
                                   self._block9_index: self._block9_native}
        else:
            self.pinned_sources = self._registered_block_sources

    def _release_packed_weights(self):
        self._block9_native = None
        self._registered_block_sources = None
        super()._release_packed_weights()


class NativeHotHostStaging(NativeBlock9HostStaging):
    """Keep byte-identical native copies for the recurrent H2D outliers."""

    _hot_indices = {2: (1, 3, 15, 19), 3: (2, 30, 32, 37)}
    _hot_native = None

    def _plan_hot_nodes(self):
        required = {rank: sum(self.blocks[index]["bytes"] for index in indexes)
                    for rank, indexes in self._hot_indices.items()}
        memory = Path("/proc/meminfo").read_text().splitlines()
        available = next(int(line.split()[1]) * 1024 for line in memory if line.startswith("MemAvailable:"))
        contracted = sum(required.values())
        if available < 128 * 1024**3 + contracted:
            return {}, f"Insufficient host headroom for native hot holds: {available=}, {contracted=}"
        root = Path("/sys/devices/system/node")
        preferred = self._block9_node
        distances = list(map(int, (root / f"node{preferred}" / "distance").read_text().split()))
        allowed = os.sched_getaffinity(0)
        capacities = {}
        for path in sorted(root.glob("node[0-9]*")):
            if not any(
                allowed.intersection(range(int(lo), int(hi or lo) + 1))
                for lo, _, hi in (spec.partition("-") for spec in (path / "cpulist").read_text().strip().split(",") if spec)
            ):
                continue
            free = next(int(line.split()[-2]) * 1024 for line in (path / "meminfo").read_text().splitlines()
                        if " MemFree:" in line)
            capacities[int(path.name[4:])] = free - 256 * 1024**2
        plan = {}
        for rank, size in sorted(required.items(), key=lambda item: (-item[1], item[0])):
            choices = [node for node, cap in capacities.items() if cap >= size]
            if not choices:
                return {}, f"No permitted NUMA node for {size} native hot bytes on rank {rank}: {capacities}"
            node = min(choices, key=lambda n: (distances[n], n != preferred, -capacities[n], n))
            capacities[node] -= size
            plan[rank] = node
        return plan, None

    def prepare_pinned_sources(self, offload_order):
        super().prepare_pinned_sources(offload_order)
        if self._hot_native is None:
            rank = dist.get_rank()
            indexes = self._hot_indices.get(rank, ())
            self._hot_native = {}
            placement = [None]
            if rank == 0:
                placement[0] = self._plan_hot_nodes()
            dist.broadcast_object_list(placement, src=0)
            nodes, error = placement[0]
            if error is not None:
                raise RuntimeError(error)
            if indexes:
                node = nodes[rank]
                native, _, digest = self._pack_native(indexes, node, 0, from_packed=True)
                expected = hashlib.sha256()
                for index in indexes:
                    with memoryview(self._registered_block_sources[index].view(torch.uint8).numpy()) as packed:
                        expected.update(packed)
                if expected.hexdigest() != digest:
                    raise RuntimeError(f"Hot native source payload differs on rank {rank}")
                self._hot_native = native
                blocks = ",".join(str(index + 1) for index in indexes)
                print(f"K5_NATIVE_HOT rank={rank} blocks={blocks} node={node} "
                      f"bytes={sum(self.blocks[index]['bytes'] for index in indexes)} sha256={digest}", flush=True)
            dist.barrier()

        if self._hot_native and os.environ.get("K5_NATIVE_HOT_ACTIVE") == "1":
            self.pinned_sources = {**self.pinned_sources, **self._hot_native}

    def _release_packed_weights(self):
        self._hot_native = None
        super()._release_packed_weights()
