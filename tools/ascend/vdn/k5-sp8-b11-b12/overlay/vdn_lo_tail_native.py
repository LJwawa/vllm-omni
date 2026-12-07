"""Opt-in original-size native host buffers for selected rank and layer pairs."""

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from vdn_lo_numa_pinned import NativeHotHostStaging


FIXED_PLACEMENTS = [(2, 3), (2, 5), (2, 6), (2, 26), (4, 3), (4, 6), (4, 26), (5, 3), (5, 6), (5, 26), (6, 3), (7, 3), (7, 6), (7, 26)]
TRIAL_PLACEMENTS = []
PREFERRED_NUMA = {(4, 26): 0, (5, 26): 0, (7, 26): 3}
BUSES = ("c1", "c2", "81", "82", "01", "02", "41", "42")
MIN_NODE_SPARE = 128 * 1024**2


def available_bytes(path, key):
    return next(int(line.split()[-2]) * 1024 for line in path.read_text().splitlines() if key in line)


def choose_nodes(requirements):
    root = Path("/sys/devices/system/node")
    free = {int(node.name[4:]): available_bytes(node / "meminfo", " MemFree:")
            for node in root.glob("node[0-9]*")}
    total = available_bytes(Path("/proc/meminfo"), "MemAvailable:")
    if total < 128 * 1024**3 + sum(requirements.values()):
        return None, f"insufficient host memory after base packing: {total}"
    plan = {}
    pairs = sorted(requirements, key=lambda pair: (pair not in PREFERRED_NUMA, -requirements[pair], pair))
    for pair in pairs:
        rank, block = pair
        size = requirements[pair]
        device = Path("/sys/bus/pci/devices") / f"0000:{BUSES[rank]}:00.0"
        local = int((device / "numa_node").read_text())
        distances = list(map(int, (root / f"node{local}" / "distance").read_text().split()))
        preferred = PREFERRED_NUMA.get(pair)
        choices = sorted(free, key=lambda node: (node != preferred, distances[node], -free[node], node))
        node = next((node for node in choices if free[node] >= size + MIN_NODE_SPARE), None)
        if node is None:
            return None, f"no NUMA node can back {size} bytes for rank {rank}, block {block}"
        free[node] -= size
        plan[pair] = (local, node)
    return plan, None


def backing_pages(tensor, size):
    # Report only mappings wholly contained in this pinned allocation.
    first = tensor.data_ptr()
    last = first + size
    mappings = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        begin, end = (int(x, 16) for x in line.split()[0].split("-"))
        if first <= begin and end <= last:
            mappings.append((begin, end))
    if not mappings or mappings[0][0] != first or mappings[-1][1] != last:
        return {}
    if any(left[1] != right[0] for left, right in zip(mappings, mappings[1:])):
        return {}
    starts = {begin for begin, _ in mappings}
    pages = {}
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        addr, *fields = line.split()
        if int(addr, 16) not in starts:
            continue
        for field in fields:
            key, _, value = field.partition("=")
            if key.startswith("N") and key[1:].isdecimal():
                pages[key] = pages.get(key, 0) + int(value)
    return pages


class NativeTailHostStaging(NativeHotHostStaging):
    _tail_native = None

    def prepare_pinned_sources(self, offload_order):
        super().prepare_pinned_sources(offload_order)
        if self._tail_native is None:
            pairs = FIXED_PLACEMENTS + TRIAL_PLACEMENTS
            requirements = {pair: self.blocks[pair[1] - 1]["bytes"] for pair in pairs}
            plan = [choose_nodes(requirements) if dist.get_rank() == 0 else None]
            dist.broadcast_object_list(plan, src=0)
            nodes, error = plan[0]
            if error:
                raise RuntimeError(error)
            rank = dist.get_rank()
            self._tail_native = {}
            for owner, block in pairs:
                if owner != rank:
                    continue
                pair = (rank, block)
                index = block - 1
                local, node = nodes[pair]
                native, _, digest = self._pack_native((index,), node, 0, from_packed=True)
                with memoryview(self._registered_block_sources[index].view(torch.uint8).numpy()) as packed:
                    expected = hashlib.sha256(packed).hexdigest()
                if expected != digest:
                    raise RuntimeError(f"Native tail backing differs on rank {rank}, block {block}")
                self._tail_native[index] = native[index]
                print("K5_TAIL_NATIVE " + json.dumps({
                    "rank": rank, "block": block, "scope": "fixed" if pair in FIXED_PLACEMENTS else "trial",
                    "pcie_node": local, "allocation_node": node, "bytes": requirements[pair], "sha256": digest,
                    "pages_by_node": backing_pages(native[index], requirements[pair]),
                }), flush=True)
            dist.barrier()

        if not self._tail_native:
            return
        trial_enabled = os.environ.get("K5_NATIVE_TAIL_ACTIVE") == "1"
        rank = dist.get_rank()
        fixed_enabled = os.environ.get("K5_NATIVE_FIXED_TAIL_ACTIVE", "1") == "1"
        active = {index: source for index, source in self._tail_native.items()
                  if trial_enabled or (fixed_enabled and (rank, index + 1) in FIXED_PLACEMENTS)}
        if active:
            self.pinned_sources = {**self.pinned_sources, **active}

    def _release_packed_weights(self):
        self._tail_native = None
        super()._release_packed_weights()
