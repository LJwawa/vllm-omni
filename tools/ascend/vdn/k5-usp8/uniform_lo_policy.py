"""Topology and slot rules for the uniform K5 weight-prefetch policy."""

from collections import Counter
import re


STRIPE_BYTES = 256 * 1024**2
NODE_HEADROOM_BYTES = 2 * 1024**3


def cpu_list(text):
    cpus = set()
    for item in filter(None, text.split(",")):
        start, _, end = item.partition("-")
        cpus.update(range(int(start), int(end or start) + 1))
    return cpus


def device_numa_nodes(mapping, topology, node_cpus):
    board_to_node = {}
    for row in topology.splitlines():
        match = re.fullmatch(r"\s*NPU(\d+)\s+.*?\s+([\d,-]+)\s*", row)
        if match is None:
            continue
        board, affinity = match.groups()
        cpus = cpu_list(affinity)
        nodes = [node for node, members in node_cpus.items() if cpus <= members]
        if len(nodes) != 1:
            raise ValueError(f"NPU board {board} affinity {affinity} has no unique NUMA node")
        board_to_node[int(board)] = nodes[0]

    logic_to_node = {}
    for row in mapping.splitlines():
        match = re.match(r"\s*(\d+)\s+\d+\s+(\d+)\s+", row)
        if match is not None:
            board, logic = map(int, match.groups())
            if board not in board_to_node or logic in logic_to_node:
                raise ValueError(f"Ambiguous or missing NUMA topology for NPU logic device {logic}")
            logic_to_node[logic] = board_to_node[board]
    if not logic_to_node:
        raise ValueError("No NPU logic devices could be matched to the NUMA topology")
    return logic_to_node


def cache_plan(node_by_rank, stripe_capacity, distance, stripes):
    """Reserve local pages first, then assign overflow by NUMA distance."""
    home_nodes = sorted(set(node_by_rank))
    groups = tuple(tuple(rank for rank, node in enumerate(node_by_rank) if node == home) for home in home_nodes)
    capacity = stripe_capacity.copy()
    placement = {}
    for home in home_nodes:
        count = min(stripes, capacity.get(home, 0))
        placement[home] = [home] * count
        if count:
            capacity[home] -= count

    for home in home_nodes:
        nodes = sorted(capacity, key=lambda node: (distance[home][node], node))
        for node in nodes:
            count = min(stripes - len(placement[home]), capacity[node])
            placement[home].extend([node] * count)
            capacity[node] -= count
        if len(placement[home]) != stripes:
            raise RuntimeError(f"Insufficient NUMA capacity for a full weight cache near node {home}")
    return groups, tuple(tuple(placement[home]) for home in home_nodes)


def native_cache_plan(node_by_rank, stripe_capacity, distance, stripes):
    """Use native per-rank buffers where the complete cache fits in local memory."""
    groups, placement = cache_plan(node_by_rank, stripe_capacity, distance, stripes)
    reserved = Counter(node for replica in placement for node in replica)
    planned_groups, planned_placement, native = [], [], []
    for ranks, replica in zip(groups, placement, strict=True):
        home = node_by_rank[ranks[0]]
        additional = (len(ranks) - 1) * stripes
        free = stripe_capacity.get(home, 0) - reserved[home]
        if set(replica) == {home} and free >= additional:
            native.extend(range(len(planned_groups), len(planned_groups) + len(ranks)))
            planned_groups.extend((rank,) for rank in ranks)
            planned_placement.extend(replica for _ in ranks)
            reserved[home] += additional
        else:
            planned_groups.append(ranks)
            planned_placement.append(replica)
    return tuple(planned_groups), tuple(planned_placement), tuple(native)


def carry_after(block_count, slots):
    """Return the last block that uses the first GPU slot in this step."""
    return ((block_count - 1) // slots) * slots
