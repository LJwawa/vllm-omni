"""Verify the common K5 LO policy from the formal step-4 capture."""

import json
import re


def verify_startup(startup, slots):
    receipts = [json.loads(value) for value in re.findall(r"K5_UNIFORM_LO_READY (\{[^\n]*\})", startup)]
    if sorted(r["rank"] for r in receipts) != list(range(8)) or len({r["logic_device"] for r in receipts}) != 8:
        raise ValueError(f"Missing uniform prefetch setup on some workers: {receipts}")
    for r in receipts:
        if (r["blocks"], r["slots"], r["workers"], r["copy_streams"], r["h2d"]) != (50, slots, 1, 1, "acl_queued"):
            raise ValueError(f"Unexpected uniform prefetch setup: {r}")
    replica_rows = re.findall(
        r"K5_NUMA_PINNED_REPLICA group=(\d+) nodes=(\([^\n]*?\)) pages=(\{[^\n]*?\}) sha256=([0-9a-f]{64})",
        startup,
    )
    native_rows = re.findall(
        r"K5_NATIVE_PINNED_REPLICA group=(\d+) rank=(\d+) allocations=50 sha256=([0-9a-f]{64})", startup,
    )
    replicas = [
        {"group": int(group), "requested_nodes": nodes, "pages_by_node": json.loads(pages), "sha256": digest}
        for group, nodes, pages, digest in replica_rows
    ]
    replicas.extend({"group": int(group), "rank": int(rank), "sha256": digest} for group, rank, digest in native_rows)
    if sorted(row["group"] for row in replicas) != sorted({r["group"] for r in receipts}):
        raise ValueError(f"Missing replica receipt: {replicas}")
    if len({row["sha256"] for row in replicas}) != 1:
        raise ValueError(f"The probed replicas have different weights: {replicas}")
    native_ranks = {int(row[1]) for row in native_rows}
    if native_ranks != {r["rank"] for r in receipts if r["source"] == "native"}:
        raise ValueError(f"Native receipt differs from LO routing: {receipts}")
    return {"workers": receipts, "replicas": replicas}


def verify_routes(directory):
    result = {}
    for rank in range(8):
        events = json.loads((directory / f"block9-timeline-rank{rank}.json").read_text())["events"]
        observed = {}
        for name, expected in (
            ("lo_submit_enter", list(range(1, 51))),
            ("lo_queue_submit", list(range(2, 51))),
            ("lo_first_prefetch_carried", [1]),
            ("lo_future_done", list(range(1, 51))),
        ):
            blocks = sorted(event["block"] for event in events if event["name"] == name)
            if blocks != expected:
                raise ValueError(f"Unexpected {name} on rank {rank}: {blocks}")
            observed[name] = blocks
        result[str(rank)] = observed
    return result
