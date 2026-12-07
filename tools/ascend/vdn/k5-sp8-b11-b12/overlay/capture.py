import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.request import urlopen

from validate_media import validate

root = Path("/run-h3/vdn-dit-rsi-20261205")
tools = Path(__file__).resolve().parent
attempt = os.environ["K5_CAPTURE_ATTEMPT"]
assert re.fullmatch(r"K5-formal-api-step4-[0-9]+", attempt)
out = root / "results" / attempt
assert out.is_dir() and not (out / "status.json").exists()
control = out / "request-control.json"
owner = ("K5_CAPTURE_OWNER=" + attempt).encode()
address = "http://127.0.0.1:19085"

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2))

def terminate(sig, frame):
    raise InterruptedError("Controller stopped")

def own_pids(group):
    result = []
    for p in Path("/proc").iterdir():
        if p.name.isdecimal():
            try:
                pid = int(p.name)
                mine = os.getpgid(pid) == group or owner in (p / "environ").read_bytes().split(b"\0")
                if mine and (p / "stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X"):
                    result.append(pid)
            except (ProcessLookupError, PermissionError, FileNotFoundError):
                pass
    return result

def wait_health(server):
    deadline = time.monotonic() + 660
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"API service exited during boot: {server.returncode}")
        try:
            with urlopen(address + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(3)
    raise TimeoutError("660 s API startup budget reached")

def request(data, label, capture_attempt, mode, *, profile=True, verify_joint=False):
    temporary = control.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "attempt": capture_attempt, "label": label, "profile": profile, "laser_variant": "FULL",
        "verify_joint": verify_joint, "midblock_native_prefetch": mode,
    }))
    temporary.replace(control)
    output = out / (label + ".mp4")
    args = ["curl", "-sS", "--max-time", "420", "-D", str(out / (label + ".headers.txt")),
            "-X", "POST", address + "/v1/videos/sync", "-F", "prompt=<" + str(root / "prompt.txt")]
    for key in ("width", "height", "fps", "num_inference_steps", "seed", "flow_shift"):
        args += ["-F", f"{key}={data[key]}"]
    args += ["-F", "aspect_ratio=16:9", "-F", "extra_params=" + json.dumps(data["extra_params"], separators=(",", ":"))]
    for name in ("astronaut.png", "coffee.png", "rocket.jpg", "camera.png"):
        mime = "image/jpeg" if name.endswith(".jpg") else "image/png"
        args += ["-F", "input_references=@" + str(root / "refs" / name) + ";type=" + mime]
    args += ["-o", str(output), "-w", "%{http_code} %{size_download} %{time_total}"]
    started = stamp()
    print("REQUEST_START", label, started, flush=True)
    result = subprocess.run(args, capture_output=True, text=True, timeout=430)
    receipt = {"label": label, "endpoint": "/v1/videos/sync", "started": started,
               "finished": stamp(), "curl_exit": result.returncode, "curl": result.stdout, "stderr": result.stderr}
    save(label + ".request.json", receipt)
    if result.returncode or not result.stdout.startswith("200 "):
        raise RuntimeError(f"{label} failed via curl: {result.returncode} {result.stdout} {result.stderr}")
    save(label + ".validation.json", validate(output))
    ranks = {}
    for rank in range(8):
        proof = out / f"{label}-full-vdn-rank{rank}.json"
        ranks[rank] = json.loads(proof.read_text())["calls"]
    expected_calls = 50 * (int(data["num_inference_steps"]) + (7 if verify_joint else 0))
    if set(ranks.values()) != {expected_calls}:
        raise ValueError(f"Expected {expected_calls} full frontend calls on each rank: {ranks}")
    print("REQUEST_VALID", label, result.stdout, flush=True)
    return receipt

def stop(group):
    for sig, seconds in ((signal.SIGTERM, 18), (signal.SIGKILL, 5)):
        for pid in own_pids(group):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + seconds
        while own_pids(group) and time.monotonic() < deadline:
            time.sleep(0.5)
        if not own_pids(group):
            break
    return own_pids(group)

signal.signal(signal.SIGTERM, terminate)
server = None
result = {"started": stamp(), "status": "running", "topology": "SP8/TP1", "w8a8": True, "lo": True, "resident_gib_budget": 0, "offloaded_blocks": 50, "placement": os.environ["K5_CACHE_PLACEMENT"],
          "linear_prep_while_guard": os.environ.get("K5_LINEAR_PREP_WHILE_GUARD") == "1",
          "static_vdn_bounds": os.environ.get("K5_STATIC_VDN_BOUNDS") == "1",
          "hot_native_active": os.environ.get("K5_NATIVE_HOT_ACTIVE") == "1",
          "coalesced_laser_guards": os.environ.get("K5_COALESCE_LASER_GUARDS") == "1",
          "cross_step_prefetch": os.environ.get("K5_CROSS_STEP_PREFETCH") == "1",
          "cross_step_trigger_block": int(os.environ.get("K5_CROSS_STEP_TRIGGER_BLOCK", "49")),
          "native_block9_active_at_start": os.environ.get("K5_NATIVE_BLOCK9_ACTIVE") == "1"}
save("status.json", result)
try:
    contract = json.loads((root / "contract.json").read_text())
    with (out / "server.log").open("w") as server_log:
        env = {**os.environ, "K5_CAPTURE_CONTROL": str(control), "K5_CAPTURE_OWNER": attempt}
        server = subprocess.Popen(["bash", str(tools / "serve.sh")], env=env,
                                  stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
    save("server-process.json", {"pid": server.pid, "port": 19085, "started": stamp()})
    wait_health(server)
    print("SERVER_READY", stamp(), flush=True)
    startup = (out / "server.log").read_text(errors="replace")
    ready = set(re.findall(r"K5_PROFILE_READY rank=(\d+) sp=8 tp=1 w8a8=1 adaln=1 blocks=50", startup))
    if ready != {str(rank) for rank in range(8)}:
        raise ValueError(f"K5 readiness proofs missing: {sorted(ready)}")
    layouts = re.findall(
        r"K5_RESIDENT rank=(\d+) placement=all n=0 bytes=0 lo=(\[[^\n]+\])", startup,
    )
    if {int(rank) for rank, _ in layouts} != set(range(8)) or any(
        json.loads(blocks) != list(range(50)) for _, blocks in layouts
    ):
        raise ValueError("Expected all 50 DiT blocks offloaded on all eight ranks")
    result["verified_placement_ranks"] = sorted({int(rank) for rank, _ in layouts})
    pinned_ready = re.findall(
        r"K5_SHARED_PINNED_READY rank=(\d+) bytes=(\d+) payload_bytes=(\d+) blocks=50 seconds=([\d.]+)",
        startup,
    )
    ranks = sorted(int(rank) for rank, _, _, _ in pinned_ready)
    sizes = {int(size) for _, size, _, _ in pinned_ready}
    if ranks != list(range(8)) or len(sizes) != 1:
        raise ValueError("All 50 layers must be ready in shared pinned memory on all eight ranks before the request")
    size = sizes.pop()
    read_bytes = sum(int(payload) for _, _, payload, _ in pinned_ready)
    replica_bytes = {int(rank): int(payload) for rank, _, payload, _ in pinned_ready if int(payload)}
    if set(replica_bytes) != {0, 1, 4} or len(set(replica_bytes.values())) != 1 or not 0 < read_bytes <= 3 * size:
        raise ValueError(f"Unexpected weight prepack byte count: {read_bytes} / {size}")
    save("pinned-setup.json", [{"rank": int(rank), "shared_pinned_bytes": int(total),
         "payload_bytes_packed_by_rank": int(payload), "seconds": float(seconds)}
         for rank, total, payload, seconds in pinned_ready])
    result["verified_cpu_prepack_ranks"] = ranks
    result["shared_pinned_bytes"] = 3 * size
    receipts = re.findall(r"K5_NUMA_PINNED_REPLICA group=(\d+) nodes=(\([^\n]*?\)) pages=(\{[^\n]*?\}) sha256=([0-9a-f]{64})", startup)
    native_receipts = re.findall(r"K5_NATIVE_PINNED_REPLICA group=(\d+) rank=(\d+) allocations=(\d+) sha256=([0-9a-f]{64})", startup)
    if {(int(group), int(rank), int(count)) for group, rank, count, _ in native_receipts} != {(0, 0, 50)}:
        raise ValueError(f"Missing native host allocation receipts: {native_receipts}")
    all_digests = {d for *_, d in receipts} | {d for *_, d in native_receipts}
    if {int(group) for group, _, _, _ in receipts} != {1, 2} or len(all_digests) != 1:
        raise ValueError(f"Missing or inconsistent NUMA replica receipts: {receipts}")
    save("numa-pinned-placement.json", [
        {"group": int(group), "requested_nodes": nodes, "pages_by_node": json.loads(pages), "sha256": digest}
        for group, nodes, pages, digest in receipts
    ])
    block9 = re.findall(r"K5_NATIVE_BLOCK9 rank=(\d+) block=(\d+) node=(\d+) bytes=(\d+) sha256=([0-9a-f]{64})", startup)
    if {(int(rank), int(block), int(node)) for rank, block, node, _, _ in block9} != {(2,9,4),(3,9,4)} or (
            len({(size_bytes, digest) for _, _, _, size_bytes, digest in block9}) != 1):
        raise ValueError(f"Missing or inconsistent native Block 9 backing: {block9}")
    save("block9-native-placement.json", [
        {"rank": int(rank), "block": int(block), "allocation_affinity_numa_node": int(node),
         "bytes": int(size_bytes), "sha256": digest}
        for rank, block, node, size_bytes, digest in block9
    ])
    result["native_block9_extra_bytes"] = sum(int(size_bytes) for _, _, _, size_bytes, _ in block9)
    save("native-host-allocation.json", [
        {"group": int(group), "rank": int(rank), "allocations": int(count), "sha256": digest}
        for group, rank, count, digest in native_receipts
    ])
    hot = re.findall(
        r"K5_NATIVE_HOT rank=(\d+) blocks=([\d,]+) node=(\d+) bytes=(\d+) sha256=([0-9a-f]{64})",
        startup,
    )
    expected_hot = {2: (2, 4, 16, 20), 3: (3, 31, 33, 38)}
    actual_hot = {int(rank): tuple(map(int, blocks.split(","))) for rank, blocks, _, _, _ in hot}
    valid_nodes = {int(path.name[4:]) for path in Path("/sys/devices/system/node").glob("node[0-9]*")
                   if (path / "meminfo").is_file()}
    if len(hot) != len(expected_hot) or actual_hot != expected_hot or any(
            int(node) not in valid_nodes or int(size) != 1884821504 for _, _, node, size, _ in hot):
        raise ValueError(f"Missing native hot-region receipts: {hot}")
    save("native-hot-placement.json", [
        {"rank": int(rank), "blocks": list(map(int, blocks.split(","))), "numa_node": int(node),
         "bytes": int(size), "sha256": digest}
        for rank, blocks, node, size, digest in hot
    ])
    result["native_hot_extra_bytes"] = sum(int(size) for _, _, _, size, _ in hot)
    FIXED_PLACEMENTS = [(2, 3), (2, 5), (2, 6), (2, 26), (4, 3), (4, 6), (4, 26), (5, 3), (5, 6), (5, 26), (6, 3), (7, 3), (7, 6), (7, 26)]
    TRIAL_PLACEMENTS = []

    placements = [json.loads(value) for value in re.findall(r"K5_TAIL_NATIVE (\{[^\n]*\})", startup)]
    expected = {(rank, block, "fixed") for rank, block in FIXED_PLACEMENTS}
    expected |= {(rank, block, "trial") for rank, block in TRIAL_PLACEMENTS}
    if len(placements) != len(expected) or {(p["rank"], p["block"], p["scope"]) for p in placements} != expected:
        raise ValueError(f"Invalid native tail placements: {placements}")
    for block in {p["block"] for p in placements}:
        if len({(p["bytes"], p["sha256"]) for p in placements if p["block"] == block}) != 1:
            raise ValueError(f"Inconsistent SP8 host backing for block {block}")
    save("native-tail-placement.json", placements)
    result.update(step=4, native_tail_extra_bytes=sum(p["bytes"] for p in placements))
    def verify_prefetch_routes(directory, enabled):
        observed = {}
        for rank in range(8):
            events = json.loads((directory / f"block9-timeline-rank{rank}.json").read_text())["events"]
            targets = sorted(event["block"] for event in events if event["name"] == "lo_queue_submit")
            expected = [11, 12] + ([26] if rank in (6, 7) else [])
            if targets != expected:
                raise ValueError(f"Unexpected prefetch routes in {directory.name} rank {rank}: {targets} != {expected}")
            lane = sorted(event["block"] for event in events if event["name"] == "lo_b11_b12_dedicated_lane")
            if lane != ([11, 12] if enabled else []):
                raise ValueError(f"Unexpected dedicated lane use in {directory.name} rank {rank}: {lane}")
            observed[str(rank)] = {"native": targets, "dedicated": lane}
        (directory / "prefetch-route-check.json").write_text(json.dumps(observed, indent=2) + "\n")

    series_parent = out
    warmup_attempt = f"{attempt}0"
    out = series_parent.parent / warmup_attempt
    out.mkdir()
    try:
        result["warmup"] = request(contract["request"], "profile-FULL-01", warmup_attempt, 0, profile=False, verify_joint=True)
        replay = series_parent / "frozen-step4"
        exact = {"off": 0, "on": 0}
        for rank in range(8):
            rows = json.loads((replay / f"rank{rank}.json").read_text())
            assert len(rows) == 8
            for row in rows:
                assert len(row["output"]) == 2
                exact[row["arm"]] += sum(output["exact"] for output in row["output"])
        if exact != {"off": 64, "on": 64}:
            raise ValueError(f"B11 and B12 queue changed identical-input predictions: {exact}")
        for sample, arm in enumerate(("off", "on", "on", "off", "on", "off", "off", "on")):
            verify_prefetch_routes(replay / f"{sample:02d}-{arm}", arm == "on")
        result["joint_exact_outputs"] = exact
        result["joint_status"] = "paired_replay"
        if (out / "step4-traces").exists():
            raise RuntimeError("Unexpected profiler directory for service warmup")
        for prefix in ("frame-arrivals", "block9-timeline"):
            markers = sorted(series_parent.glob(f"{prefix}-rank*.json"))
            if markers and len(markers) != 8:
                raise RuntimeError(f"Incomplete warmup markers for {prefix}")
            for path in markers:
                path.replace(out / path.name)
    finally:
        out = series_parent
    results = []
    result["samples"] = results
    result["persistent_h2d"] = int(os.environ.get("K5_QUEUE_PERSISTENT_H2D_ACTIVE", "0"))
    result["physical_slots"] = 3
    for sample, mode in enumerate((0, 1, 1, 0), 1):
        child = f"{attempt}{sample}"
        out = series_parent.parent / child
        out.mkdir()
        try:
            if any(series_parent.glob("frame-arrivals-rank*.json")):
                raise RuntimeError("A prior request left frame arrival markers")
            record = request(contract["request"], "profile-FULL-01", child, mode)
            traces = out / "step4-traces"
            trace, = traces.glob("rank0/*_ascend_pt")
            if set(traces.iterdir()) != {traces / "rank0"}:
                raise ValueError("Expected only rank0 profiling")
            for prefix in ("frame-arrivals", "block9-timeline"):
                paths = [series_parent / f"{prefix}-rank{rank}.json" for rank in range(8)]
                for path in paths:
                    path.replace(out / path.name)
            verify_prefetch_routes(out, bool(mode))
            results.append({"attempt": child, "sample": sample, "midblock_native_prefetch": mode,
                            "trace": trace.name, "request": record})
            save("series-receipt.json", {"parent_attempt": attempt, **results[-1]})
        finally:
            out = series_parent
    result["status"] = "series_captured"

except BaseException as error:
    result.update(status="failed", error_type=type(error).__name__, error=str(error))
    raise
finally:
    if server is not None:
        result["survivors"] = stop(server.pid)
        server.poll()
        if result["survivors"]:
            result["status"] = "cleanup_incomplete"
        else:
            (Path("/dev/shm") / f"codex-{attempt}-packed-dit").unlink(missing_ok=True)
    result["finished"] = stamp()
    save("status.json", result)
