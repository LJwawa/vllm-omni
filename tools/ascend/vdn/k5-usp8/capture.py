import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.request import urlopen

import av,hashlib,json
from pathlib import Path
def digest_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def validate(path, *, width, height, fps, expected_frames):
 path=Path(path)
 with av.open(str(path)) as c:
  v=c.streams.video[0]; a=c.streams.audio[0]
  info={'video_codec':v.codec_context.name,'width':v.width,'height':v.height,'fps':float(v.average_rate),'audio_codec':a.codec_context.name,'audio_channels':len(a.codec_context.layout.channels),'audio_sample_rate':a.codec_context.sample_rate,'duration_s':c.duration/av.time_base if c.duration else None}
  assert (info['width'],info['height'],info['video_codec'])==(width,height,'h264'),info
  assert abs(info['fps']-fps)<0.01,info
  assert info['audio_codec']=='aac' and info['audio_channels']==2,info
  count=0;h=hashlib.sha256()
  for frame in c.decode(video=0):
   count+=1
   for plane in frame.planes:h.update(bytes(plane))
  assert count==expected_frames,(count,info)
  vhash=h.hexdigest()
 with av.open(str(path)) as c:
  samples=0;frames=0;h=hashlib.sha256()
  for frame in c.decode(audio=0):
   samples+=frame.samples;frames+=1
   for plane in frame.planes:h.update(bytes(plane))
  assert samples>0 and frames>0
  ahash=h.hexdigest()
 result={'validation_tool':'PyAV '+av.__version__,'metadata':info,'decoded_video_frames':count,'decoded_audio_samples_per_channel':samples,'decoded_audio_frames':frames,'video_decoded_planes_sha256':vhash,'audio_decoded_planes_sha256':ahash,'mp4_sha256':digest_file(path),'bytes':path.stat().st_size}
 path.with_suffix('.validation.json').write_text(json.dumps(result,indent=2))
 return result

from uniform_capture import verify_routes, verify_startup

root = Path("/run-h3/vdn-usp8.TQChra/lab")
tools = Path(__file__).resolve().parent
case_dir = root / 'results/K5-smallops-bubbles-20261208/cases/window-scene-ref2va-10s-1344x768'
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

def request(data, label, capture_attempt, mode, *, bundle=0, extra=0, late_shared=0, profile=True, verify_joint=False, options=None):
    temporary = control.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "attempt": capture_attempt, "label": label, "profile": profile, "laser_variant": "FULL",
        "framework_options": options, "verify_joint": verify_joint, "midblock_native_prefetch": mode, "mid_tail_copy_lane": bundle, "head_native_h2d": bundle, "carry_first_weight": bundle, "residual_copy": extra, "late_shared_lane": late_shared,
    }))
    temporary.replace(control)
    output = out / (label + ".mp4")
    args = ["curl", "-sS", "--max-time", "420", "-D", str(out / (label + ".headers.txt")),
            "-X", "POST", address + "/v1/videos/sync", "-F", "prompt=<" + str(case_dir / 'prompt.original.txt')]
    for key in ("width", "height", "fps", "num_inference_steps", "seed", "flow_shift"):
        args += ["-F", f"{key}={data[key]}"]
    args += ["-F", "extra_params=" + json.dumps(data["extra_params"], separators=(",", ":"))]
    for name, mime in [('references/image1.runtime-998x2160.jpg', 'image/jpeg'), ('references/video1.runtime-720x1280-30fps-2p2s.mp4', 'video/mp4')]:
        args += ["-F", "input_references=@" + str(case_dir / name) + ";type=" + mime]
    args += ["-o", str(output), "-w", "%{http_code} %{size_download} %{time_total}"]
    started = stamp()
    print("REQUEST_START", label, started, flush=True)
    result = subprocess.run(args, capture_output=True, text=True, timeout=430)
    receipt = {"label": label, "endpoint": "/v1/videos/sync", "started": started,
               "finished": stamp(), "curl_exit": result.returncode, "curl": result.stdout, "stderr": result.stderr}
    save(label + ".request.json", receipt)
    if result.returncode or not result.stdout.startswith("200 "):
        raise RuntimeError(f"{label} failed via curl: {result.returncode} {result.stdout} {result.stderr}")
    save(label + ".validation.json", validate(
        output, width=data["width"], height=data["height"], fps=data["fps"],
        expected_frames=data["expected_frames"],
    ))
    save(label + ".request-layout.json", {
        "case": 'window-scene-ref2va-10s-1344x768', "case_bundle_sha256": 'cf545a54e81e890c89c68994029ebf4a8c2b686ad229ef5c4aa719398f01adc0',
        "num_inference_steps": data["num_inference_steps"], "seed": data["seed"],
        "flow_shift": data["flow_shift"], "extra_params": data["extra_params"],
        "width": data["width"], "height": data["height"], "fps": data["fps"],
        "duration": data["extra_params"]["duration"], "frames": data["expected_frames"],
        "allow_frontend_fallback": True,
    })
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
series_result = []
policy = os.environ["K5_LO_POLICY"]
result = {"started": stamp(), "status": "running", "lo_policy": policy, "topology": "SP8/TP1", "w8a8": True}
save("status.json", result)
try:
    contract = json.loads((root / "contract.json").read_text())
    contract["request"]["extra_params"]["duration"] = 10
    contract["request"]["expected_frames"] = 243
    bundle_request = json.loads((case_dir / 'request.json').read_text())
    deployed = contract["request"]
    contract["request"] = {
        **deployed, **bundle_request,
        "extra_params": {**deployed["extra_params"], **bundle_request["extra_params"]},
    }
    with (out / "server.log").open("w") as server_log:
        env = {**os.environ, "K5_CAPTURE_CONTROL": str(control), "K5_CAPTURE_OWNER": attempt}
        server = subprocess.Popen(["bash", str(tools / "serve.sh")], env=env,
                                  stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
    save("server-process.json", {"pid": server.pid, "port": 19085, "started": stamp()})
    wait_health(server)
    print("SERVER_READY", stamp(), flush=True)
    startup = (out / "server.log").read_text(errors="replace")
    implementation = tools if policy == "uniform" else tools.parent / "K5-framework-final-tail-13011"
    entries = [line.split()[-1] for line in startup.splitlines() if line.startswith("K5_PINNED_SOURCE ")]
    if entries != [str(implementation / "k5_formal_install.py")]:
        raise RuntimeError(f"Unexpected K5 LO implementation: {entries}")
    ready = set(re.findall(r"K5_PROFILE_READY rank=(\d+) sp=8 tp=1 w8a8=1 adaln=runtime blocks=50", startup))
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
    if policy == "uniform":
        allocation = verify_startup(startup, int(os.environ["K5_LO_SLOTS"]))
        allocation["mode"] = os.environ["K5_NUMA_CACHE_POLICY"]
        allocation["host_packed_projections"] = os.environ["K5_HOST_PACKED_PROJECTIONS"]
        allocation["joint_framework_options"] = {name: os.environ[name] for name in ('K5_REUSE_SPLIT_QKV',)}
        allocation["cached_lo_views"] = os.environ["K5_CACHE_LO_VIEWS"] == "1"
        save("uniform-lo-setup.json", allocation)
    series_parent = out
    result["warmups"] = []
    for index in (0, 1):
        warmup_attempt = attempt + str(index)
        out = series_parent.parent / warmup_attempt
        out.mkdir()
        try:
            result["warmups"].append(request(
                contract["request"], "profile-FULL-01", warmup_attempt, 1,
                bundle=1, extra=1, late_shared=1, profile=False,
            ))
            if (out / "step4-traces").exists():
                raise RuntimeError("Unexpected profiler directory for warmup")
        finally:
            out = series_parent
    planned = [{"number": attempt.rsplit("-", 1)[1] + "2", "enabled": None}]
    for sample in planned:
        label = "profile-FULL-01"
        capture_attempt = f"K5-formal-api-step4-{sample['number']}"
        out = series_parent.parent / capture_attempt
        out.mkdir()
        outcome = {"lo_policy": policy, "started": stamp(), "enabled": sample["enabled"]}
        series_result.append((out, outcome))
        try:
            receipt = request(
                contract["request"], label, capture_attempt, 1, bundle=1, extra=1,
                late_shared=1, options=sample["enabled"],
            )
            trace_root = out / "step4-traces"
            trace, = (trace_root / "rank0").glob("*_ascend_pt")
            if set(trace_root.iterdir()) != {trace.parent}:
                raise ValueError("Expected only rank0 profiling")
            save("uniform-lo-setup.json", {**allocation, "framework_flags": sample["enabled"]})
            save("prefetch-route-check.json", verify_routes(out))
            outcome.update(status="captured", request=receipt, step=4, rank=0, trace=trace.name)
        except BaseException as error:
            outcome.update(status="failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            outcome["finished"] = stamp()
            save("request-control.json", json.loads(control.read_text()))
            save("status.json", outcome)
            out = series_parent
    result.update(status="series_captured", samples=[path.name for path, _ in series_result])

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
    for directory, outcome in series_result:
        outcome["survivors"] = result.get("survivors", [])
        (directory / "status.json").write_text(json.dumps(outcome, indent=2))
    result["finished"] = stamp()
    save("status.json", result)
