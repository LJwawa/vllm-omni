#!/bin/bash
set -euo pipefail
private=/data/codex-runs/h3-nightly-my3o0O/vdn-dit-rsi-20261205/K5-framework-formal-b11-b12-dedicated-lane-tools-01
root=$(dirname "$private")
attempt=$1
[[ "$attempt" =~ ^K5-formal-api-step4-[0-9]+$ ]]
out="$root/results/$attempt"
available=$(df -B1 --output=avail "$root" | tail -1 | tr -d ' ')
[[ "$available" -ge 1000000000 ]]
cd "$out"
[[ $(cat exit-code) == 0 ]]
cp -- "$private/source-provenance.json" "$private/implementation.patch" .
trace=$(python3 - <<'PY'
from pathlib import Path
import json
status = json.loads(Path("status.json").read_text())
assert status["status"] == "captured" and not status["survivors"]
path = Path("step4-traces") / "rank0" / status["trace"]
assert path.is_dir() and list(Path("step4-traces").iterdir()) == [path.parent]
print(path)
PY
)
container=h3-nightly-prs-my3o0O
if [[ ! -s "$trace/ASCEND_PROFILER_OUTPUT/trace_view.json" ]]; then
    docker exec -e PYTHONDONTWRITEBYTECODE=1 "$container" bash -lc '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec timeout 180s python3 -B -c "import sys; from torch_npu.profiler.profiler import analyse; analyse(sys.argv[1], max_process_number=4)" "$1"
' _ "/run-h3/vdn-dit-rsi-20261205/results/$attempt/$trace" > parse.log 2>&1
fi
test -s "$trace/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
test -s "$trace/ASCEND_PROFILER_OUTPUT/trace_view.json"
test -s "$trace/profiler_info_0.json"
python3 - "$trace" <<'PY'
from pathlib import Path
import csv
import hashlib
import json
import sys

trace = Path(sys.argv[1])
output = trace / "ASCEND_PROFILER_OUTPUT"
trace_json = json.loads((output / "trace_view.json").read_text(encoding="utf-8-sig"))
events = trace_json["traceEvents"] if isinstance(trace_json, dict) else trace_json
steps = sorted({event.get("name") for event in events if str(event.get("name")).startswith("VDN_RSI_DiT_step_")})
if steps != ["VDN_RSI_DiT_step_4"]:
    raise ValueError(f"Expected only DiT step 4, got {steps}")
with (output / "kernel_details.csv").open(newline="", encoding="utf-8-sig") as file:
    count = sum(1 for _ in csv.DictReader(file))
assert count > 0
Path("profiling-verification.json").write_text(json.dumps({"trace": trace.as_posix(), "rank": 0, "steps": steps, "kernels": count}, indent=2))
items = list(trace.rglob("*"))
items += [Path(p) for p in ("status.json", "parse.log", "profiling-verification.json", "exit-code", "server-process.json",
    "source-provenance.json", "pinned-setup.json", "numa-pinned-placement.json", "numa-thp.json", "native-host-allocation.json", "profile-FULL-01.request.json", "profile-FULL-01.validation.json", "resources-before.txt", "resources-during.txt", "resources-after.txt")]
items += list(Path().glob("profile-FULL-01-full-vdn-rank*.json")) + list(Path().glob("profile-FULL-01-step-timings-rank*.json"))
items += list(Path().glob("frame-arrivals-rank*.json"))
items += list(Path().glob("block9-timeline-rank*.json"))
items += [Path("block9-native-placement.json"), Path("carried-first-prefetch.json"), Path("native-hot-placement.json"), Path("native-tail-placement.json"), Path("implementation.patch")]
items += list(Path().glob("shared-libraries-*.json")) + [Path("series-receipt.json")]
items += [Path("prefetch-route-check.json")]
items += list(Path().glob("dit-events-rank*.jsonl"))
items = sorted(p for p in items if p.is_file())
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {p.as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in items}
Path("manifest.json").write_text(json.dumps(manifest, indent=2))
with Path("pack-list.txt").open("w") as file:
    for path in manifest:
        file.write(path + "\n")
    file.write("manifest.json\n")
print("ARCHIVE_FILES", len(manifest), "KERNELS", count, "TRACE", trace)
PY
tar -czf rank0-insight.tar.gz -T pack-list.txt
sha256sum rank0-insight.tar.gz > rank0-insight.tar.gz.sha256
sha256sum -c rank0-insight.tar.gz.sha256
