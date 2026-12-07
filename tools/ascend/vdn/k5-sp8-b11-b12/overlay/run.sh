#!/bin/bash
set -euo pipefail
private=/data/codex-runs/h3-nightly-my3o0O/vdn-dit-rsi-20261205/K5-framework-formal-b11-b12-dedicated-lane-tools-01
root=$(dirname "$private")
attempt=$1
[[ "$attempt" =~ ^K5-formal-api-step4-[0-9]+$ ]]
available=$(df -B1 --output=avail "$root" | tail -1 | tr -d ' ')
[[ "$available" -ge 1000000000 ]]
out="$root/results/$attempt"
docker exec h3-nightly-prs-my3o0O test ! -e "/dev/shm/codex-$attempt-packed-dit"
mkdir -- "$out"
snapshot() {
    date --iso-8601=seconds
    awk '/^(MemAvailable|SwapFree|Shmem):/{print}' /proc/meminfo
    npu-smi info
}
snapshot > "$out/resources-before.txt"
python3 - "$out/resources-before.txt" <<'PY'
import re
import sys
from pathlib import Path
rows = re.findall(r"\|\s*0\s*\|\s*[a-fA-F0-9]+:[a-fA-F0-9]+:[a-fA-F0-9]+\.\d\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|", Path(sys.argv[1]).read_text())
if len(rows) != 8 or any(int(core) != 0 or int(total) - int(used) < 40960 for core, used, total in rows):
    raise RuntimeError(f"SP8 profiling preflight, AICore=0 and >=40 GiB headroom per card: {rows}")
print("RESOURCE_GATE_OK")
PY
if [[ -n "$(ss -H -ltn '( sport = :19085 or sport = :29685 )')" ]]; then
    echo "K5 capture service or HCCL port is already in use" >&2
    exit 2
fi
(while sleep 10; do snapshot; done) >> "$out/resources-during.txt" 2>&1 &
monitor=$!
cleanup() {
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    snapshot > "$out/resources-after.txt"
}
trap cleanup EXIT
set +e
docker exec -e "K5_CAPTURE_ATTEMPT=$attempt" -e "K5_QUEUE_PERSISTENT_H2D_ACTIVE=${K5_QUEUE_PERSISTENT_H2D_ACTIVE:-0}" -e PYTHONDONTWRITEBYTECODE=1 \
    -e "K5_NATIVE_TAIL_ACTIVE=${K5_NATIVE_TAIL_ACTIVE:-0}" \
    -e "K5_COALESCE_LASER_GUARDS=${K5_COALESCE_LASER_GUARDS:-1}" -e "K5_NATIVE_HOT_ACTIVE=${K5_NATIVE_HOT_ACTIVE:-1}" -e "K5_CROSS_STEP_TRIGGER_BLOCK=${K5_CROSS_STEP_TRIGGER_BLOCK:-49}" -e "K5_CROSS_STEP_PREFETCH=${K5_CROSS_STEP_PREFETCH:-0}" -e "K5_NATIVE_BLOCK9_ACTIVE=${K5_NATIVE_BLOCK9_ACTIVE:-1}" -e K5_STATIC_VDN_BOUNDS=1 -e K5_LINEAR_PREP_WHILE_GUARD=0 -e K5_CACHE_PLACEMENT=all -e PYTHONPATH=/run-h3/vdn-dit-rsi-20261205 h3-nightly-prs-my3o0O \
    timeout --kill-after=40s 2520s python3 -u /run-h3/vdn-dit-rsi-20261205/K5-framework-formal-b11-b12-dedicated-lane-tools-01/capture.py \
    > "$out/controller.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$out/exit-code"
exit "$rc"
