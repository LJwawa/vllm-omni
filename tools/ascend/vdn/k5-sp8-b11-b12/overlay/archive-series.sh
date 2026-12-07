#!/bin/bash
set -euo pipefail
attempt=$1
private=$(dirname "$(realpath "$0")")
root=$(dirname "$private")
cd "$root/results"
test "$(cat "$attempt/exit-code")" = 0
python3 -B - "$attempt" <<'SERIES_RECEIPTS'
import json
from pathlib import Path
import shutil
import sys

parent = Path(sys.argv[1])
series = json.loads((parent / "status.json").read_text())
assert series["status"] == "series_captured" and not series["survivors"]
assert [s["midblock_native_prefetch"] for s in series["samples"]] == [0, 1, 1, 0]
for sample in series["samples"]:
    directory = Path(sample["attempt"])
    assert directory.name == parent.name + str(sample["sample"])
    status = {k: v for k, v in series.items() if k != "samples"}
    status.update(sample, status="captured", rank=0, step=4)
    (directory / "status.json").write_text(json.dumps(status, indent=2))
    for pattern in ("exit-code", "server-process.json", "resources-*.txt", "pinned-setup.json",
                    "numa-*.json", "native-*.json", "block9-native-placement.json", "shared-libraries-*.json"):
        for path in parent.glob(pattern):
            shutil.copy2(path, directory / path.name)
SERIES_RECEIPTS
for sample in 1 2 3 4; do
    timeout --kill-after=10s 210s bash "$private/archive.sh" "$attempt$sample"
done
