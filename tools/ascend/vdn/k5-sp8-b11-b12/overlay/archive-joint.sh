set -euo pipefail
out=$1
tools_dir=$2
cd "$out"
test "$(cat exit-code)" = 0
cp -- "$tools_dir/source-provenance.json" "$tools_dir/implementation.patch" .
python3 -B - <<'PY'
from pathlib import Path
import hashlib
import json
status = json.loads(Path("status.json").read_text())
assert status["joint_status"] == "paired_replay" and not status["survivors"]
paths = sorted(
    p for p in Path(".").rglob("*")
    if p.is_file() and "step4-traces" not in p.parts and (p.suffix in (".json", ".jsonl", ".patch") or p.name in {
        "exit-code", "controller.log", "resources-before.txt", "resources-during.txt", "resources-after.txt",
    })
)
assert len(list(Path("frozen-step4").glob("*/*-rank*.json"))) >= 128
for p in paths:
    assert p.stat().st_size < (20 << 20)
Path("paired-file-sha256.txt").write_text(
    "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths)
)
Path("pack-list").write_text("".join(f"{p}\n" for p in paths) + "paired-file-sha256.txt\n")
print("PAIRED_RECEIPTS", len(paths))
PY
tar -czf joint-receipts.tar.gz -T pack-list
sha256sum joint-receipts.tar.gz > joint-receipts.tar.gz.sha256
sha256sum -c joint-receipts.tar.gz.sha256
