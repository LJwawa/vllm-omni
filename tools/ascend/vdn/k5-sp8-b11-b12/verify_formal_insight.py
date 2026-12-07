"""Check the formal rank0 profile archive, extract it and check the Insight input."""

import csv
import hashlib
import json
import sys
import tarfile
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(archive):
    root = archive.parent.resolve()
    expected = (root / (archive.name + ".sha256")).read_text().split()[0]
    assert digest(archive) == expected
    with tarfile.open(archive) as bundle:
        manifest = json.load(bundle.extractfile("manifest.json"))
        members = bundle.getmembers()
        assert len(members) == len(manifest) + 1
        assert {member.name for member in members} == set(manifest) | {"manifest.json"}
        for member in members:
            assert member.isfile() and (root / member.name).resolve().is_relative_to(root), member.name
        bundle.extractall(root, filter="data")
    for name, item in manifest.items():
        path = root / name
        assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"], name

    metadata = json.loads((root / "status.json").read_text())
    assert metadata["status"] == "captured" and not metadata["survivors"]
    assert metadata["rank"] == 0 and metadata["step"] == 4
    assert metadata["request"]["curl"].startswith("200 ") and metadata["request"]["curl_exit"] == 0
    trace = root / "step4-traces" / "rank0" / metadata["trace"]
    assert list(trace.parent.parent.iterdir()) == [trace.parent] and list(trace.parent.iterdir()) == [trace]
    output = trace / "ASCEND_PROFILER_OUTPUT"
    assert (output / "ascend_pytorch_profiler_0.db").stat().st_size
    events = json.loads((output / "trace_view.json").read_text(encoding="utf-8-sig"))
    if isinstance(events, dict):
        events = events["traceEvents"]
    steps = {t.get("name") for t in events if str(t.get("name")).startswith("VDN_RSI_DiT_step_")}
    assert steps == {"VDN_RSI_DiT_step_4"}
    with (output / "kernel_details.csv").open(newline="", encoding="utf-8-sig") as file:
        kernels = sum(1 for _ in csv.DictReader(file))
    assert kernels > 0
    return {
        "status": "verified",
        "archive_sha256": expected,
        "files": len(manifest),
        "bytes": sum(item["bytes"] for item in manifest.values()),
        "kernels": kernels,
        "trace_directory": str(trace),
    }


if __name__ == "__main__":
    archive = Path(sys.argv[1])
    result = json.dumps(verify(archive), indent=2) + "\n"
    (archive.parent / "local-verification.json").write_text(result, encoding="utf-8")
    print(result, end="")
