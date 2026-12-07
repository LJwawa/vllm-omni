"""Verify and stage the validated K5 SP8 release on an existing K5 lab root."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
BASELINE = "K5-framework-formal-b11-b12-all-ranks-tools-01"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path, expected):
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or different file: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", type=Path, help="K5 lab root on the Ascend host")
    parser.add_argument("--install", action="store_true", help="Create the overlay if absent")
    args = parser.parse_args()
    if args.install and args.lab_root is None:
        parser.error("--install requires --lab-root")

    checksums = {}
    for line in (PACKAGE / "files.sha256").read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        checksums[relative] = checksum
        require_hash(PACKAGE / relative, checksum)
    metadata = json.loads((PACKAGE / "release-manifest.json").read_text())
    print(f"PACKAGE_VERIFIED files={len(checksums)}")
    if args.lab_root is None:
        return

    root = args.lab_root.resolve(strict=True)
    name = metadata["overlay_name"]
    destination = root / name
    run_config = (PACKAGE / "overlay" / "run.sh").read_text().splitlines()
    if f"private={destination}" not in run_config:
        raise ValueError("Use the K5 lab root recorded in overlay/run.sh")

    baseline = root / BASELINE
    if not destination.is_dir() and not baseline.is_dir():
        raise FileNotFoundError(f"Missing validated K5 baseline overlay: {baseline}")
    for files in metadata["dependency_fingerprints"].values():
        for entry in files:
            path = Path(entry["path"])
            if path.parts[0] == name and not destination.is_dir():
                path = Path(BASELINE, *path.parts[1:])
            require_hash(root / path, entry["sha256"])
    print(f"LAB_DEPENDENCIES_VERIFIED root={root}")

    sources = PACKAGE / "overlay"
    overlay_files = {name.removeprefix("overlay/"): checksum for name, checksum in checksums.items()
                     if name.startswith("overlay/")}
    if not destination.exists() and args.install:
        if shutil.disk_usage(root).free < 1_000_000_000:
            raise RuntimeError("At least 1 GB of space is required in the lab filesystem")
        with tempfile.TemporaryDirectory(prefix=".k5-release-111-", dir=root) as scratch:
            staged = Path(scratch) / name
            shutil.copytree(baseline, staged, symlinks=True)
            for relative, checksum in overlay_files.items():
                path = staged / relative
                if path.is_symlink():
                    raise ValueError(f"Unexpected symlink in source overlay: {relative}")
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sources / relative, path)
                require_hash(path, checksum)
            shutil.copyfile(PACKAGE / "patches" / "implementation.patch", staged / "implementation.patch")
            staged.rename(destination)

    if destination.is_dir():
        for relative, checksum in overlay_files.items():
            require_hash(destination / relative, checksum)
        print(f"OVERLAY_VERIFIED path={destination}")


if __name__ == "__main__":
    main()
