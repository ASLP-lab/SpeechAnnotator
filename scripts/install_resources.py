#!/usr/bin/env python3
"""Install the separately distributed DataSpeech resource archive, with hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--destination", type=Path, default=Path(os.environ.get("DATASPEECH_RESOURCE_DIR", ROOT / "resources/dataspeech")))
    args = ap.parse_args()
    files = json.loads((ROOT / "configs/dataspeech_resources.json").read_text())
    expected = {f["path"]: f for f in files}
    with tarfile.open(args.archive, "r:*") as archive, tempfile.TemporaryDirectory() as tmp:
        found = set()
        for member in archive:
            if member.isdir():
                continue
            name = member.name
            if not member.isfile() or name not in expected or name in found:
                raise SystemExit(f"Unexpected archive member: {name}")
            info = expected[name]
            if member.size != info["bytes"]:
                raise SystemExit(f"Size mismatch: {name}")
            path = Path(tmp) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, path.open("wb") as dest:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    dest.write(block)
            if digest.hexdigest() != info["sha256"]:
                raise SystemExit(f"Checksum mismatch: {name}")
            found.add(name)
        if found != set(expected):
            raise SystemExit(f"Missing archive members: {sorted(set(expected) - found)}")
        args.destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp, args.destination, dirs_exist_ok=True)
    print(f"Installed and verified {len(found)} resources in {args.destination}")


if __name__ == "__main__":
    main()
