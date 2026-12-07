#!/usr/bin/env python3
"""Create a reproducible source archive, excluding all runtime artifacts."""
import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {".git", ".claude", ".aws", ".codex", "__pycache__", ".pytest_cache", ".cache", ".venvs", "resources", "outputs", "logs", "generated"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=ROOT.parent / "artifacts")
    args = ap.parse_args()
    if args.output_dir.resolve().is_relative_to(ROOT):
        raise SystemExit("Choose an output directory outside the source tree")
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/check_release.py")], check=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "audio-annotation-pipeline-source.tar.gz"
    count = 0
    with target.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed, tarfile.open(fileobj=compressed, mode="w") as archive:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if rel.parts[0] == "models" or set(rel.parts) & IGNORED or p.name in {"local.env", ".env"} or p.name.startswith(".env."):
                continue
            if p.suffix in {".gz", ".zip", ".pyc"} or not p.is_file():
                continue
            info = archive.gettarinfo(str(p), arcname=f"audio-annotation-pipeline/{rel.as_posix()}")
            info.mtime = info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            with p.open("rb") as source:
                archive.addfile(info, source)
            count += 1
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target.name}: {count} files, {target.stat().st_size} bytes, SHA256 {digest}")


if __name__ == "__main__":
    main()
