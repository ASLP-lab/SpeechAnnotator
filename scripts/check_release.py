#!/usr/bin/env python3
"""Check the source distribution for generated/private/nonportable artifacts."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    document_images = {Path("assets/paper-architecture.png"), Path("assets/paper-annotation-schema.png")}
    manifest = ROOT / "assets/paper_figures.json"
    image_records = {Path("assets") / entry["path"]: entry for entry in json.loads(manifest.read_text())["images"]} if manifest.is_file() else {}
    ignored_dirs = {".git", ".claude", ".aws", ".codex", ".venvs", "resources", "outputs", "logs", "generated", ".pytest_cache", ".cache", "__pycache__"}
    banned_dirs = {"node_modules"}
    banned_suffixes = {".pt", ".ckpt", ".onnx", ".so", ".wav", ".flac", ".mp3", ".mp4", ".safetensors", ".pyc"}
    private_paths = re.compile(r"/(?:PMAILAB/|mnt/node\d|home/work_nfs|nvmework\d)")
    secrets = re.compile(r"(?:sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
    paths = []
    for directory, subdirs, files in os.walk(ROOT):
        subdirs[:] = [d for d in subdirs if d not in ignored_dirs and not (Path(directory) == ROOT and d == "models")]
        for name in subdirs:
            if (Path(directory) / name).is_symlink():
                errors.append(f"Source directory symlink: {Path(directory, name).relative_to(ROOT)}")
        paths.extend(Path(directory) / name for name in files)
    for p in sorted(paths):
        rel = p.relative_to(ROOT)
        if p.name in {"local.env", ".env"} or p.name.startswith(".env.") or p.suffix in {".gz", ".zip", ".pyc"}:
            continue
        if p.is_symlink():
            errors.append(f"Symlink: {rel}")
        if not p.is_file():
            continue
        if set(rel.parts) & banned_dirs or p.suffix in banned_suffixes or p.stat().st_size > 10 * 1024 * 1024:
            errors.append(f"Unexpected artifact: {rel}")
            continue
        if rel in document_images:
            payload = p.read_bytes()
            record = image_records.get(rel, {})
            if len(payload) < 33 or payload[:8] != b"\x89PNG\r\n\x1a\n" or payload[12:16] != b"IHDR":
                errors.append(f"Invalid documentation PNG: {rel}")
            elif (len(payload) != record.get("bytes") or hashlib.sha256(payload).hexdigest() != record.get("sha256")
                  or struct.unpack(">II", payload[16:24]) != (record.get("width"), record.get("height"))):
                errors.append(f"Original figure size or checksum mismatch: {rel}")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeError:
            errors.append(f"Unexpected binary file: {rel}")
            continue
        if private_paths.search(text) or secrets.search(text):
            errors.append(f"Private path or credential pattern: {rel}")
        if p.suffix == ".py":
            try:
                ast.parse(text)
            except SyntaxError as exc:
                errors.append(f"Syntax error in {rel}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Source audit passed.")


if __name__ == "__main__":
    main()
