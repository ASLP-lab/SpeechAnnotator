#!/usr/bin/env python3
"""List, audit or download the pinned Hugging Face models used by this release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.model_contracts import validate_omni_instruct


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_download(model, target):
    if model.get("checkpoint_variant") == "instruct":
        validate_omni_instruct(target)
    if "files" in model:
        for file in model["files"]:
            path = target / file["local"]
            if not path.is_file() or file.get("sha256") and file_sha256(path) != file["sha256"]:
                raise ValueError(f"Missing or mismatched model weight: {path}")
        return
    for name in model.get("required_files", ["config.json", "model.safetensors.index.json"]):
        if not (target / name).is_file():
            raise ValueError(f"Missing model configuration/tokenizer: {target / name}")
    index = json.loads((target / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards:
        raise ValueError(f"Empty model weight index: {target}")
    for name in shards:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not (target / path).is_file() or not (target / path).stat().st_size:
            raise ValueError(f"Missing/empty model weight shard: {name}")


def check_remote(model, api):
    revision = model.get("revision")
    info = api.model_info(model["repo_id"], revision=revision, files_metadata=True, token=False)
    files = {f.rfilename: f for f in info.siblings}
    required = [f["remote"] for f in model["files"]] if "files" in model else model.get("required_files", ["config.json", "model.safetensors.index.json"])
    missing = [name for name in required if name not in files]
    if missing:
        raise ValueError(f"Missing upstream files in {model['repo_id']}: {missing}")
    weights = []
    for file in model.get("files", []):
        remote = files[file["remote"]]
        lfs = getattr(remote, "lfs", None)
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if sha and file.get("sha256") and sha != file["sha256"]:
            raise ValueError(f"Upstream weight hash differs from the reference: {file['remote']}")
        weights.append({"file": file["remote"], "sha256": sha, "matches_reference": sha == file.get("sha256") if sha else None})
    shard_comparisons = []
    for file in model.get("reference_weight_metadata", []):
        remote = files.get(file["file"])
        if remote is None:
            raise ValueError(f"Reference shard missing upstream: {file['file']}")
        lfs = getattr(remote, "lfs", None)
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if not sha or sha != file["sha256"]:
            raise ValueError(f"Reference cached shard hash differs upstream: {file['file']}")
        shard_comparisons.append({"file": file["file"], "cached_sha256_matches_upstream": True})
    return {"name": model["name"], "repo_id": model["repo_id"], "revision": info.sha,
            "huggingface_url": f"https://huggingface.co/{model['repo_id']}",
            "required_files_found": required, "individual_weights": weights,
            "reference_cached_shard_hashes": shard_comparisons,
            "full_weights_downloaded": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", type=Path, default=Path(os.environ.get("MODEL_ROOT", ROOT / "models")))
    ap.add_argument("--only", nargs="*", help="Download only these local model names")
    ap.add_argument("--lock", type=Path, default=ROOT / "configs/models.json")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--list", action="store_true", help="Print model URLs and destinations without network access")
    modes.add_argument("--check-remote", action="store_true", help="Check pinned revisions, required files and available weight hashes without downloading weights")
    modes.add_argument("--verify-only", action="store_true", help="Check local model files/shards without network access")
    ap.add_argument("--report", type=Path, help="Write --check-remote results as JSON")
    args = ap.parse_args()
    spec = json.loads(args.lock.read_text())
    selected = [m for m in spec if not args.only or m["name"] in args.only]
    if args.only and set(args.only) - {m["name"] for m in selected}:
        raise SystemExit("Unknown model name in --only")
    if args.list:
        for model in selected:
            print(f"{model['name']}\n  https://huggingface.co/{model['repo_id']}\n  revision: {model.get('revision') or 'resolve at download'}\n  local: {args.model_root / model['name']}")
        return
    if args.verify_only:
        for model in selected:
            verify_download(model, args.model_root / model["name"])
            print(f"Verified local model: {model['name']}")
        return
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    api = HfApi()
    if args.check_remote:
        checked = []
        for model in selected:
            checked.append(check_remote(model, api))
            print(f"Verified upstream revision and file list: {model['name']} at {checked[-1]['revision']}")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(checked, indent=2) + "\n")
        return
    args.model_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.model_root / "downloaded_models.lock.json"
    previous = json.loads(lock_path.read_text()) if lock_path.is_file() else []
    resolved = {model["name"]: model for model in previous}
    for model in selected:
        revision = model.get("revision") or api.model_info(model["repo_id"]).sha
        target = args.model_root / model["name"]
        if model.get("checkpoint_variant") == "instruct" and (target / "config.json").is_file():
            validate_omni_instruct(target)
        if "files" in model:
            for file in model["files"]:
                cached = hf_hub_download(model["repo_id"], file["remote"], revision=revision)
                digest = file_sha256(cached)
                if file.get("sha256") and digest != file["sha256"]:
                    raise SystemExit(f"Reference weight mismatch: {file['remote']}; do not mix model variants")
                dest = target / file["local"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, dest)
        else:
            snapshot_download(model["repo_id"], revision=revision, local_dir=str(target), ignore_patterns=["*.gguf", "*.onnx", "*.mp4", "*.wav"])
        verify_download(model, target)
        resolved[model["name"]] = {**model, "revision": revision}
        lock_path.write_text(json.dumps(list(resolved.values()), indent=2) + "\n")
        print(f"Downloaded {model['name']} at {revision}")


if __name__ == "__main__":
    main()
