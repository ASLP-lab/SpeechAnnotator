#!/usr/bin/env python3
"""Audit recorded requirements against existing environments, without installing.

The parent uses only the standard library. Each environment checks its own
metadata, imports core packages and runs pip check in isolated mode. No model
weights are loaded and no installed files are modified.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import site
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "data": ["torch", "transformers", "numpy", "librosa", "soundfile", "tqdm"],
    "CleanMel": ["torch", "torchaudio", "numpy", "librosa", "mamba_ssm", "tqdm"],
    "asr": ["torch", "transformers", "vllm", "qwen_asr", "tqdm"],
    "omni": ["torch", "transformers", "vllm", "qwen_omni_utils", "tqdm"],
}


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path):
    result = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, version = line.split("==", 1)
        result[canonical(name)] = version
    return result


def inspect_environment(label):
    from packaging.specifiers import SpecifierSet

    pins = read_pins(ROOT / "requirements" / f"{label}.txt")
    snapshot = read_pins(ROOT / "requirements/snapshots" / f"{label}.txt")
    installed = {canonical(d.metadata["Name"]): d.version for d in metadata.distributions() if d.metadata["Name"]}
    rows = []
    for name, expected in sorted(pins.items()):
        actual = installed.get(name)
        rows.append({"package": name, "required": expected, "installed": actual,
                     "matches": actual is not None and SpecifierSet(f"=={expected}").contains(actual)})
    imports = {}
    for name in MODULES[label]:
        try:
            module = importlib.import_module(name)
            origin = Path(module.__file__).resolve()
            inside = origin.is_relative_to(Path(sys.prefix).resolve())
            row = {"version": str(getattr(module, "__version__", "not exposed")), "from_environment": inside}
            if name == "torch":
                row["cuda_build"] = module.version.cuda
            imports[name] = row
        except Exception as exc:
            # Avoid embedding local install paths in a shareable audit report.
            imports[name] = {"error_type": type(exc).__name__}
    with tempfile.TemporaryDirectory(prefix="pipeline-pip-audit-") as cache:
        env = {**os.environ, "PIP_CACHE_DIR": cache, "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        check = subprocess.run([sys.executable, "-I", "-m", "pip", "check"], capture_output=True, text=True, env=env)
    return {"environment": label, "python": sys.version.split()[0], "user_site_enabled": site.ENABLE_USER_SITE,
            "requirement_versions": rows,
            "snapshot_version_drift": [{"package": n, "recorded": v, "installed": installed.get(n)} for n, v in sorted(snapshot.items()) if installed.get(n) != v],
            "core_imports": imports,
            "pip_check": {"exit_code": check.returncode, "messages": check.stdout.strip().splitlines()},
            "clean_install_tested": False, "gpu_inference_tested": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-root", type=Path, default=ROOT / ".venvs")
    ap.add_argument("--asr-env", default="asr", help="Use vllm for the original reference directory")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--inspect-env", choices=list(MODULES), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.inspect_env:
        data = inspect_environment(args.inspect_env)
        print("REQUIREMENTS_AUDIT_JSON=" + json.dumps(data))
        return
    results = []
    for label in MODULES:
        envname = args.asr_env if label == "asr" else label
        executable = args.env_root / envname / "bin/python"
        if not executable.is_file():
            raise SystemExit(f"Missing interpreter: {executable}")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        result = subprocess.run([str(executable), "-I", "-B", str(Path(__file__).resolve()), "--inspect-env", label], text=True, capture_output=True, env=env)
        lines = [line for line in result.stdout.splitlines() if line.startswith("REQUIREMENTS_AUDIT_JSON=")]
        if result.returncode or not lines:
            raise SystemExit(f"Audit failed in {label}: {result.stderr}")
        data = json.loads(lines[-1].split("=", 1)[1])
        results.append(data)
        matches = sum(r["matches"] for r in data["requirement_versions"])
        print(f"{label}: pins {matches}/{len(data['requirement_versions'])}; pip check exit={data['pip_check']['exit_code']}; snapshot drift={len(data['snapshot_version_drift'])}")
    report = {"source": "Existing interpreter metadata and isolated core imports; no package installation", "environments": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))
    # This is an audit of the entire historical environment, not a readiness
    # certificate. Report its existing conflicts through the exit status.
    if any(r["pip_check"]["exit_code"] or any(not p["matches"] for p in r["requirement_versions"]) or any("error_type" in m for m in r["core_imports"].values()) for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
