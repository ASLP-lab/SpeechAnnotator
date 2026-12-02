#!/usr/bin/env python3
"""Portable orchestration for the historically verified 12-stage pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.process_utils import stop_process_group


def stage_python(stage: int) -> str:
    name = "CLEANMEL" if stage == 1 else "ASR" if stage == 4 else "OMNI" if stage in (7, 9, 11) else "DATA"
    return os.environ.get(f"{name}_PYTHON", sys.executable)


class TextServer:
    def __init__(self, output: Path):
        self.proc = None
        self.log = None
        self.port = int(os.environ.get("QWEN36_SERVER_PORT", "8000"))
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.output = output
        self.opener = build_opener(ProxyHandler({}))

    def start(self):
        if self.proc is not None:
            return
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"Port {self.port} is occupied. Choose QWEN36_SERVER_PORT; this runner does not stop existing services.")
        from tools.common import DEFAULT_QWEN36_MODEL
        logpath = self.output / "logs/qwen36_server.log"
        logpath.parent.mkdir(parents=True, exist_ok=True)
        self.log = logpath.open("a", encoding="utf-8")
        cmd = [os.environ["QWEN36_VLLM_BIN"], "serve", DEFAULT_QWEN36_MODEL,
               "--host", "127.0.0.1", "--port", str(self.port),
               "--tensor-parallel-size", os.environ.get("QWEN36_TENSOR_PARALLEL_SIZE", "8"),
               "--max-model-len", os.environ.get("QWEN36_MAX_MODEL_LEN", "65536"),
               "--max-num-seqs", os.environ.get("QWEN36_MAX_NUM_SEQS", "64"),
               "--reasoning-parser", "qwen3", "--language-model-only",
               "--gpu-memory-utilization", os.environ.get("QWEN36_GPU_MEMORY_UTILIZATION", "0.75")]
        print("Starting:", shlex.join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + int(os.environ.get("QWEN36_START_TIMEOUT_S", "900"))
        payload = json.dumps({"model": DEFAULT_QWEN36_MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode()
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                req = Request(self.url + "/chat/completions", data=payload, headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
                with self.opener.open(req, timeout=5) as response:
                    if response.status == 200:
                        return
            except (URLError, OSError, TimeoutError):
                pass
            time.sleep(1)
        raise RuntimeError(f"Qwen server failed to become ready; see {logpath}")

    def stop(self):
        if self.proc is not None:
            stop_process_group(self.proc)
            self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", nargs="?", type=int, default=1)
    parser.add_argument("end", nargs="?", type=int, default=12)
    parser.add_argument("--manifest", default=os.environ.get("MANIFEST", os.environ.get("manifest", "")))
    parser.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", os.environ.get("output_root", "outputs/run")))
    parser.add_argument("--dry-run", action="store_true", help="Validate input and print commands without loading models")
    parser.add_argument("--check", action="store_true", help="Check input, environments, models and resources, then exit")
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= 12:
        parser.error("stages must satisfy 1 <= start <= end <= 12")
    if not args.manifest:
        parser.error("set MANIFEST or pass --manifest")
    manifest = Path(args.manifest).resolve()
    output = Path(args.output_root).resolve()
    from tools.preflight import validate_manifest, check_requirements
    eval_mode = os.environ.get("EVAL_MODE", "0") == "1"
    validate_manifest(manifest, eval_mode)
    start = max(args.start, 3) if eval_mode else args.start
    skipped = {6} | {int(s) for s in os.environ.get("SKIP_STAGES", "").split(",") if s.strip()}
    stages = [s for s in range(start, args.end + 1) if s not in skipped]
    if not stages:
        parser.error("no stages selected")
    # Nested vLLM processes resolve imports from the release, including when cwd differs.
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("QWEN36_VLLM_BIN", str(Path(stage_python(9)).parent / "vllm"))
    os.environ.setdefault("OMNI_ENABLE_THINKING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output / ".cache/numba"))
    os.environ.setdefault("MANIFEST_TIMING_RUN_ID", time.strftime("%Y%m%d_%H%M%S"))
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    for name in ("NO_PROXY", "no_proxy"):
        bypass = [v for v in os.environ.get(name, "").split(",") if v]
        os.environ[name] = ",".join(dict.fromkeys(bypass + ["localhost", "127.0.0.1"]))
    server = TextServer(output)
    os.environ["OPENAI_BASE_URL"] = server.url
    os.environ["QWEN36_SERVER_LOG"] = str(output / "logs/qwen36_review.log")
    if not args.dry_run:
        check_requirements(stages, stage_python)
    if args.check:
        print("Preflight passed.")
        return
    commands = []
    for stage in stages:
        commands.append([stage_python(stage), str(ROOT / "tools/manifest_batch.py"),
                         "--manifest", str(manifest), "--output-root", str(output), "--stage", str(stage),
                         "--split-source", "annotation" if eval_mode else "vibevoice",
                         "--base-url", server.url])
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return
    output.mkdir(parents=True, exist_ok=True)
    from tools.common import DEFAULT_QWEN36_MODEL, DEFAULT_QWEN_OMNI_MODEL, DEFAULT_QWEN3_ASR_MODEL, DEFAULT_VIBEVOICE_MODEL
    (output / "run_config.json").write_text(json.dumps({
        "manifest": str(manifest), "stages": stages, "eval_mode": eval_mode,
        "models": {"qwen36": DEFAULT_QWEN36_MODEL, "omni": DEFAULT_QWEN_OMNI_MODEL, "asr": DEFAULT_QWEN3_ASR_MODEL, "vibevoice": DEFAULT_VIBEVOICE_MODEL},
        "settings": {k: v for k, v in os.environ.items() if (k.startswith(("OMNI_", "ASR_", "QWEN36_", "STAGE", "CLEANMEL_", "VIBEVOICE_", "DATASPEECH_", "POSTPROCESS_")) or k in {"CUDA_VISIBLE_DEVICES", "SKIP_STAGES", "MANIFEST_TIMING_RUN_ID"}) and not k.endswith(("API_KEY", "ACCESS_TOKEN", "AUTH_TOKEN", "PASSWORD", "SECRET"))},
    }, indent=2) + "\n")
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    current = None
    try:
        for stage, cmd in zip(stages, commands):
            if stage in (7, 9, 11):
                server.stop()
            if stage in (8, 12):
                server.start()
            print(f"\nStage {stage}: {shlex.join(cmd)}", flush=True)
            current = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
            rc = current.wait()
            stop_process_group(current, timeout=2)
            current = None
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
    finally:
        if current is not None:
            stop_process_group(current)
        server.stop()
    if 12 in stages:
        subprocess.run([sys.executable, str(ROOT / "scripts/validate_outputs.py"),
                        "--manifest", str(manifest), "--output-root", str(output)], check=True)
    print(f"Completed: {output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
