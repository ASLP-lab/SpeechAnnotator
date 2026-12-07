#!/usr/bin/env python3
"""SpeechAnnotator orchestration for the paper configuration."""
from __future__ import annotations

import argparse
import hashlib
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
    name = "FRONTEND" if stage in (1, 2) else "OMNI" if stage in (4, 7, 9, 11) else "DATA"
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

def check_paper_requirements(stages):
    """Check the selected paper stages without loading any model weights."""
    from tools.preflight import check_requirements
    common = [stage for stage in stages if stage in (5, 7, 8, 9, 10, 11, 12)]
    if 4 in stages and 7 not in common:
        common.append(7)  # Same Instruct model and Omni runtime.
    if common:
        check_requirements(common, stage_python)
    modules = {}
    if set(stages) & {1, 2}:
        modules[stage_python(1)] = {"torch", "librosa", "soundfile", "transformers", "av"}
    if 6 in stages:
        modules[os.environ.get("EMOTION_PYTHON", sys.executable)] = {"torch", "funasr", "soundfile"}
        modules.setdefault(os.environ.get("SED_PYTHON", sys.executable), set()).update(
            {"torch", "torchaudio", "librosa", "pandas", "scipy", "dcase_util", "sed_scores_eval"})
    errors = []
    for python, names in modules.items():
        if not shutil.which(python):
            errors.append(f"Missing Python: {python}")
            continue
        probe = f"import importlib.util; names={sorted(names)!r}; missing=[n for n in names if importlib.util.find_spec(n) is None]; print(','.join(missing)); raise SystemExit(bool(missing))"
        result = subprocess.run([python, "-c", probe], capture_output=True, text=True)
        if result.returncode:
            errors.append(f"{python}: {result.stdout.strip()} {result.stderr.strip()}")
    if not shutil.which("ffmpeg"):
        errors.append("FFmpeg is required for compressed media inputs.")
    from tools.common import MODEL_ROOT
    required = {}
    if 1 in stages:
        required["FullSubNet"] = Path(os.environ.get("FULLSUBNET_CHECKPOINT", MODEL_ROOT / "FullSubNet/fullsubnet_best_model_58epochs.tar"))
    if 2 in stages:
        required["MOSS"] = Path(os.environ.get("MOSS_MODEL", MODEL_ROOT / "MOSS-Transcribe-Diarize")) / "config.json"
    if 6 in stages:
        required["Emotion2vec"] = Path(os.environ.get("EMOTION2VEC_MODEL", MODEL_ROOT / "emotion2vec_plus_large")) / "model.pt"
        required["SED"] = Path(os.environ.get("SED_CHECKPOINT", MODEL_ROOT / "PretrainedSED/BEATs_strong_1.pt"))
    for name, path in required.items():
        if not path.is_file() or not path.stat().st_size:
            errors.append(f"Missing {name} weights: {path}")
    if errors:
        raise RuntimeError("\n".join(errors))


def paper_commands(stages, manifest, output, evaluation, server):
    commands = []
    for stage in stages:
        if stage <= 4:
            commands.append((stage, [stage_python(stage), str(ROOT / "tools/paper_frontend.py"),
                "--stage", str(stage), "--manifest", str(manifest), "--output-root", str(output)]))
        elif stage == 6:
            commands.append((stage, [stage_python(6), str(ROOT / 'tools/paper_priors.py'),
                '--model', 'both', '--manifest', str(manifest), '--output-root', str(output)]))
        else:
            commands.append((stage, [stage_python(stage), str(ROOT / "tools/manifest_batch.py"),
                "--manifest", str(manifest), "--output-root", str(output), "--stage", str(stage),
                "--base-url", server.url]))
    return commands


def main():
    parser = argparse.ArgumentParser(description="SpeechAnnotator paper pipeline (arXiv:2609.09947v1)")
    parser.add_argument("start", type=int, nargs="?", default=1)
    parser.add_argument("end", type=int, nargs="?", default=12)
    parser.add_argument("--manifest", default=os.environ.get("MANIFEST"))
    parser.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", "outputs/run"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= 12:
        parser.error("stages must satisfy 1 <= start <= end <= 12")
    if not args.manifest:
        parser.error("set MANIFEST or pass --manifest")
    manifest = Path(args.manifest).resolve()
    output = Path(args.output_root).resolve()
    from tools.preflight import validate_manifest
    evaluation = os.environ.get("EVAL_MODE", "0") == "1"
    items = validate_manifest(manifest, evaluation)
    skipped = {int(value) for value in os.environ.get("SKIP_STAGES", "").split(",") if value.strip()}
    if evaluation:
        skipped.update({2, 4})  # Reference speakers, boundaries AND transcripts.
    stages = [stage for stage in range(args.start, args.end + 1) if stage not in skipped]
    if not stages:
        parser.error("no stages selected")
    for child in output.glob("*/"):
        if (child / "vibevoice_segments.json").exists() or (child / "cleanmel.wav").exists():
            raise RuntimeError("This directory contains legacy frontend results. Choose a fresh output directory for the paper pipeline.")
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("OMNI_ENABLE_THINKING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("QWEN36_VLLM_BIN", str(Path(stage_python(9)).parent / "vllm"))
    os.environ.setdefault("MANIFEST_TIMING_RUN_ID", time.strftime("%Y%m%d_%H%M%S"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output / ".cache/numba"))
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    for name in ("NO_PROXY", "no_proxy"):
        values = [value for value in os.environ.get(name, "").split(",") if value]
        os.environ[name] = ",".join(dict.fromkeys(values + ["localhost", "127.0.0.1"]))
    server = TextServer(output)
    os.environ["OPENAI_BASE_URL"] = server.url
    commands = paper_commands(stages, manifest, output, evaluation, server)
    if args.dry_run:
        for stage, command in commands:
            print(f"Stage {stage}: {shlex.join(command)}")
        return
    check_paper_requirements(stages)
    if args.check:
        print("Paper pipeline preflight passed.")
        return
    output.mkdir(parents=True, exist_ok=True)
    state = {"paper": "2609.09947v1", "pipeline": "fullsubnet-moss-omni-priors",
             "manifest": str(manifest), "evaluation": evaluation, "stages": stages}
    state["models"] = hashlib.sha256((ROOT / "configs/models.json").read_bytes()).hexdigest()
    code = hashlib.sha256()
    for path in sorted((ROOT / "tools").rglob("*.py")):
        code.update(path.relative_to(ROOT).as_posix().encode())
        code.update(path.read_bytes())
    state["code"] = code.hexdigest()
    state["settings"] = {name: os.environ.get(name, "") for name in [
        "MODEL_ROOT", "MOSS_MODEL", "FULLSUBNET_CHECKPOINT", "EMOTION2VEC_MODEL",
        "SED_CHECKPOINT", "QWEN_OMNI_MODEL", "QWEN36_MODEL", "OMNI_ENABLE_THINKING"]}
    config = output / "run_config.json"
    if config.is_file():
        previous = json.loads(config.read_text())
        if any(previous.get(key) != state.get(key) for key in ("pipeline", "evaluation", "models", "code", "settings")):
            raise RuntimeError("Pipeline/evaluation mode changed; choose a fresh output directory.")
    config.write_text(json.dumps(state, indent=2) + "\n")
    from tools.manifest_timing import StageTimer
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        for stage, command in commands:
            if stage in (8, 12):
                server.start()
            else:
                server.stop()
            print(shlex.join(command), flush=True)
            with StageTimer(output_root=output, stage=stage, manifest=manifest, audio_count=len(items)):
                subprocess.run(command, check=True)
        if 12 in stages:
            subprocess.run([sys.executable, str(ROOT / "scripts/validate_outputs.py"),
                            "--manifest", str(manifest), "--output-root", str(output)], check=True)
    finally:
        server.stop()

if __name__ == "__main__":
    main()
