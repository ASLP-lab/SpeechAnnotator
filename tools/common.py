import json
import logging
import os
import subprocess
import warnings
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", REPO_ROOT / "models"))
DEFAULT_VIBEVOICE_MODEL = os.environ.get("VIBEVOICE_MODEL", str(MODEL_ROOT / "VibeVoice-ASR-HF"))
DEFAULT_QWEN_OMNI_MODEL = os.environ.get("QWEN_OMNI_MODEL", str(MODEL_ROOT / "Qwen3-Omni-30B-A3B-Instruct"))
DEFAULT_QWEN3_ASR_MODEL = os.environ.get("QWEN3_ASR_MODEL", str(MODEL_ROOT / "Qwen3-ASR-1.7B"))
DEFAULT_QWEN36_MODEL = os.environ.get("QWEN36_MODEL", str(MODEL_ROOT / "Qwen3.6-27B"))
DEFAULT_CLEANMEL_MODEL = os.environ.get("CLEANMEL_MODEL", "offline_S_mask")


def write_jsonl(records: list[dict], path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(payload: Any, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_cmd(cmd: list[str]):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def setup_quiet(quiet: bool = True):
    if not quiet:
        return

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.ERROR)
    for name in ("transformers", "vllm", "torch", "speechbrain", "jieba"):
        logging.getLogger(name).setLevel(logging.ERROR)
