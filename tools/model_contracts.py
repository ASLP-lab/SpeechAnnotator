"""Checkpoint-family checks for the Instruct-only release configuration."""
import json
from pathlib import Path


def validate_omni_instruct(model_dir):
    directory = Path(model_dir)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    sections = ("thinker_config", "talker_config", "code2wav_config")
    if config.get("model_type") != "qwen3_omni_moe" or any(not isinstance(config.get(k), dict) or not config[k] for k in sections):
        raise ValueError(
            f"Official Qwen3-Omni-30B-A3B-Instruct weights are required: {directory}. "
            "The checkpoint configuration does not identify the full Instruct model. "
            "Download it into a fresh directory with scripts/download_models.py "
            "--only Qwen3-Omni-30B-A3B-Instruct and set QWEN_OMNI_MODEL to that directory."
        )
