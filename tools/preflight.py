"""Input and installation checks that never load model weights."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def validate_manifest(path: Path, eval_mode: bool = False) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Manifest must be a nonempty JSON array")
    seen = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("new_audio_path"), str):
            raise ValueError(f"Manifest item {index}: missing new_audio_path")
        audio = Path(item["new_audio_path"])
        if not audio.is_absolute():
            audio = path.parent / audio
        if not audio.is_file():
            raise ValueError(f"Missing audio: {audio}")
        if audio.stem in seen:
            raise ValueError(f"Duplicate audio basename: {audio.stem}; job directories would collide")
        seen.add(audio.stem)
        if eval_mode:
            annotation = item.get("new_json_path")
            if not annotation:
                raise ValueError(f"Evaluation item {index} needs new_json_path")
            annotation = Path(annotation)
            if not annotation.is_absolute():
                annotation = path.parent / annotation
            data = json.loads(annotation.read_text(encoding="utf-8"))
            segments = data.get("audio_segments", data.get("segments", [])) if isinstance(data, dict) else data
            if not isinstance(segments, list) or not segments:
                raise ValueError(f"No annotation segments: {annotation}")
    return items


def check_requirements(stages, stage_python):
    from tools.common import DEFAULT_QWEN36_MODEL, DEFAULT_QWEN3_ASR_MODEL, DEFAULT_QWEN_OMNI_MODEL, DEFAULT_VIBEVOICE_MODEL
    errors = []
    modules = {}
    for stage in stages:
        python = stage_python(stage)
        names = modules.setdefault(python, {"torch", "soundfile", "tqdm"})
        names.update({1: {"mamba_ssm", "torchaudio", "encodec", "yaml"}, 2: {"transformers", "accelerate"}, 4: {"qwen_asr", "vllm"}, 5: {"librosa", "pyworld", "pyloudnorm", "onnxruntime", "jieba", "pypinyin", "nltk", "autoregistry"}, 6: {"speechbrain", "loralib", "torchaudio"}, 7: {"vllm", "qwen_omni_utils", "transformers"}, 8: {"openai"}, 9: {"vllm", "qwen_omni_utils", "transformers"}, 11: {"openai", "vllm", "qwen_omni_utils"}, 12: {"openai"}}.get(stage, set()))
    for python, names in sorted(modules.items()):
        if not shutil.which(python):
            errors.append(f"Python not found: {python}")
            continue
        probe = f"import importlib.util; names={sorted(names)!r}; missing=[n for n in names if importlib.util.find_spec(n) is None]; print(','.join(missing)); raise SystemExit(bool(missing))"
        result = subprocess.run([python, "-c", probe], text=True, capture_output=True)
        if result.returncode:
            errors.append(f"Missing base dependencies in {python}: {result.stdout.strip()} {result.stderr.strip()}")
    models = {}
    if 2 in stages:
        models["VibeVoice"] = DEFAULT_VIBEVOICE_MODEL
    if 4 in stages:
        models["Qwen3-ASR"] = DEFAULT_QWEN3_ASR_MODEL
    if set(stages) & {7, 9, 11}:
        models["Qwen3-Omni"] = DEFAULT_QWEN_OMNI_MODEL
    if set(stages) & {8, 11, 12}:
        models["Qwen3.6"] = DEFAULT_QWEN36_MODEL
        if not shutil.which(os.environ["QWEN36_VLLM_BIN"]):
            errors.append("QWEN36_VLLM_BIN does not point to an executable vllm CLI")
    for name, value in models.items():
        directory = Path(value)
        if not (directory / "config.json").is_file() or not any(directory.glob("*.safetensors")) and not any(directory.glob("*.bin")):
            errors.append(f"Incomplete model {name}: {directory}")
    if set(stages) & {7, 9, 11} and (Path(DEFAULT_QWEN_OMNI_MODEL) / "config.json").is_file():
        from tools.model_contracts import validate_omni_instruct
        try:
            validate_omni_instruct(DEFAULT_QWEN_OMNI_MODEL)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    if 1 in stages:
        preset = os.environ.get("CLEANMEL_MODEL", "offline_S_mask")
        weights = Path(os.environ.get("CLEANMEL_WEIGHTS_DIR", ROOT / "models/CleanMel"))
        for rel in [f"enhancement/{preset.replace('offline_', 'offline_CleanMel_')}.ckpt", "vocos/vocos_offline.pt"]:
            if not (weights / rel).is_file():
                errors.append(f"Missing CleanMel weight: {weights / rel}")
    if 5 in stages:
        resources = Path(os.environ.get("DATASPEECH_RESOURCE_DIR", ROOT / "resources/dataspeech"))
        for rel in ["zh_feature_extractor/bert/model.onnx", "zh_g2p/blstm/model.onnx", "zh_rhythm/blstm/model.onnx", "en_g2p/checkpoint20.npz", "zh_normalizer/npu/npu_normal.cpython-310-x86_64-linux-gnu.so"]:
            if not (resources / rel).is_file():
                errors.append(f"Missing DataSpeech resource: {resources / rel}; install the resource attachment")
        result = subprocess.run([stage_python(5), "-c", "import sys; raise SystemExit(sys.version_info[:2] != (3,10))"], capture_output=True)
        if result.returncode:
            errors.append("Exact DataSpeech frontend requires Python 3.10 (bundled normalizer ABI)")
    if errors:
        raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))
