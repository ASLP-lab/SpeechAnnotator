import json
import sys
import tempfile
from pathlib import Path

from tools.common import (
    DEFAULT_CLEANMEL_MODEL,
    DEFAULT_QWEN3_ASR_MODEL,
    DEFAULT_QWEN36_MODEL,
    DEFAULT_QWEN_OMNI_MODEL,
    REPO_ROOT,
    run_cmd,
)

CLEANMEL_SCRIPT = REPO_ROOT / "tools" / "CleanMel" / "infer_cleanmel.py"
DATASPEECH_SCRIPT = REPO_ROOT / "tools" / "dataspeech" / "dataspeech.py"
QWEN3_ASR_SCRIPT = REPO_ROOT / "tools" / "qwen3asr" / "infer.py"
QWEN3_OMNI_GLOBAL_SCRIPT = REPO_ROOT / "tools" / "qwen3omni" / "global_context.py"
QWEN36_PLAN_SCRIPT = REPO_ROOT / "tools" / "prompt_planner.py"
QWEN3_OMNI_SCRIPT = REPO_ROOT / "tools" / "qwen3omni" / "infer.py"

DATASPEECH_MIN_SECONDS = 0.4


def _dataspeech_audio_ready(record: dict) -> bool:
    import soundfile as sf

    wav_path = record.get("wav")
    if not wav_path:
        return False
    try:
        info = sf.info(str(wav_path))
    except (OSError, RuntimeError, sf.LibsndfileError):
        return False
    return info.frames > int(info.samplerate * DATASPEECH_MIN_SECONDS)


def _filter_dataspeech_input(
    input_jsonl: Path, use_denoised: bool = False
) -> tuple[Path, int, int]:
    total = 0
    kept = 0
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    )
    with tmp:
        with open(input_jsonl, encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                total += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if use_denoised and record.get("denoised_wav"):
                    record = dict(record)
                    record["wav"] = record["denoised_wav"]
                if not _dataspeech_audio_ready(record):
                    continue
                tmp.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
    return Path(tmp.name), total, kept


def stage_cleanmel(
    input_audio: Path,
    output_audio: Path,
    model: str = DEFAULT_CLEANMEL_MODEL,
    device: str = "cuda",
):
    print("\n[Stage 1] CleanMel denoise for ASR ...")
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    cleanmel_root = CLEANMEL_SCRIPT.parent
    if str(cleanmel_root) not in sys.path:
        sys.path.insert(0, str(cleanmel_root))
    from infer_cleanmel import CleanMelEnhancer  # noqa: E402

    enhancer = CleanMelEnhancer(model, device)
    enhancer.enhance_file(
        Path(input_audio), Path(output_audio), chunk_sec=20.0, overlap_sec=5.0
    )


def stage_qwen3_asr(
    input_jsonl: Path,
    output_jsonl: Path,
    model_path: str = DEFAULT_QWEN3_ASR_MODEL,
    batch_size: int = 16,
):
    print("\n[Stage 4] Qwen3-ASR retranscribe segments ...")
    cmd = [
        sys.executable,
        str(QWEN3_ASR_SCRIPT),
        "--input-jsonl",
        str(input_jsonl),
        "--output-file",
        str(output_jsonl),
        "--model-path",
        model_path,
        "--batch-size",
        str(batch_size),
    ]
    run_cmd(cmd)


def stage_dataspeech(
    input_jsonl: Path,
    output_jsonl: Path,
    num_workers: int = 4,
    use_denoised: bool = False,
):
    print("\n[Stage 5] dataspeech acoustic features ...")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    filtered_input, total, kept = _filter_dataspeech_input(
        input_jsonl, use_denoised=use_denoised
    )
    skipped = total - kept
    if skipped:
        print(
            f"  dataspeech: skipped {skipped}/{total} segments shorter than "
            f"{DATASPEECH_MIN_SECONDS:.1f}s or unreadable"
        )
    if kept == 0:
        output_jsonl.write_text("", encoding="utf-8")
        filtered_input.unlink(missing_ok=True)
        return
    cmd = [
        sys.executable,
        str(DATASPEECH_SCRIPT),
        "--input-jsonl",
        str(filtered_input),
        "--output-file",
        str(output_jsonl),
        "--num-workers",
        str(num_workers),
    ]
    try:
        run_cmd(cmd)
    finally:
        filtered_input.unlink(missing_ok=True)


def stage_qwen3omni_global_context(
    audio_path: Path,
    output_json: Path,
    model_path: str = DEFAULT_QWEN_OMNI_MODEL,
):
    print("\n[Stage 7] qwen3omni long-audio global context ...")
    cmd = [
        sys.executable,
        str(QWEN3_OMNI_GLOBAL_SCRIPT),
        "--audio",
        str(audio_path),
        "--output-file",
        str(output_json),
        "--model-path",
        model_path,
    ]
    run_cmd(cmd)


def stage_qwen36_prompt_plan(
    audio_path: Path,
    segments_jsonl: Path,
    output_json: Path,
    global_context_json: Path,
    qwen36_model: str = DEFAULT_QWEN36_MODEL,
    dataspeech_jsonl: Path | None = None,
    vox_jsonl: Path | None = None,
    emotion2vec_jsonl: Path | None = None,
    pretrained_sed_jsonl: Path | None = None,
    base_url: str | None = None,
):
    print("\n[Stage 8] qwen3.6 dynamic prompt planning ...")
    cmd = [
        sys.executable,
        str(QWEN36_PLAN_SCRIPT),
        "--audio",
        str(audio_path),
        "--segments-jsonl",
        str(segments_jsonl),
        "--output-file",
        str(output_json),
        "--global-context-json",
        str(global_context_json),
        "--qwen36-model",
        qwen36_model,
    ]
    if dataspeech_jsonl is not None and dataspeech_jsonl.exists():
        cmd.extend(["--dataspeech-jsonl", str(dataspeech_jsonl)])
    if vox_jsonl is not None and vox_jsonl.exists():
        cmd.extend(["--vox-jsonl", str(vox_jsonl)])
    if emotion2vec_jsonl is not None and emotion2vec_jsonl.exists():
        cmd.extend(["--emotion2vec-jsonl", str(emotion2vec_jsonl)])
    if pretrained_sed_jsonl is not None and pretrained_sed_jsonl.exists():
        cmd.extend(["--pretrained-sed-jsonl", str(pretrained_sed_jsonl)])
    if base_url:
        cmd.extend(["--base-url", base_url])
    run_cmd(cmd)


def stage_qwen3omni(
    input_jsonl: Path,
    output_jsonl: Path,
    model_path: str = DEFAULT_QWEN_OMNI_MODEL,
    dataspeech_jsonl: Path | None = None,
    vox_jsonl: Path | None = None,
    emotion2vec_jsonl: Path | None = None,
    pretrained_sed_jsonl: Path | None = None,
    global_context_json: Path | None = None,
    label_plan_json: Path | None = None,
    batch_size: int = 4,
):
    print("\n[Stage 9] qwen3omni audio attribute labeling ...")
    cmd = [
        sys.executable,
        str(QWEN3_OMNI_SCRIPT),
        "--input-jsonl",
        str(input_jsonl),
        "--output-file",
        str(output_jsonl),
        "--model-path",
        model_path,
        "--batch-size",
        str(batch_size),
    ]
    if dataspeech_jsonl is not None and dataspeech_jsonl.exists():
        cmd.extend(["--dataspeech-jsonl", str(dataspeech_jsonl)])
    if vox_jsonl is not None and vox_jsonl.exists():
        cmd.extend(["--vox-jsonl", str(vox_jsonl)])
    if emotion2vec_jsonl is not None and emotion2vec_jsonl.exists():
        cmd.extend(["--emotion2vec-jsonl", str(emotion2vec_jsonl)])
    if pretrained_sed_jsonl is not None and pretrained_sed_jsonl.exists():
        cmd.extend(["--pretrained-sed-jsonl", str(pretrained_sed_jsonl)])
    if global_context_json is not None and global_context_json.exists():
        cmd.extend(["--global-context-json", str(global_context_json)])
    if label_plan_json is not None and label_plan_json.exists():
        cmd.extend(["--label-plan-json", str(label_plan_json)])
    run_cmd(cmd)


