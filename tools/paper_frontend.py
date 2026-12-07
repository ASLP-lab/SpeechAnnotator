"""Paper frontend: FullSubNet, MOSS, canonical segments, Omni transcript refinement."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audio_io import prepare_audio, read_audio
from tools.common import MODEL_ROOT, read_jsonl, write_json, write_jsonl
from tools.manifest_runtime import load_jobs

def backend(name):
    source = ROOT / 'tools' / {'FullSubNet': 'fullsubnet', 'MOSS-Transcribe-Diarize': 'moss'}[name]
    if not source.is_dir():
        raise RuntimeError(f'Missing packaged inference source: {source}')
    sys.path.insert(0, str(source))
    return source


def moss_segments(segments):
    records = []
    for segment in segments:
        start, end = float(segment.start), float(segment.end)
        if start < 0 or end <= start:
            raise ValueError(f"Invalid MOSS timestamp: {start}, {end}")
        speaker = str(segment.speaker)
        if speaker.startswith("S") and speaker[1:].isdigit():
            speaker = "SPEAKER_" + speaker[1:]
        records.append({"Start": start, "End": end, "Speaker": speaker,
                        "Content": segment.text})
    if not records:
        raise ValueError("MOSS returned no complete segments")
    return records

def visible_gpus():
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is not None:
        return [value.strip() for value in configured.split(",") if value.strip() not in ("", "-1")]
    import torch
    return [str(i) for i in range(torch.cuda.device_count())]

def _load_fullsubnet(device):
    backend('FullSubNet')
    from infer_utils import load_model
    checkpoint = Path(os.environ.get('FULLSUBNET_CHECKPOINT',
        MODEL_ROOT / 'FullSubNet/fullsubnet_best_model_58epochs.tar'))
    return load_model(str(checkpoint), device)

def _enhance(model, source, destination, device):
    import numpy as np
    import soundfile as sf
    from infer_utils import load_and_prepare_audio, infer_full_band_crm
    source = prepare_audio(source, destination.parent / 'input/decoded.wav')
    audio, _ = load_and_prepare_audio(str(source))
    wave = infer_full_band_crm(model, audio, device)
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak * 0.95
    sf.write(str(destination), wave, 16000)


def _signature(stage, job):
    import hashlib
    source = job.audio if stage == 1 else job.output_dir / "enhanced.wav"
    stat = source.stat()
    return {"stage": stage, "source": str(source), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "models":
            hashlib.sha256((ROOT / "configs/models.json").read_bytes()).hexdigest(),
            "override": os.environ.get("FULLSUBNET_CHECKPOINT" if stage == 1 else "MOSS_MODEL", "")}

def _artifact_ready(stage, job):
    if os.environ.get("FRONTEND_SKIP_EXISTING", "1") != "1":
        return False
    target = job.output_dir / ("enhanced.wav" if stage == 1 else "moss_segments.json")
    marker = job.output_dir / f".paper_stage{stage}.done"
    try:
        if json.loads(marker.read_text()) != _signature(stage, job):
            return False
        if stage == 1:
            import soundfile as sf
            info = sf.info(target)
            return info.frames > 0 and info.samplerate == 16000
        segments = json.loads(target.read_text())
        return isinstance(segments, list) and bool(segments) and all(
            isinstance(item, dict) and float(item["End"]) > float(item["Start"]) >= 0
            for item in segments)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _worker(stage, gpu, jobs):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    device = torch.device("cuda:0" if gpu is not None else "cpu")
    if stage == 1:
        model = _load_fullsubnet(device)
    else:
        backend("MOSS-Transcribe-Diarize")
        from transformers import AutoModelForCausalLM, AutoProcessor
        from moss_transcribe_diarize import parse_transcript
        from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if gpu is not None else torch.float32
        model_path = os.environ.get("MOSS_MODEL", str(MODEL_ROOT / "MOSS-Transcribe-Diarize"))
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, dtype=dtype).to(device).eval()
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    for job in jobs:
        job.output_dir.mkdir(parents=True, exist_ok=True)
        destination = job.output_dir / ("enhanced.wav" if stage == 1 else "moss_segments.json")
        if _artifact_ready(stage, job):
            continue
        started = time.monotonic()
        if stage == 1:
            temporary = destination.with_name("enhanced.partial.wav")
            try:
                _enhance(model, job.audio, temporary, device)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            source = job.output_dir / "enhanced.wav"
            if not source.is_file():
                raise FileNotFoundError(f"Run FullSubNet first: {source}")
            limit = int(os.environ.get("MOSS_MAX_NEW_TOKENS", "81920"))
            result = generate_transcription(model, processor,
                build_transcription_messages(str(source)), max_new_tokens=limit,
                do_sample=False, device=device, dtype=dtype)
            if result["generated_tokens"] >= limit:
                raise RuntimeError(f"MOSS reached token limit for {job.audio.name}; increase MOSS_MAX_NEW_TOKENS")
            temporary = destination.with_suffix(".partial.json")
            write_json(moss_segments(parse_transcript(result["text"])), temporary)
            temporary.replace(destination)
        (job.output_dir / f".paper_stage{stage}.done").write_text(json.dumps(_signature(stage, job)))
        print(f"Stage {stage}: {job.audio.name}: {time.monotonic()-started:.2f}s", flush=True)

def run_frontend(stage, jobs):
    jobs = [job for job in jobs if not _artifact_ready(stage, job)]
    if not jobs:
        print(f"Stage {stage}: all matching paper artifacts are complete.")
        return
    gpus = visible_gpus()
    if not gpus:
        _worker(stage, None, jobs)
        return
    gpus = gpus[:len(jobs)]
    shards = [[] for _ in gpus]
    for index, job in enumerate(jobs):
        shards[index % len(shards)].append(job)
    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(_worker, stage, gpu, shard) for gpu, shard in zip(gpus, shards)]
        for future in futures:
            future.result()

def split_jobs(jobs, evaluation):
    from tools.segment_tools import load_segments_from_file, stage_split
    for job in jobs:
        source = Path(job.json_path) if evaluation else job.output_dir / "moss_segments.json"
        segments = load_segments_from_file(source)
        if not segments:
            raise ValueError(f"No reference/MOSS segments: {source}")
        original = prepare_audio(job.audio, job.output_dir / "input" / (job.audio.stem + ".wav"))
        enhanced = job.output_dir / "enhanced.wav"
        if not enhanced.is_file():
            raise FileNotFoundError(f"FullSubNet output required: {enhanced}")
        records = stage_split(str(original), segments, job.output_dir / "segments",
                              denoised_audio_path=str(enhanced))
        for record in records:
            record["initial_text"] = record.get("initial_text", record.get("text", ""))
        write_jsonl(records, job.output_dir / "segments.jsonl")

def refine_jobs(jobs):
    if os.environ.get("EVAL_MODE", "0") == "1":
        print("Reference transcripts are preserved in fixed-timeline evaluation.")
        return
    from tools.qwen3omni.infer import (_load_omni_runtime, _run_text_refine_pass,
                                      shutdown_omni_runtime, default_tensor_parallel_size)
    from tools.qwen3omni.runtime_config import omni_gpu_memory_utilization, omni_moe_backend
    from tools.model_contracts import validate_omni_instruct
    from tools.common import DEFAULT_QWEN_OMNI_MODEL
    validate_omni_instruct(DEFAULT_QWEN_OMNI_MODEL)
    Processor, LLM, SamplingParams = _load_omni_runtime()
    model = LLM(model=DEFAULT_QWEN_OMNI_MODEL, trust_remote_code=True,
        tensor_parallel_size=default_tensor_parallel_size(),
        gpu_memory_utilization=omni_gpu_memory_utilization(),
        max_model_len=32768, max_num_seqs=32,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 1},
        moe_backend=omni_moe_backend(), seed=1234)
    processor = Processor.from_pretrained(DEFAULT_QWEN_OMNI_MODEL)
    try:
        for job in jobs:
            path = job.output_dir / "segments.jsonl"
            records = read_jsonl(path)
            _run_text_refine_pass(records, model, processor, SamplingParams, 32, 1)
            write_jsonl(records, path)
    finally:
        shutdown_omni_runtime(model, processor)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    jobs = load_jobs(args.manifest.resolve(), args.output_root.resolve())
    if args.stage in (1, 2):
        run_frontend(args.stage, jobs)
    elif args.stage == 3:
        split_jobs(jobs, os.environ.get("EVAL_MODE", "0") == "1")
    else:
        refine_jobs(jobs)

if __name__ == "__main__":
    main()
