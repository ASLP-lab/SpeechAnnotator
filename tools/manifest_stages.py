"""Manifest batch stage implementations (stages 1-12)."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from itertools import repeat
from pathlib import Path

from tqdm import tqdm

from tools.common import REPO_ROOT, read_jsonl, write_json, write_jsonl
from tools.manifest_runtime import (
    ManifestJob,
    append_cleanmel_skip_log,
    append_vibevoice_skip_log,
    check_prerequisites,
    cleanmel_output_exists,
    cleanup_temp_files,
    collect_labeling_segments,
    collect_segments_jsonl,
    scatter_jsonl_by_job,
    scatter_omni_results_by_job,
    skip_job,
    split_round_robin,
    vibevoice_output_exists,
)
from tools.pipeline_layout import PipelineArtifacts
from tools.postprocess_stage import stage_postprocess
from tools.qwen36_review_loop import (
    stage_qwen36_review_loop,
    stage_qwen36_review_loop_manifest,
)
from tools.segment_tools import load_segments_from_file, stage_merge, stage_split
from tools.stage_wrappers import stage_dataspeech
from tools.vibevoice_asr import VibeVoiceSession


def _cleanmel_done_path(job_or_output_dir) -> Path:
    output_dir = getattr(job_or_output_dir, "output_dir", job_or_output_dir)
    return Path(output_dir) / ".cleanmel.done"


def _vibevoice_done_path(job_or_output_dir) -> Path:
    output_dir = getattr(job_or_output_dir, "output_dir", job_or_output_dir)
    return Path(output_dir) / ".vibevoice.done"


def _mark_done(path: Path, note: str = "done") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{note}\n", encoding="utf-8")


def _cleanmel_stage_done(job: ManifestJob) -> bool:
    out_wav = job.output_dir / "cleanmel.wav"
    if not cleanmel_output_exists(out_wav):
        return False
    marker = _cleanmel_done_path(job)
    if not marker.exists():
        _mark_done(marker, "done_backfilled")
    return True


def _vibevoice_json_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 2:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, list)


def _vibevoice_stage_done(job: ManifestJob) -> bool:
    out_json = job.output_dir / "vibevoice_segments.json"
    if not _vibevoice_json_valid(out_json):
        return False
    marker = _vibevoice_done_path(job)
    if not marker.exists():
        _mark_done(marker, "done_backfilled")
    return True


def _save_vibevoice_result(
    job: ManifestJob,
    segments: list[dict] | None,
    output_root: Path,
) -> bool:
    if segments is None:
        append_vibevoice_skip_log(output_root, job.audio, "decode_failed")
        print(f"  skip: {job.audio.name} (invalid VibeVoice output)")
        return False
    if not isinstance(segments, list):
        append_vibevoice_skip_log(output_root, job.audio, "invalid_segments_type")
        print(f"  skip: {job.audio.name} (VibeVoice output is not a list)")
        return False
    write_json(segments, job.output_dir / "vibevoice_segments.json")
    _mark_done(_vibevoice_done_path(job))
    return True


def _vibevoice_run_batch(
    session: VibeVoiceSession,
    batch: list[ManifestJob],
    max_new_tokens: int,
    output_root: Path,
    pbar=None,
):
    runnable: list[ManifestJob] = []
    cleanmel_paths: list[str] = []
    for job in batch:
        cleanmel = job.output_dir / "cleanmel.wav"
        if not cleanmel_output_exists(cleanmel):
            append_vibevoice_skip_log(output_root, job.audio, "missing_cleanmel")
            print(f"  skip: {job.audio.name} (missing/invalid cleanmel.wav)")
            if pbar is not None:
                pbar.update(1)
            continue
        runnable.append(job)
        cleanmel_paths.append(str(cleanmel))
    if not cleanmel_paths:
        return
    batch_results = session.transcribe_batch(
        cleanmel_paths, max_new_tokens=max_new_tokens
    )
    for job, segments in zip(runnable, batch_results):
        _save_vibevoice_result(job, segments, output_root)
        if pbar is not None:
            pbar.update(1)


def _cleanmel_worker(
    gpu_id: int,
    jobs_payload: list[tuple[str, str]],
    model: str,
    output_root: str,
    batch_size: int,
    progress_queue=None,
) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cleanmel_root = REPO_ROOT / "tools" / "CleanMel"
    if str(cleanmel_root) not in sys.path:
        sys.path.insert(0, str(cleanmel_root))
    from infer_cleanmel import CleanMelEnhancer  # noqa: E402

    enhancer = CleanMelEnhancer(model, "cuda")
    done = 0

    def on_skip(audio_path: Path, reason: str):
        append_cleanmel_skip_log(Path(output_root), audio_path, reason)

    for audio_path, output_path in jobs_payload:
        out_path = Path(output_path)
        enhancer.enhance_files(
            [(Path(audio_path), out_path)],
            chunk_sec=20.0,
            overlap_sec=5.0,
            batch_size=max(1, batch_size),
            on_skip=on_skip,
            show_progress=False,
        )
        if cleanmel_output_exists(out_path):
            _mark_done(_cleanmel_done_path(out_path.parent))
            done += 1
        if progress_queue is not None:
            progress_queue.put(1)
    return done


def _vibevoice_worker(
    gpu_id: int,
    jobs_payload: list[tuple[str, str, str]],
    model_id: str,
    batch_size: int,
    max_new_tokens: int,
    output_root: str,
    progress_queue=None,
) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    session = VibeVoiceSession(model_id, device_map={"": "cuda:0"})
    done = 0
    try:
        for batch_start in range(0, len(jobs_payload), batch_size):
            batch = jobs_payload[batch_start : batch_start + batch_size]

            runnable = []
            cleanmel_paths = []
            for audio_path, output_dir, _ in batch:
                cleanmel = Path(output_dir) / "cleanmel.wav"
                if not cleanmel_output_exists(cleanmel):
                    append_vibevoice_skip_log(
                        Path(output_root), Path(audio_path), "missing_cleanmel"
                    )
                    if progress_queue is not None:
                        progress_queue.put(1)
                    continue
                runnable.append((audio_path, output_dir))
                cleanmel_paths.append(str(cleanmel))
            if not cleanmel_paths:
                continue

            batch_results = session.transcribe_batch(
                cleanmel_paths, max_new_tokens=max_new_tokens
            )
            for (audio_path, output_dir), segments in zip(runnable, batch_results):
                job = ManifestJob(audio=Path(audio_path), output_dir=Path(output_dir))
                if _save_vibevoice_result(job, segments, Path(output_root)):
                    done += 1
                if progress_queue is not None:
                    progress_queue.put(1)
    finally:
        session.close()
    return done


def _wait_pool_progress(futures, progress_queue, total: int, desc: str):
    with tqdm(total=total, desc=desc) as pbar:
        completed = 0
        while completed < total:
            try:
                increment = progress_queue.get(timeout=1.0)
            except queue.Empty:
                for future in futures:
                    if future.done():
                        future.result()
                continue
            completed += increment
            pbar.update(increment)

        for future in futures:
            future.result()


def run_stage_1(
    jobs: list[ManifestJob],
    model: str,
    device: str,
    batch_size: int,
    workers: int,
    skip_existing: bool,
    output_root: Path,
):
    cleanmel_root = REPO_ROOT / "tools" / "CleanMel"
    if str(cleanmel_root) not in sys.path:
        sys.path.insert(0, str(cleanmel_root))
    from infer_cleanmel import CleanMelEnhancer  # noqa: E402

    cleanmel_jobs = []
    skipped = 0
    for job in jobs:
        job.output_dir.mkdir(parents=True, exist_ok=True)
        out_wav = job.output_dir / "cleanmel.wav"
        if skip_existing and _cleanmel_stage_done(job):
            skipped += 1
            continue
        cleanmel_jobs.append((job.audio, out_wav))
    if not cleanmel_jobs:
        print(f"CleanMel: all {len(jobs)} audios already have cleanmel.wav; skip stage")
        return

    workers = max(1, min(workers, len(cleanmel_jobs)))
    batch_size = max(1, batch_size)
    print(
        "CleanMel data parallel: "
        f"workers={workers}, batch_size={batch_size}, "
        f"pending={len(cleanmel_jobs)}, skipped={skipped}"
    )

    def on_skip(audio_path: Path, reason: str):
        append_cleanmel_skip_log(output_root, audio_path, reason)
        print(f"  skip: {audio_path.name} ({reason})")

    if workers == 1:
        enhancer = CleanMelEnhancer(model, device)
        enhancer.enhance_files(
            cleanmel_jobs,
            chunk_sec=20.0,
            overlap_sec=5.0,
            batch_size=batch_size,
            on_skip=on_skip,
        )
        marked = 0
        for _audio, out_wav in cleanmel_jobs:
            if cleanmel_output_exists(out_wav):
                _mark_done(_cleanmel_done_path(out_wav.parent))
                marked += 1
        print(f"CleanMel marked done: {marked}/{len(cleanmel_jobs)}")
        return

    shards = split_round_robin(
        [
            ManifestJob(audio=audio, output_dir=out.parent)
            for audio, out in cleanmel_jobs
        ],
        workers,
    )
    manager = mp.Manager()
    progress_queue = manager.Queue()
    with ProcessPoolExecutor(
        max_workers=len(shards), mp_context=mp.get_context("spawn")
    ) as executor:
        futures = []
        cleanmel_gpu_offset = int(os.environ.get("CLEANMEL_GPU_OFFSET", "0"))
        cleanmel_workers_per_gpu = int(os.environ.get("CLEANMEL_WORKERS_PER_GPU", "3"))
        for worker_idx, shard in enumerate(shards):
            payload = [
                (str(job.audio), str(job.output_dir / "cleanmel.wav")) for job in shard
            ]
            if "CLEANMEL_GPU_ID" in os.environ:
                gpu_id = int(os.environ["CLEANMEL_GPU_ID"])
            else:
                gpu_id = cleanmel_gpu_offset + worker_idx // cleanmel_workers_per_gpu
            futures.append(
                executor.submit(
                    _cleanmel_worker,
                    gpu_id,
                    payload,
                    model,
                    str(output_root),
                    batch_size,
                    progress_queue,
                )
            )
        _wait_pool_progress(futures, progress_queue, len(cleanmel_jobs), "01_cleanmel")


def run_stage_2(
    jobs: list[ManifestJob],
    model_id: str,
    workers: int,
    batch_size: int,
    max_new_tokens: int,
    skip_existing: bool,
    device_map,
    output_root: Path,
):
    workers = max(1, min(workers, len(jobs)))
    batch_size = max(1, batch_size)
    pending_jobs = [
        job for job in jobs if not (skip_existing and _vibevoice_stage_done(job))
    ]
    skipped = len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(
            f"VibeVoice: all {len(jobs)} audios already marked done; skip stage"
        )
        return

    workers = max(1, min(workers, len(pending_jobs)))
    if workers == 1 and batch_size > 1:
        print(
            "VibeVoice single-worker mode: forcing batch_size=1 "
            "so progress updates after each audio"
        )
        batch_size = 1
    print(
        "VibeVoice data parallel: "
        f"workers={workers}, batch_size={batch_size}, "
        f"max_new_tokens={max_new_tokens}, pending={len(pending_jobs)}, "
        f"skipped={skipped}, device_map={device_map}"
    )

    if workers == 1:
        session = VibeVoiceSession(model_id, device_map=device_map)
        try:
            with tqdm(total=len(pending_jobs), desc="02_vibevoice") as pbar:
                for batch_start in range(0, len(pending_jobs), batch_size):
                    batch = pending_jobs[batch_start : batch_start + batch_size]
                    _vibevoice_run_batch(
                        session, batch, max_new_tokens, output_root, pbar=pbar
                    )
        finally:
            session.close()
        return

    shards = split_round_robin(pending_jobs, workers)
    manager = mp.Manager()
    progress_queue = manager.Queue()
    with ProcessPoolExecutor(
        max_workers=len(shards), mp_context=mp.get_context("spawn")
    ) as executor:
        futures = []
        for worker_idx, shard in enumerate(shards):
            payload = [
                (str(job.audio), str(job.output_dir), str(output_root)) for job in shard
            ]
            futures.append(
                executor.submit(
                    _vibevoice_worker,
                    worker_idx,
                    payload,
                    model_id,
                    batch_size,
                    max_new_tokens,
                    str(output_root),
                    progress_queue,
                )
            )
        _wait_pool_progress(futures, progress_queue, len(pending_jobs), "02_vibevoice")


def _split_one_job(job: ManifestJob, output_root: Path, split_source: str) -> None:
    if split_source == "annotation":
        if not job.json_path:
            skip_job(job, output_root, 3, "missing_json_path")
            return
        segments_path = Path(job.json_path)
        label = "annotation_jsonl"
    else:
        segments_path = job.output_dir / "vibevoice_segments.json"
        label = "vibevoice_segments"

    ok, reason = check_prerequisites([(segments_path, label)])
    if not ok:
        skip_job(job, output_root, 3, reason)
        return
    segments = load_segments_from_file(segments_path)
    if not segments:
        skip_job(job, output_root, 3, f"empty_{label}")
        return

    cleanmel_path = job.output_dir / "cleanmel.wav"
    denoised_audio = str(cleanmel_path) if cleanmel_path.exists() else None
    records = stage_split(
        str(job.audio),
        segments,
        job.output_dir / "segments",
        quiet=True,
        denoised_audio_path=denoised_audio,
    )
    write_jsonl(records, job.output_dir / "segments.jsonl")


def run_stage_3(
    jobs: list[ManifestJob], output_root: Path, split_source: str = "vibevoice"
):
    workers = max(1, int(os.environ.get("SPLIT_WORKERS", max(1, (os.cpu_count() or 4) // 2))))

    if workers == 1 or len(jobs) <= 1:
        for job in tqdm(jobs, desc="03_split"):
            _split_one_job(job, output_root, split_source)
        return

    print(f"Stage 3 split parallel: workers={workers}, jobs={len(jobs)}")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")
    ) as executor:
        list(
            tqdm(
                executor.map(
                    _split_one_job,
                    jobs,
                    repeat(output_root),
                    repeat(split_source),
                    chunksize=1,
                ),
                total=len(jobs),
                desc="03_split",
            )
        )


def _asr_worker(
    gpu_devices: str,
    jobs_payload: list[tuple[str, str, str]],
    model_path: str,
    output_root: str,
    batch_size: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    progress_queue=None,
) -> int:
    from tools.qwen3asr.infer import Qwen3AsrSession
    from tools.qwen3asr.infer import write_jsonl as asr_write_jsonl
    from tools.qwen3omni.replica_pool import deserialize_jobs, set_replica_cuda_devices

    set_replica_cuda_devices(gpu_devices)
    jobs = deserialize_jobs(jobs_payload)
    merged_in, merged_out, key_to_job, pending, _skipped = collect_segments_jsonl(
        jobs,
        Path(output_root),
        stage=4,
        desc="04_qwen3_asr_collect",
    )
    if pending == 0:
        cleanup_temp_files(merged_in, merged_out)
        return 0
    records = read_jsonl(merged_in)
    session = Qwen3AsrSession(
        model_path=model_path,
        batch_size=batch_size,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
    )
    session.transcribe_records(records, desc="04_qwen3_asr")
    asr_write_jsonl(records, merged_out)
    scatter_jsonl_by_job(jobs, merged_out, key_to_job, "segments.jsonl")
    cleanup_temp_files(merged_in, merged_out)
    if progress_queue is not None:
        progress_queue.put(len(jobs))
    return len(jobs)


def run_stage_4(
    jobs: list[ManifestJob],
    model_path: str,
    batch_size: int,
    output_root: Path,
    gpu_memory_utilization: float = 0.3,
    tensor_parallel_size: int = 4,
):
    from tools.qwen3asr.runtime_config import (
        asr_batch_size,
        asr_gpu_memory_utilization,
        asr_replica_layout,
        asr_tensor_parallel_size,
        asr_use_data_parallel,
    )
    from tools.qwen3asr.infer import Qwen3AsrSession
    from tools.qwen3asr.infer import write_jsonl as asr_write_jsonl
    from tools.qwen3omni.replica_pool import run_omni_replica_pool

    batch_size = batch_size or asr_batch_size()
    gpu_memory_utilization = (
        gpu_memory_utilization
        if gpu_memory_utilization > 0
        else asr_gpu_memory_utilization()
    )
    tp_size = tensor_parallel_size or asr_tensor_parallel_size()
    _, replicas, gpu_groups = asr_replica_layout()

    if asr_use_data_parallel() and len(jobs) > 1:
        print(
            f"Stage 4 ASR data parallel: replicas={replicas}, tp={tp_size}, "
            f"batch_size={batch_size}, gpu_groups={gpu_groups}"
        )
        run_omni_replica_pool(
            jobs,
            _asr_worker,
            replica_count=replicas,
            gpu_groups=gpu_groups,
            progress_total=len(jobs),
            desc="04_qwen3_asr",
            worker_kwargs={
                "model_path": model_path,
                "output_root": str(output_root),
                "batch_size": batch_size,
                "gpu_memory_utilization": gpu_memory_utilization,
                "tensor_parallel_size": tp_size,
            },
        )
        return

    merged_in, merged_out, key_to_job, pending, skipped = collect_segments_jsonl(
        jobs,
        output_root,
        stage=4,
        desc="04_qwen3_asr_collect",
    )
    if pending == 0:
        print(f"Stage 4 ASR: no pending segments (skipped={skipped})")
        cleanup_temp_files(merged_in, merged_out)
        return

    records = read_jsonl(merged_in)
    session = Qwen3AsrSession(
        model_path=model_path,
        batch_size=batch_size,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tp_size,
    )
    session.transcribe_records(records, desc="04_qwen3_asr")
    asr_write_jsonl(records, merged_out)
    scatter_jsonl_by_job(jobs, merged_out, key_to_job, "segments.jsonl")
    cleanup_temp_files(merged_in, merged_out)
    print(f"Stage 4 ASR: segments={pending}, skipped={skipped}")


def _dataspeech_done_path(job: ManifestJob) -> Path:
    return job.output_dir / ".dataspeech.done"


def _dataspeech_stage_done(job: ManifestJob) -> bool:
    return _dataspeech_done_path(job).exists()


def _jsonl_has_records(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                json.loads(line)
                return True
    except (OSError, json.JSONDecodeError):
        return False
    return False


def _json_object_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 2:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict)


def _stage7_done_path(job: ManifestJob) -> Path:
    return job.output_dir / ".stage7.done"


def _stage8_done_path(job: ManifestJob) -> Path:
    return job.output_dir / ".stage8.done"


def _stage7_done(job: ManifestJob) -> bool:
    marker = _stage7_done_path(job)
    if marker.exists():
        return True
    if _json_object_valid(job.output_dir / "qwen3omni_global_context.json"):
        _mark_done(marker, "done_backfilled")
        return True
    return False


def _stage8_done(job: ManifestJob) -> bool:
    marker = _stage8_done_path(job)
    if marker.exists():
        return True
    if _json_object_valid(job.output_dir / "qwen36_label_plan.json"):
        _mark_done(marker, "done_backfilled")
        return True
    return False


def _mark_stage7_done(job: ManifestJob) -> None:
    _mark_done(_stage7_done_path(job))


def _mark_stage8_done(job: ManifestJob) -> None:
    _mark_done(_stage8_done_path(job))


def _stage9_done_path(job: ManifestJob) -> Path:
    return job.output_dir / ".stage9.done"


def _stage9_done(job: ManifestJob) -> bool:
    marker = _stage9_done_path(job)
    if marker.exists():
        return True
    if _jsonl_has_records(job.output_dir / "qwen3omni.jsonl"):
        _mark_done(marker, "done_backfilled")
        return True
    return False


def _mark_stage9_done(job: ManifestJob) -> None:
    _mark_done(_stage9_done_path(job))


def _mark_dataspeech_done(jobs: list[ManifestJob]) -> None:
    for job in jobs:
        job.output_dir.mkdir(parents=True, exist_ok=True)
        _dataspeech_done_path(job).write_text("done\n", encoding="utf-8")


def run_stage_5(
    jobs: list[ManifestJob],
    num_workers: int,
    output_root: Path,
    skip_existing: bool = True,
):
    if skip_existing:
        pending_jobs = [job for job in jobs if not _dataspeech_stage_done(job)]
    else:
        pending_jobs = jobs
    skipped_existing = len(jobs) - len(pending_jobs)

    if not pending_jobs:
        print(
            f"dataspeech: all {len(jobs)} audios already marked done; skip stage"
        )
        return

    if skipped_existing:
        print(
            f"dataspeech: skip_existing={skipped_existing}, "
            f"pending_jobs={len(pending_jobs)}"
        )

    merged_in, merged_out, key_to_job, pending, skipped = collect_segments_jsonl(
        pending_jobs,
        output_root,
        stage=5,
        desc="05_dataspeech_collect",
    )

    if pending == 0:
        print("dataspeech: no pending segments; mark pending jobs done")
        _mark_dataspeech_done(pending_jobs)
        cleanup_temp_files(merged_in, merged_out)
        return

    stage_dataspeech(merged_in, merged_out, num_workers=num_workers, use_denoised=True)
    scatter_jsonl_by_job(pending_jobs, merged_out, key_to_job, "dataspeech.jsonl")
    _mark_dataspeech_done(pending_jobs)

    print(
        f"dataspeech: pending_segments={pending}, skipped={skipped}, "
        f"skip_existing_jobs={skipped_existing}"
    )
    cleanup_temp_files(merged_in, merged_out)


def _omni_global_context_worker(
    gpu_devices: str,
    jobs_payload: list[tuple[str, str, str]],
    model_path: str,
    output_root: str,
    progress_queue=None,
) -> int:
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM

    from tools.qwen3omni.global_context import (
        default_global_context,
        generate_global_audio_context_batch,
    )
    from tools.qwen3omni.stage_runtime import shutdown_or_warm_omni
    from tools.qwen3omni.replica_pool import deserialize_jobs, set_replica_cuda_devices
    from tools.qwen3omni.runtime_config import (
        omni_gpu_memory_utilization,
        omni_limit_mm_per_prompt,
        omni_max_num_batched_tokens,
        omni_max_num_seqs,
        omni_tensor_parallel_size,
    )

    set_replica_cuda_devices(gpu_devices)
    jobs = deserialize_jobs(jobs_payload)
    tp_size = omni_tensor_parallel_size()
    gpu_mem = omni_gpu_memory_utilization()
    max_seqs = omni_max_num_seqs()

    runnable: list[ManifestJob] = []
    for job in jobs:
        if not job.audio.exists():
            skip_job(job, Path(output_root), 7, "missing_audio")
            if progress_queue is not None:
                progress_queue.put(1)
            continue
        runnable.append(job)
    if not runnable:
        return 0

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
        limit_mm_per_prompt=omni_limit_mm_per_prompt(),
        max_num_seqs=max_seqs,
        max_num_batched_tokens=omni_max_num_batched_tokens(32768),
        max_model_len=32768,
        seed=1234,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    try:
        audio_paths = [str(job.audio) for job in runnable]
        results = generate_global_audio_context_batch(
            audio_paths,
            model_path=model_path,
            llm=llm,
            processor=processor,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem,
        )
        for job, result in zip(runnable, results):
            write_json(result, job.output_dir / "qwen3omni_global_context.json")
            _mark_stage7_done(job)
            if progress_queue is not None:
                progress_queue.put(1)
    except Exception:
        import traceback
        print(
            f"Stage 7 worker failed for GPU group {gpu_devices}, "
            f"falling back to default context for {len(runnable)} jobs:"
        )
        traceback.print_exc()
        for job in runnable:
            try:
                result = default_global_context(
                    str(job.audio),
                    reason="worker process crashed",
                )
                write_json(result, job.output_dir / "qwen3omni_global_context.json")
                _mark_stage7_done(job)
            except Exception:
                print(f"  Failed to write default context for {job.audio}")
            if progress_queue is not None:
                progress_queue.put(1)
    finally:
        shutdown_or_warm_omni(
            llm, processor, model_path=model_path, tensor_parallel_size=tp_size
        )
    return len(runnable)


def _omni_labeling_worker(
    gpu_devices: str,
    jobs_payload: list[tuple[str, str, str]],
    model_path: str,
    batch_size: int,
    output_root: str,
    progress_queue=None,
) -> int:
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM

    from tools.qwen3omni.infer import run_omni_on_records
    from tools.qwen3omni.stage_runtime import shutdown_or_warm_omni
    from tools.qwen3omni.replica_pool import deserialize_jobs, set_replica_cuda_devices
    from tools.qwen3omni.runtime_config import (
        omni_gpu_memory_utilization,
        omni_host_chunk,
        omni_limit_mm_per_prompt,
        omni_max_num_batched_tokens,
        omni_max_num_seqs,
        omni_tensor_parallel_size,
    )

    set_replica_cuda_devices(gpu_devices)
    jobs = deserialize_jobs(jobs_payload)
    merged_records, dataspeech_by_key, vox_by_key, emotion2vec_by_key, pretrained_sed_by_key, runnable_jobs, pending, _skipped = (
        collect_labeling_segments(
            jobs,
            Path(output_root),
            stage=9,
            desc="09_qwen3omni_collect",
        )
    )
    if not merged_records:
        if progress_queue is not None:
            progress_queue.put(len(jobs))
        return 0

    tp_size = omni_tensor_parallel_size()
    gpu_mem = omni_gpu_memory_utilization()
    max_seqs = omni_max_num_seqs()
    host_chunk = omni_host_chunk()

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
        limit_mm_per_prompt=omni_limit_mm_per_prompt(),
        max_num_seqs=max_seqs,
        max_num_batched_tokens=omni_max_num_batched_tokens(32768),
        max_model_len=32768,
        seed=1234,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    try:
        results = run_omni_on_records(
            merged_records,
            model_path=model_path,
            batch_size=batch_size,
            dataspeech_by_key=dataspeech_by_key,
            vox_by_key=vox_by_key,
            llm=llm,
            processor=processor,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem,
            max_num_seqs=max_seqs,
            host_chunk=host_chunk,
        )
        scatter_omni_results_by_job(results, runnable_jobs)
        for job in runnable_jobs:
            _mark_stage9_done(job)
        if progress_queue is not None:
            progress_queue.put(len(jobs))
    finally:
        shutdown_or_warm_omni(
            llm, processor, model_path=model_path, tensor_parallel_size=tp_size
        )
    print(
        f"  replica {gpu_devices}: jobs={len(runnable_jobs)}, segments={pending}"
    )
    return len(runnable_jobs)


def _run_stage_7_single(
    jobs: list[ManifestJob],
    model_path: str,
    output_root: Path,
) -> None:
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM

    from tools.qwen3omni.global_context import generate_global_audio_context_batch
    from tools.qwen3omni.stage_runtime import shutdown_or_warm_omni
    from tools.qwen3omni.runtime_config import (
        omni_gpu_memory_utilization,
        omni_limit_mm_per_prompt,
        omni_max_num_batched_tokens,
        omni_max_num_seqs,
        omni_tensor_parallel_size,
    )

    runnable: list[ManifestJob] = []
    for job in jobs:
        if not job.audio.exists():
            skip_job(job, output_root, 7, "missing_audio")
            continue
        runnable.append(job)
    if not runnable:
        print("Stage 7: no runnable jobs")
        return

    tp_size = omni_tensor_parallel_size()
    gpu_mem = omni_gpu_memory_utilization()
    max_seqs = omni_max_num_seqs()
    print(
        f"Loading Qwen3-Omni for global context (tp={tp_size}, "
        f"max_num_seqs={max_seqs}, audios={len(runnable)}) ..."
    )
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
        limit_mm_per_prompt=omni_limit_mm_per_prompt(),
        max_num_seqs=max_seqs,
        max_num_batched_tokens=omni_max_num_batched_tokens(32768),
        max_model_len=32768,
        seed=1234,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    try:
        audio_paths = [str(job.audio) for job in runnable]
        results = generate_global_audio_context_batch(
            audio_paths,
            model_path=model_path,
            llm=llm,
            processor=processor,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem,
        )
        for job, result in zip(runnable, results):
            write_json(result, job.output_dir / "qwen3omni_global_context.json")
    finally:
        shutdown_or_warm_omni(
            llm, processor, model_path=model_path, tensor_parallel_size=tp_size
        )


def _run_stage_9_single(
    jobs: list[ManifestJob],
    model_path: str,
    batch_size: int,
    output_root: Path,
) -> None:
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM

    from tools.qwen3omni.infer import run_omni_on_records
    from tools.qwen3omni.stage_runtime import shutdown_or_warm_omni
    from tools.qwen3omni.runtime_config import (
        omni_gpu_memory_utilization,
        omni_host_chunk,
        omni_limit_mm_per_prompt,
        omni_max_num_batched_tokens,
        omni_max_num_seqs,
        omni_tensor_parallel_size,
    )

    merged_records, dataspeech_by_key, vox_by_key, emotion2vec_by_key, pretrained_sed_by_key, runnable_jobs, pending, skipped = (
        collect_labeling_segments(jobs, output_root, stage=9, desc="09_qwen3omni_collect")
    )
    if not merged_records:
        print(f"Stage 9: no pending segments (skipped={skipped})")
        return

    tp_size = omni_tensor_parallel_size()
    gpu_mem = omni_gpu_memory_utilization()
    max_seqs = omni_max_num_seqs()
    host_chunk = omni_host_chunk()
    print(
        f"Loading Qwen3-Omni for segment labeling (tp={tp_size}, "
        f"max_num_seqs={max_seqs}, segments={pending}, jobs={len(runnable_jobs)}) ..."
    )
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
        limit_mm_per_prompt=omni_limit_mm_per_prompt(),
        max_num_seqs=max_seqs,
        max_num_batched_tokens=omni_max_num_batched_tokens(32768),
        max_model_len=32768,
        seed=1234,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    try:
        results = run_omni_on_records(
            merged_records,
            model_path=model_path,
            batch_size=batch_size,
            dataspeech_by_key=dataspeech_by_key,
            vox_by_key=vox_by_key,
            emotion2vec_by_key=emotion2vec_by_key,
            pretrained_sed_by_key=pretrained_sed_by_key,
            llm=llm,
            processor=processor,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem,
            max_num_seqs=max_seqs,
            host_chunk=host_chunk,
        )
        scatter_omni_results_by_job(results, runnable_jobs)
        for job in runnable_jobs:
            _mark_stage9_done(job)
    finally:
        shutdown_or_warm_omni(
            llm, processor, model_path=model_path, tensor_parallel_size=tp_size
        )
    print(f"Stage 9: segments={pending}, jobs={len(runnable_jobs)}, skipped={skipped}")


def run_stage_7(
    jobs: list[ManifestJob],
    model_path: str,
    output_root: Path,
    skip_existing: bool = True,
):
    from tools.qwen3omni.replica_pool import run_omni_replica_pool
    from tools.qwen3omni.runtime_config import omni_replica_layout, omni_use_data_parallel

    if skip_existing:
        pending_jobs = [job for job in jobs if not _stage7_done(job)]
    else:
        pending_jobs = jobs
    skipped_existing = len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(f"Stage 7: all {len(jobs)} audios already marked done; skip stage")
        return
    if skipped_existing:
        print(f"Stage 7: skip_existing={skipped_existing}, pending_jobs={len(pending_jobs)}")
    jobs = pending_jobs

    tp_size, replicas, gpu_groups = omni_replica_layout()
    if omni_use_data_parallel():
        print(
            f"Stage 7 data parallel: replicas={replicas}, tp={tp_size}, "
            f"gpu_groups={gpu_groups}"
        )
        run_omni_replica_pool(
            jobs,
            _omni_global_context_worker,
            replica_count=replicas,
            gpu_groups=gpu_groups,
            progress_total=len(jobs),
            desc="07_global_context",
            worker_kwargs={"model_path": model_path, "output_root": str(output_root)},
        )
        return
    _run_stage_7_single(jobs, model_path, output_root)


def run_stage_8(
    jobs: list[ManifestJob],
    model_path: str,
    base_url: str,
    output_root: Path,
    concurrency: int = 4,
    skip_existing: bool = True,
):
    from tools.prompt_planner import stage_prompt_plan

    if skip_existing:
        pending_jobs = [job for job in jobs if not _stage8_done(job)]
    else:
        pending_jobs = jobs
    skipped_existing = len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(f"Stage 8: all {len(jobs)} audios already marked done; skip stage")
        return
    if skipped_existing:
        print(f"Stage 8: skip_existing={skipped_existing}, pending_jobs={len(pending_jobs)}")

    runnable: list[tuple[ManifestJob, PipelineArtifacts]] = []
    for job in pending_jobs:
        artifacts = PipelineArtifacts.for_output_dir(job.output_dir)
        ok, reason = check_prerequisites(
            [
                (artifacts.segments_jsonl, "segments_jsonl"),
                (artifacts.global_context_json, "global_context_json"),
            ]
        )
        if not ok:
            skip_job(job, output_root, 8, reason)
            continue
        runnable.append((job, artifacts))

    if not runnable:
        print("Stage 8: no runnable jobs")
        return

    concurrency = max(1, int(concurrency))
    print(
        f"Stage 8: submitting {len(runnable)} planning jobs to Qwen3.6 with concurrency={concurrency}"
    )

    def _process_one(item: tuple[ManifestJob, PipelineArtifacts]):
        job, artifacts = item
        stage_prompt_plan(
            audio_path=str(job.audio),
            segments_jsonl=artifacts.segments_jsonl,
            output_json=artifacts.label_plan_json,
            qwen36_model=model_path,
            global_context_json=artifacts.global_context_json,
            dataspeech_jsonl=artifacts.dataspeech_jsonl,
            vox_jsonl=artifacts.vox_jsonl,
            emotion2vec_jsonl=job.output_dir / "emotion2vec.jsonl",
            pretrained_sed_jsonl=job.output_dir / "pretrained_sed.jsonl",
            base_url=base_url,
        )
        _mark_stage8_done(job)
        return job.audio.name

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(_process_one, item): item[0] for item in runnable}
        with tqdm(total=len(futures), desc="08_prompt_plan") as pbar:
            for future in as_completed(futures):
                job = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Stage 8 failed for {job.audio.name}: {exc}"
                    ) from exc
                pbar.update(1)


def run_stage_9(
    jobs: list[ManifestJob],
    model_path: str,
    batch_size: int,
    output_root: Path,
    skip_existing: bool = True,
):
    from tools.qwen3omni.replica_pool import run_omni_replica_pool
    from tools.qwen3omni.runtime_config import omni_replica_layout, omni_use_data_parallel

    if skip_existing:
        pending_jobs = [job for job in jobs if not _stage9_done(job)]
    else:
        pending_jobs = jobs
    skipped_existing = len(jobs) - len(pending_jobs)
    if not pending_jobs:
        print(f"Stage 9: all {len(jobs)} audios already marked done; skip stage")
        return
    if skipped_existing:
        print(f"Stage 9: skip_existing={skipped_existing}, pending_jobs={len(pending_jobs)}")

    jobs = pending_jobs
    tp_size, replicas, gpu_groups = omni_replica_layout()
    if omni_use_data_parallel():
        print(
            f"Stage 9 data parallel: replicas={replicas}, tp={tp_size}, "
            f"gpu_groups={gpu_groups}"
        )
        run_omni_replica_pool(
            jobs,
            _omni_labeling_worker,
            replica_count=replicas,
            gpu_groups=gpu_groups,
            progress_total=len(jobs),
            desc="09_qwen3omni",
            worker_kwargs={
                "model_path": model_path,
                "batch_size": batch_size,
                "output_root": str(output_root),
            },
        )
        return
    _run_stage_9_single(jobs, model_path, batch_size, output_root)


def _merge_one_job(job: ManifestJob, output_root: Path) -> None:
    artifacts = PipelineArtifacts.for_output_dir(job.output_dir)
    ok, reason = check_prerequisites([(artifacts.segments_jsonl, "segments_jsonl")])
    if not ok:
        skip_job(job, output_root, 10, reason)
        return
    stage_merge(
        artifacts.merge_inputs(),
        artifacts.final_json,
        quiet=True,
    )


def run_stage_10(jobs: list[ManifestJob], output_root: Path):
    workers = max(1, int(os.environ.get("MERGE_WORKERS", min(8, len(jobs) or 1))))

    if workers == 1 or len(jobs) <= 1:
        for job in tqdm(jobs, desc="10_merge"):
            _merge_one_job(job, output_root)
        return

    print(f"Stage 10 merge parallel: workers={workers}, jobs={len(jobs)}")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")
    ) as executor:
        list(
            tqdm(
                executor.map(
                    _merge_one_job,
                    jobs,
                    repeat(output_root),
                    chunksize=1,
                ),
                total=len(jobs),
                desc="10_merge",
            )
        )


def run_stages_9_10_11_warm(
    jobs: list[ManifestJob],
    *,
    model_path: str,
    batch_size: int,
    output_root: Path,
    qwen36_model: str,
    qwen_omni_model: str,
    qwen_omni_batch_size: int,
    base_url: str,
    qwen36_vllm_bin: str | None = None,
    qwen36_server_port: int = 8000,
    qwen36_server_log: Path | None = None,
    qwen36_tensor_parallel_size: int = 8,
    qwen36_max_model_len: int = 65536,
    qwen36_gpu_memory_utilization: float = 0.85,
    qwen36_phase_c_gpu_memory_utilization: float | None = 0.65,
    qwen36_review_concurrency: int = 8,
    qwen36_max_num_seqs: int = 64,
    qwen36_start_timeout_s: int = 600,
    final_confirm_review: bool = True,
    stage9_skip_existing: bool = True,
):
    """Run stages 9→10→11 in one process so Omni can stay warm for Phase B."""
    from tools.qwen3omni.warm_cache import omni_keep_warm_between_stages

    if not omni_keep_warm_between_stages():
        run_stage_9(jobs, model_path, batch_size, output_root, stage9_skip_existing)
        run_stage_10(jobs, output_root)
        run_stage_11(
            jobs,
            qwen36_model,
            qwen_omni_model,
            qwen_omni_batch_size,
            base_url,
            output_root,
            qwen36_vllm_bin=qwen36_vllm_bin,
            qwen36_server_port=qwen36_server_port,
            qwen36_server_log=qwen36_server_log,
            qwen36_tensor_parallel_size=qwen36_tensor_parallel_size,
            qwen36_max_model_len=qwen36_max_model_len,
            qwen36_gpu_memory_utilization=qwen36_gpu_memory_utilization,
            qwen36_phase_c_gpu_memory_utilization=qwen36_phase_c_gpu_memory_utilization,
            qwen36_review_concurrency=qwen36_review_concurrency,
            qwen36_max_num_seqs=qwen36_max_num_seqs,
            qwen36_start_timeout_s=qwen36_start_timeout_s,
            final_confirm_review=final_confirm_review,
        )
        return

    print("Stages 9-10-11 warm path: keeping Omni loaded between Stage 9 and Phase B")
    run_stage_9(jobs, model_path, batch_size, output_root, stage9_skip_existing)
    run_stage_10(jobs, output_root)
    run_stage_11(
        jobs,
        qwen36_model,
        qwen_omni_model,
        qwen_omni_batch_size,
        base_url,
        output_root,
        qwen36_vllm_bin=qwen36_vllm_bin,
        qwen36_server_port=qwen36_server_port,
        qwen36_server_log=qwen36_server_log,
        qwen36_tensor_parallel_size=qwen36_tensor_parallel_size,
        qwen36_max_model_len=qwen36_max_model_len,
        qwen36_gpu_memory_utilization=qwen36_gpu_memory_utilization,
        qwen36_phase_c_gpu_memory_utilization=qwen36_phase_c_gpu_memory_utilization,
        qwen36_review_concurrency=qwen36_review_concurrency,
        qwen36_max_num_seqs=qwen36_max_num_seqs,
        qwen36_start_timeout_s=qwen36_start_timeout_s,
        final_confirm_review=final_confirm_review,
    )


def run_stage_11(
    jobs: list[ManifestJob],
    qwen36_model: str,
    qwen_omni_model: str,
    qwen_omni_batch_size: int,
    base_url: str,
    output_root: Path,
    *,
    qwen36_vllm_bin: str | None = None,
    qwen36_server_port: int = 8000,
    qwen36_server_log: Path | None = None,
    qwen36_tensor_parallel_size: int = 8,
    qwen36_max_model_len: int = 65536,
    qwen36_gpu_memory_utilization: float = 0.85,
    qwen36_phase_c_gpu_memory_utilization: float | None = 0.65,
    qwen36_review_concurrency: int = 8,
    qwen36_max_num_seqs: int = 64,
    qwen36_start_timeout_s: int = 600,
    final_confirm_review: bool = True,
):
    """Stage 11 across the whole manifest.

    Builds a single batch of ready-to-review jobs and hands them to the
    manifest-level review loop, which:
      * starts Qwen3.6 once for Phase A (review across all jobs)
      * stops it, starts Qwen3-Omni once for Phase B (relabel across all jobs)
      * stops it, restarts Qwen3.6 once for Phase C (final confirm)

    This avoids the per-job cold-start cost that the legacy interleaved flow
    would otherwise incur on a manifest of N audios.
    """
    manage_qwen36 = bool(qwen36_vllm_bin)
    job_specs: list[dict] = []
    for job in jobs:
        artifacts = PipelineArtifacts.for_output_dir(job.output_dir)
        qwen3omni_jsonl = artifacts.preferred_qwen3omni_jsonl()
        ok, reason = check_prerequisites(
            [
                (artifacts.segments_jsonl, "segments_jsonl"),
                (qwen3omni_jsonl, "qwen3omni_jsonl"),
                (artifacts.final_json, "final_json"),
            ]
        )
        if not ok:
            skip_job(job, output_root, 11, reason)
            continue
        job_specs.append(
            {
                "key": job.output_dir.name,
                "segments_jsonl": artifacts.segments_jsonl,
                "qwen3omni_jsonl": qwen3omni_jsonl,
                "final_json": artifacts.final_json,
                "review_output_json": artifacts.review_json,
                "dataspeech_jsonl": artifacts.dataspeech_jsonl,
                "vox_jsonl": artifacts.vox_jsonl,
                "emotion2vec_jsonl": artifacts.emotion2vec_jsonl,
                "pretrained_sed_jsonl": artifacts.pretrained_sed_jsonl,
                "global_context_json": artifacts.global_context_json,
                "label_plan_json": artifacts.label_plan_json,
            }
        )

    if not job_specs:
        print("  Stage 11: no audios are ready for review; skipping")
        return

    stage_qwen36_review_loop_manifest(
        job_specs,
        model_path=qwen36_model,
        qwen_omni_model=qwen_omni_model,
        qwen_omni_batch_size=qwen_omni_batch_size,
        max_review_rounds=2,
        base_url=base_url,
        manage_qwen36_server=manage_qwen36,
        qwen36_vllm_bin=qwen36_vllm_bin,
        qwen36_server_port=qwen36_server_port,
        qwen36_server_log=qwen36_server_log,
        qwen36_tensor_parallel_size=qwen36_tensor_parallel_size,
        qwen36_max_model_len=qwen36_max_model_len,
        qwen36_gpu_memory_utilization=qwen36_gpu_memory_utilization,
        qwen36_phase_c_gpu_memory_utilization=qwen36_phase_c_gpu_memory_utilization,
        qwen36_review_concurrency=qwen36_review_concurrency,
        qwen36_max_num_seqs=qwen36_max_num_seqs,
        qwen36_start_timeout_s=qwen36_start_timeout_s,
        final_confirm_review=final_confirm_review,
    )


def run_stage_12(
    jobs: list[ManifestJob],
    model_path: str,
    batch_size: int,
    base_url: str,
    output_root: Path,
):
    import os

    audio_concurrency = max(
        1, int(os.environ.get("QWEN36_POSTPROCESS_AUDIO_CONCURRENCY", 64))
    )
    record_concurrency = max(
        1, int(os.environ.get("QWEN36_POSTPROCESS_CONCURRENCY", 64))
    )
    os.environ.setdefault("QWEN36_POSTPROCESS_CONCURRENCY", str(record_concurrency))

    runnable: list[tuple[ManifestJob, PipelineArtifacts]] = []
    skipped_done = 0
    for job in jobs:
        artifacts = PipelineArtifacts.for_output_dir(job.output_dir)
        ok, reason = check_prerequisites([(artifacts.final_json, "final_json")])
        if not ok:
            skip_job(job, output_root, 12, reason)
            continue
        # rerun: skip if output already exists
        if artifacts.postprocessed_json.exists():
            skipped_done += 1
            continue
        runnable.append((job, artifacts))

    if not runnable:
        print(f"Stage 12: all {len(jobs)} audios done (skipped {skipped_done} already postprocessed)")
        return

    print(
        f"Stage 12: {len(runnable)} audios, audio_concurrency={audio_concurrency}, "
        f"record_concurrency={record_concurrency}"
        + (f", rerun_skipped={skipped_done}" if skipped_done else "")
    )

    def _process_one(item: tuple[ManifestJob, PipelineArtifacts]) -> None:
        job, artifacts = item
        stage_postprocess(
            artifacts.final_json,
            artifacts.postprocessed_json,
            model_path,
            batch_size=batch_size,
            stage_label="12",
            base_url=base_url,
        )

    with ThreadPoolExecutor(max_workers=audio_concurrency) as executor:
        futures = {
            executor.submit(_process_one, item): item[0] for item in runnable
        }
        with tqdm(total=len(futures), desc="12_qwen36") as pbar:
            for future in as_completed(futures):
                job = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Stage 12 failed for {job.audio.name}: {exc}"
                    ) from exc
                pbar.update(1)
