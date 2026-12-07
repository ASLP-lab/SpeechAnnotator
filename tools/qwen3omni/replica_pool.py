"""Data-parallel ProcessPool helpers for Qwen3-Omni stages."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.manifest_runtime import ManifestJob, split_round_robin


def _wait_pool_progress(futures, progress_queue, total: int, desc: str):
    from tqdm import tqdm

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


def run_omni_replica_pool(
    jobs: list[ManifestJob],
    worker_fn,
    *,
    replica_count: int,
    gpu_groups: list[str],
    progress_total: int,
    desc: str,
    worker_kwargs: dict | None = None,
) -> None:
    """Run worker_fn across GPU replica processes with round-robin job sharding."""
    if not jobs:
        return

    worker_kwargs = worker_kwargs or {}
    shards = split_round_robin(jobs, min(replica_count, len(jobs)))
    if len(shards) == 1:
        worker_fn(gpu_groups[0], _serialize_jobs(shards[0]), **worker_kwargs)
        return

    manager = mp.Manager()
    progress_queue = manager.Queue()
    with ProcessPoolExecutor(
        max_workers=len(shards), mp_context=mp.get_context("spawn")
    ) as executor:
        futures = []
        for shard_idx, shard in enumerate(shards):
            futures.append(
                executor.submit(
                    worker_fn,
                    gpu_groups[shard_idx],
                    _serialize_jobs(shard),
                    progress_queue=progress_queue,
                    **worker_kwargs,
                )
            )
        _wait_pool_progress(futures, progress_queue, progress_total, desc)


def _serialize_jobs(jobs: list[ManifestJob]) -> list[tuple[str, str, str]]:
    return [(str(job.audio), str(job.output_dir), job.json_path) for job in jobs]


def deserialize_jobs(payload: list[tuple[str, str, str]]) -> list[ManifestJob]:
    return [
        ManifestJob(audio=Path(audio), output_dir=Path(output_dir), json_path=json_path)
        for audio, output_dir, json_path in payload
    ]


def set_replica_cuda_devices(gpu_devices: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_devices
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
