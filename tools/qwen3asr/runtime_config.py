"""Qwen3-ASR throughput tuning (env vars, replica layout)."""

from __future__ import annotations

import os

import torch

_VALID_TP = (4, 2, 1)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def asr_batch_size() -> int:
    return max(1, _env_int("QWEN3_ASR_BATCH_SIZE", 64))


def asr_gpu_memory_utilization() -> float:
    return _env_float("ASR_GPU_MEMORY_UTILIZATION", _env_float("QWEN3_ASR_GPU_MEMORY_UTILIZATION", 0.6))


def asr_tensor_parallel_size(device_count: int | None = None) -> int:
    if device_count is None:
        device_count = torch.cuda.device_count()
    explicit = os.environ.get("ASR_TENSOR_PARALLEL_SIZE")
    if explicit not in (None, ""):
        tp = int(explicit)
    elif device_count >= 8:
        tp = 2
    elif device_count >= 4:
        tp = 4
    elif device_count >= 2:
        tp = 2
    else:
        tp = 1
    if tp not in _VALID_TP:
        raise ValueError(f"ASR tensor parallel size must be one of {_VALID_TP}, got {tp}")
    if device_count > 0 and tp > device_count:
        raise ValueError(f"ASR TP {tp} exceeds visible GPU count {device_count}")
    return tp


def asr_replica_layout(device_count: int | None = None) -> tuple[int, int, list[str]]:
    if device_count is None:
        device_count = torch.cuda.device_count()
    if device_count <= 0:
        return 1, 1, ["0"]
    tp = asr_tensor_parallel_size(device_count)
    replicas = max(1, device_count // tp)
    groups = []
    for replica_idx in range(replicas):
        start = replica_idx * tp
        groups.append(",".join(str(i) for i in range(start, start + tp)))
    return tp, replicas, groups


def asr_use_data_parallel(device_count: int | None = None) -> bool:
    if device_count is None:
        device_count = torch.cuda.device_count()
    _, replicas, _ = asr_replica_layout(device_count)
    return replicas > 1
