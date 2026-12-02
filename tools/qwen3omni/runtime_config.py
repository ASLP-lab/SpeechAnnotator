"""Qwen3-Omni throughput tuning (env vars, replica layout)."""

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


def omni_max_num_seqs() -> int:
    return max(1, _env_int("OMNI_MAX_NUM_SEQS", 128))


def omni_max_num_batched_tokens(max_model_len: int = 32768) -> int:
    return max(1, _env_int("OMNI_MAX_NUM_BATCHED_TOKENS", max_model_len))


def omni_limit_mm_per_prompt() -> dict:
    return {"image": 0, "video": 0, "audio": 1}


def omni_gpu_memory_utilization() -> float:
    return _env_float("OMNI_GPU_MEMORY_UTILIZATION", 0.9)


def omni_host_chunk() -> int:
    return max(1, _env_int("OMNI_HOST_CHUNK", 2048))


def omni_global_context_batch_size() -> int:
    return max(1, _env_int("OMNI_GLOBAL_CONTEXT_BATCH", 8))


def omni_input_workers() -> int:
    return max(1, _env_int("OMNI_INPUT_WORKERS", 8))


def phase_b_replicas_enabled() -> bool:
    return os.environ.get("PHASE_B_REPLICAS", "0").lower() in ("1", "true", "yes")


def omni_merge_fields_enabled() -> bool:
    return os.environ.get("OMNI_MERGE_FIELDS", "0").lower() in ("1", "true", "yes")


def omni_enable_thinking() -> bool:
    """默认关闭思考 (False); OMNI_ENABLE_THINKING=1 恢复。

    Qwen3-Omni 的 <think> 会大段复述提示词(单字段 2300-2800 tokens),
    思考模式下 max_tokens 不足时输出被截断在 think 块内,
    normalize 后全部落成 DEFAULT_VALUES + missing_field
    (实测 92% 输出报废, 且思考模式会把清晰的男声自我怀疑成"未知")。
    关闭思考 = chat_template 注入闭合的 <think></think>,
    模型直接输出 JSON(实测 ~16 字符/0.5s, 标签与 GT 一致)。
    """
    return os.environ.get("OMNI_ENABLE_THINKING", "0").lower() in (
        "1", "true", "yes", "on"
    )


def omni_moe_backend() -> str:
    # Blackwell (sm_120): flashinfer's prebuilt MoE runners (flashinfer_cutlass /
    # flashinfer_trtllm) have no sm_120 cubins ("no kernel image is available"),
    # and flashinfer_b12x only supports quantized MoE. Triton fused MoE is JIT'd
    # at runtime and works on any arch. Override with OMNI_MOE_BACKEND.
    return os.environ.get("OMNI_MOE_BACKEND", "triton")


def validate_tensor_parallel_size(tp: int, device_count: int | None = None) -> int:
    if tp not in _VALID_TP:
        raise ValueError(f"OMNI tensor parallel size must be one of {_VALID_TP}, got {tp}")
    if device_count is None:
        device_count = torch.cuda.device_count()
    if device_count > 0 and tp > device_count:
        raise ValueError(
            f"OMNI tensor parallel size {tp} exceeds visible GPU count {device_count}"
        )
    return tp


def omni_tensor_parallel_size(device_count: int | None = None) -> int:
    """Pick TP for one Omni replica. Default TP=2 on 8 GPUs for more replicas."""
    if device_count is None:
        device_count = torch.cuda.device_count()
    explicit = os.environ.get("OMNI_TENSOR_PARALLEL_SIZE")
    if explicit not in (None, ""):
        return validate_tensor_parallel_size(int(explicit), device_count)
    if device_count >= 8:
        return 2
    if device_count >= 4:
        return 4
    if device_count >= 2:
        return 2
    return 1


def omni_replica_layout(device_count: int | None = None) -> tuple[int, int, list[str]]:
    """Return (tp_size, replica_count, cuda_visible_devices_per_replica)."""
    if device_count is None:
        device_count = torch.cuda.device_count()
    if device_count <= 0:
        return 1, 1, ["0"]

    tp = omni_tensor_parallel_size(device_count)
    replicas = max(1, device_count // tp)
    groups: list[str] = []
    for replica_idx in range(replicas):
        start = replica_idx * tp
        devices = ",".join(str(gpu_id) for gpu_id in range(start, start + tp))
        groups.append(devices)
    return tp, replicas, groups


def omni_use_data_parallel(device_count: int | None = None) -> bool:
    if device_count is None:
        device_count = torch.cuda.device_count()
    _, replicas, _ = omni_replica_layout(device_count)
    return replicas > 1
