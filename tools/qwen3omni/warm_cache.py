"""In-process warm Qwen3-Omni engine cache (same Python process only)."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

_lock = threading.Lock()
_cache: dict[str, "WarmOmniEngine"] = {}


@dataclass
class WarmOmniEngine:
    llm: object
    processor: object
    model_path: str
    tensor_parallel_size: int


def omni_keep_warm_between_stages() -> bool:
    return os.environ.get("OMNI_KEEP_WARM_BETWEEN_STAGES", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def _cache_key(model_path: str, tp_size: int) -> str:
    return f"{model_path}|tp={tp_size}"


def store_warm_engine(
    llm,
    processor,
    *,
    model_path: str,
    tensor_parallel_size: int,
) -> None:
    if not omni_keep_warm_between_stages():
        return
    key = _cache_key(model_path, tensor_parallel_size)
    with _lock:
        _cache[key] = WarmOmniEngine(
            llm=llm,
            processor=processor,
            model_path=model_path,
            tensor_parallel_size=tensor_parallel_size,
        )
    print(f"  Omni warm cache: stored engine ({key})")


def take_warm_engine(*, model_path: str, tensor_parallel_size: int):
    if not omni_keep_warm_between_stages():
        return None, None
    key = _cache_key(model_path, tensor_parallel_size)
    with _lock:
        entry = _cache.pop(key, None)
    if entry is None:
        return None, None
    print(f"  Omni warm cache: reusing engine ({key})")
    return entry.llm, entry.processor


def clear_warm_cache() -> None:
    with _lock:
        _cache.clear()
