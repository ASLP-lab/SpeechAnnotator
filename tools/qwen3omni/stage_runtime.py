"""Shared shutdown / warm-cache helper for Omni stages."""

from __future__ import annotations

from tools.qwen3omni.infer import shutdown_omni_runtime
from tools.qwen3omni.warm_cache import omni_keep_warm_between_stages, store_warm_engine


def shutdown_or_warm_omni(llm, processor, *, model_path: str, tensor_parallel_size: int) -> None:
    if omni_keep_warm_between_stages():
        store_warm_engine(
            llm,
            processor,
            model_path=model_path,
            tensor_parallel_size=tensor_parallel_size,
        )
        return
    shutdown_omni_runtime(llm, processor)
