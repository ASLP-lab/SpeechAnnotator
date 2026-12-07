"""Lightweight record helpers for Qwen3-Omni labeling (no vLLM imports)."""

from __future__ import annotations


def record_global_context(item: dict, global_context: dict | None = None) -> dict | None:
    per_record = item.get("_global_context")
    if isinstance(per_record, dict):
        return per_record
    return global_context


def record_label_plan(item: dict, label_plan: dict | None = None) -> dict | None:
    per_record = item.get("_label_plan")
    if isinstance(per_record, dict):
        return per_record
    return label_plan


def speaker_chain_key(item: dict):
    job_key = item.get("_job_key")
    if job_key is not None:
        return (job_key, item.get("speaker", 0))
    return item.get("speaker", 0)
