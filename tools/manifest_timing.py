"""Per-stage timing logs for manifest batch runs (compare before/after optimizations)."""

from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timing_jsonl_path(output_root: Path) -> Path:
    return output_root / "manifest_stage_timings.jsonl"


def timing_summary_path(output_root: Path) -> Path:
    return output_root / "manifest_stage_timings_latest.json"


def _run_id() -> str:
    explicit = os.environ.get("MANIFEST_TIMING_RUN_ID", "").strip()
    if explicit:
        return explicit
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _collect_env_snapshot() -> dict[str, str]:
    keys = (
        "EVAL_MODE",
        "OMNI_TENSOR_PARALLEL_SIZE",
        "OMNI_MAX_NUM_SEQS",
        "OMNI_GPU_MEMORY_UTILIZATION",
        "OMNI_HOST_CHUNK",
        "OMNI_INPUT_WORKERS",
        "OMNI_FUSED_9_10_11",
        "OMNI_KEEP_WARM_BETWEEN_STAGES",
        "PHASE_B_REPLICAS",
        "QWEN3_ASR_BATCH_SIZE",
        "ASR_TENSOR_PARALLEL_SIZE",
        "QWEN36_PLAN_CONCURRENCY",
        "QWEN36_POSTPROCESS_CONCURRENCY",
        "SPLIT_WORKERS",
        "MERGE_WORKERS",
    )
    return {key: os.environ[key] for key in keys if os.environ.get(key)}


def record_stage_timing(
    *,
    output_root: Path,
    stage: int,
    elapsed_sec: float,
    manifest: Path,
    audio_count: int,
    status: str = "ok",
    note: str = "",
    includes_stages: list[int] | None = None,
    extra: dict | None = None,
) -> dict:
    """Append one stage record to manifest_stage_timings.jsonl."""
    output_root.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": _run_id(),
        "recorded_at": _utc_now_iso(),
        "hostname": socket.gethostname(),
        "manifest": str(manifest),
        "output_root": str(output_root),
        "audio_count": audio_count,
        "stage": stage,
        "elapsed_sec": round(elapsed_sec, 3),
        "status": status,
        "env": _collect_env_snapshot(),
    }
    if note:
        record["note"] = note
    if includes_stages:
        record["includes_stages"] = includes_stages
    if extra:
        record["extra"] = extra

    line = json.dumps(record, ensure_ascii=False)
    with open(timing_jsonl_path(output_root), "a", encoding="utf-8") as fout:
        fout.write(line + "\n")
    _refresh_latest_summary(output_root)
    return record


def _refresh_latest_summary(output_root: Path) -> None:
    """Rewrite latest-run summary grouped by run_id (for quick diff)."""
    path = timing_jsonl_path(output_root)
    if not path.exists():
        return
    by_run: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        run_id = rec["run_id"]
        entry = by_run.setdefault(
            run_id,
            {
                "run_id": run_id,
                "manifest": rec.get("manifest"),
                "output_root": rec.get("output_root"),
                "audio_count": rec.get("audio_count"),
                "hostname": rec.get("hostname"),
                "env": rec.get("env", {}),
                "stages": {},
                "total_elapsed_sec": 0.0,
            },
        )
        stage_key = str(rec["stage"])
        entry["stages"][stage_key] = {
            "elapsed_sec": rec["elapsed_sec"],
            "status": rec.get("status", "ok"),
            "recorded_at": rec.get("recorded_at"),
            "note": rec.get("note", ""),
            "includes_stages": rec.get("includes_stages"),
        }
        if rec.get("status") == "ok":
            entry["total_elapsed_sec"] += rec["elapsed_sec"]

    runs = sorted(by_run.values(), key=lambda x: x["run_id"])
    timing_summary_path(output_root).write_text(
        json.dumps({"runs": runs}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class StageTimer:
    """Context manager for timing one manifest stage."""

    def __init__(
        self,
        *,
        output_root: Path,
        stage: int,
        manifest: Path,
        audio_count: int,
        note: str = "",
        includes_stages: list[int] | None = None,
    ):
        self.output_root = output_root
        self.stage = stage
        self.manifest = manifest
        self.audio_count = audio_count
        self.note = note
        self.includes_stages = includes_stages
        self._t0 = 0.0
        self.elapsed_sec = 0.0
        self.record: dict | None = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed_sec = time.perf_counter() - self._t0
        status = "failed" if exc_type is not None else "ok"
        self.record = record_stage_timing(
            output_root=self.output_root,
            stage=self.stage,
            elapsed_sec=self.elapsed_sec,
            manifest=self.manifest,
            audio_count=self.audio_count,
            status=status,
            note=self.note,
            includes_stages=self.includes_stages,
        )
        mins, secs = divmod(self.elapsed_sec, 60)
        label = f"stage {self.stage}"
        if self.includes_stages:
            label += f" (includes {self.includes_stages})"
        print(
            f"TIMING {label}: {int(mins)}m {secs:.1f}s ({self.elapsed_sec:.1f}s total)"
        )
        return False
