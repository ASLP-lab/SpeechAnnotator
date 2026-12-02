#!/usr/bin/env python3
"""
Run one pipeline stage across a manifest with models loaded once per stage.

Used by bin/run_manifest.sh instead of invoking run_pipeline.sh per audio.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.common import (  # noqa: E402
    DEFAULT_CLEANMEL_MODEL,
    DEFAULT_QWEN3_ASR_MODEL,
    DEFAULT_QWEN36_MODEL,
    DEFAULT_QWEN_OMNI_MODEL,
    DEFAULT_VIBEVOICE_MODEL,
)
from tools.manifest_runtime import load_jobs  # noqa: E402
from tools.manifest_timing import StageTimer  # noqa: E402
from tools.manifest_stages import (  # noqa: E402
    run_stage_1,
    run_stage_2,
    run_stage_3,
    run_stage_4,
    run_stage_5,
    run_stage_7,
    run_stage_8,
    run_stage_9,
    run_stage_10,
    run_stage_11,
    run_stage_12,
    run_stages_9_10_11_warm,
)




def _run_stage_9_or_fused(jobs, args):
    if os.environ.get("OMNI_FUSED_9_10_11", "").lower() in ("1", "true", "yes"):
        run_stages_9_10_11_warm(
            jobs,
            model_path=args.qwen_omni_model,
            batch_size=args.qwen_omni_batch_size,
            output_root=Path(args.output_root),
            qwen36_model=args.qwen36_model,
            qwen_omni_model=args.qwen_omni_model,
            qwen_omni_batch_size=args.qwen_omni_batch_size,
            base_url=args.base_url,
            qwen36_vllm_bin=args.qwen36_vllm_bin,
            qwen36_server_port=args.qwen36_server_port,
            qwen36_server_log=Path(args.qwen36_server_log)
            if args.qwen36_server_log
            else None,
            qwen36_tensor_parallel_size=args.qwen36_tensor_parallel_size,
            qwen36_max_model_len=args.qwen36_max_model_len,
            qwen36_gpu_memory_utilization=args.qwen36_gpu_memory_utilization,
            qwen36_phase_c_gpu_memory_utilization=args.qwen36_phase_c_gpu_memory_utilization,
            qwen36_review_concurrency=args.qwen36_review_concurrency,
            qwen36_max_num_seqs=args.qwen36_max_num_seqs,
            qwen36_start_timeout_s=args.qwen36_start_timeout_s,
            final_confirm_review=not args.skip_phase_c,
            stage9_skip_existing=bool(args.stage9_skip_existing),
        )
        return
    run_stage_9(
        jobs,
        args.qwen_omni_model,
        args.qwen_omni_batch_size,
        Path(args.output_root),
        bool(args.stage9_skip_existing),
    )


STAGE_RUNNERS = {
    1: lambda jobs, args: run_stage_1(
        jobs,
        args.cleanmel_model,
        args.device,
        args.cleanmel_batch_size,
        args.cleanmel_workers,
        bool(args.cleanmel_skip_existing),
        Path(args.output_root),
    ),
    2: lambda jobs, args: run_stage_2(
        jobs,
        args.vibevoice_model,
        args.vibevoice_workers,
        args.vibevoice_batch_size,
        args.vibevoice_max_new_tokens,
        bool(args.vibevoice_skip_existing),
        args.vibevoice_device_map,
        Path(args.output_root),
    ),
    3: lambda jobs, args: run_stage_3(jobs, Path(args.output_root), args.split_source),
    4: lambda jobs, args: run_stage_4(
        jobs,
        args.qwen3_asr_model,
        args.qwen3_asr_batch_size,
        Path(args.output_root),
        args.qwen3_asr_gpu_memory_utilization,
        args.qwen3_asr_tensor_parallel_size,
    ),
    5: lambda jobs, args: run_stage_5(
        jobs,
        args.dataspeech_workers,
        Path(args.output_root),
        bool(args.dataspeech_skip_existing),
    ),
    7: lambda jobs, args: run_stage_7(
        jobs,
        args.qwen_omni_model,
        Path(args.output_root),
        bool(args.stage7_skip_existing),
    ),
    8: lambda jobs, args: run_stage_8(
        jobs,
        args.qwen36_model,
        args.base_url,
        Path(args.output_root),
        args.qwen36_plan_concurrency,
        bool(args.stage8_skip_existing),
    ),
    9: _run_stage_9_or_fused,
    10: lambda jobs, args: run_stage_10(jobs, Path(args.output_root)),
    11: lambda jobs, args: run_stage_11(
        jobs,
        args.qwen36_model,
        args.qwen_omni_model,
        args.qwen_omni_batch_size,
        args.base_url,
        Path(args.output_root),
        qwen36_vllm_bin=args.qwen36_vllm_bin,
        qwen36_server_port=args.qwen36_server_port,
        qwen36_server_log=Path(args.qwen36_server_log)
        if args.qwen36_server_log
        else None,
        qwen36_tensor_parallel_size=args.qwen36_tensor_parallel_size,
        qwen36_max_model_len=args.qwen36_max_model_len,
        qwen36_gpu_memory_utilization=args.qwen36_gpu_memory_utilization,
        qwen36_phase_c_gpu_memory_utilization=args.qwen36_phase_c_gpu_memory_utilization,
        qwen36_review_concurrency=args.qwen36_review_concurrency,
        qwen36_max_num_seqs=args.qwen36_max_num_seqs,
        qwen36_start_timeout_s=args.qwen36_start_timeout_s,
        final_confirm_review=not args.skip_phase_c,
    ),
    12: lambda jobs, args: run_stage_12(
        jobs,
        args.qwen36_model,
        args.postprocess_batch_size,
        args.base_url,
        Path(args.output_root),
    ),
}


def main():
    # Allow managed Stage 11 services to clean up when the launcher is stopped.
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(
        description="Run one pipeline stage for an entire manifest"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    parser.add_argument("--cleanmel-model", default=DEFAULT_CLEANMEL_MODEL)
    parser.add_argument(
        "--cleanmel-batch-size",
        type=int,
        default=int(os.environ.get("CLEANMEL_BATCH_SIZE", "1")),
    )
    parser.add_argument(
        "--cleanmel-workers",
        type=int,
        default=int(os.environ.get("CLEANMEL_WORKERS", "8")),
    )
    parser.add_argument(
        "--cleanmel-skip-existing",
        type=int,
        default=int(os.environ.get("CLEANMEL_SKIP_EXISTING", "1")),
    )
    parser.add_argument("--vibevoice-model", default=DEFAULT_VIBEVOICE_MODEL)
    parser.add_argument(
        "--vibevoice-workers",
        type=int,
        default=int(os.environ.get("VIBEVOICE_WORKERS", "8")),
    )
    parser.add_argument(
        "--vibevoice-batch-size",
        type=int,
        default=int(os.environ.get("VIBEVOICE_BATCH_SIZE", "1")),
    )
    parser.add_argument(
        "--vibevoice-max-new-tokens",
        type=int,
        default=int(os.environ.get("VIBEVOICE_MAX_NEW_TOKENS", "8192")),
    )
    parser.add_argument(
        "--vibevoice-skip-existing",
        type=int,
        default=int(os.environ.get("VIBEVOICE_SKIP_EXISTING", "1")),
    )
    parser.add_argument(
        "--vibevoice-device-map", default=os.environ.get("VIBEVOICE_DEVICE_MAP", "auto")
    )
    parser.add_argument(
        "--split-source",
        choices=("vibevoice", "annotation"),
        default=os.environ.get("SPLIT_SOURCE", "vibevoice"),
        help="Stage 3 timestamp source: vibevoice_segments.json or manifest new_json_path",
    )
    parser.add_argument("--qwen3-asr-model", default=DEFAULT_QWEN3_ASR_MODEL)
    parser.add_argument(
        "--qwen3-asr-batch-size",
        type=int,
        default=int(os.environ.get("QWEN3_ASR_BATCH_SIZE", "64")),
    )
    parser.add_argument(
        "--qwen3-asr-gpu-memory-utilization",
        type=float,
        default=float(
            os.environ.get(
                "ASR_GPU_MEMORY_UTILIZATION",
                os.environ.get("QWEN3_ASR_GPU_MEMORY_UTILIZATION", "0.6"),
            )
        ),
    )
    parser.add_argument(
        "--qwen3-asr-tensor-parallel-size",
        type=int,
        default=int(os.environ.get("ASR_TENSOR_PARALLEL_SIZE", "0")),
    )
    parser.add_argument(
        "--dataspeech-workers",
        type=int,
        default=int(os.environ.get("DATASPEECH_WORKERS", "32")),
    )
    parser.add_argument(
        "--dataspeech-skip-existing",
        type=int,
        default=int(os.environ.get("DATASPEECH_SKIP_EXISTING", "1")),
        help="Skip jobs with .dataspeech.done marker. Set 0 to force recompute.",
    )
    parser.add_argument("--qwen-omni-model", default=DEFAULT_QWEN_OMNI_MODEL)
    parser.add_argument("--qwen-omni-batch-size", type=int, default=16)
    parser.add_argument(
        "--qwen-omni-tensor-parallel-size",
        type=int,
        default=int(os.environ.get("OMNI_TENSOR_PARALLEL_SIZE", "0")),
        help="Tensor parallel size per Omni replica; 0 picks TP=2 on 8 GPUs",
    )
    parser.add_argument(
        "--qwen-omni-max-num-seqs",
        type=int,
        default=int(os.environ.get("OMNI_MAX_NUM_SEQS", "128")),
    )
    parser.add_argument(
        "--qwen-omni-gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("OMNI_GPU_MEMORY_UTILIZATION", "0.9")),
    )
    parser.add_argument(
        "--qwen-omni-host-chunk",
        type=int,
        default=int(os.environ.get("OMNI_HOST_CHUNK", "2048")),
    )
    parser.add_argument(
        "--qwen-omni-merge-fields",
        action="store_true",
        default=os.environ.get("OMNI_MERGE_FIELDS", "").lower() in ("1", "true", "yes"),
        help="Merge 15 single-field Omni passes into ~4 multi-key prompts",
    )
    parser.add_argument(
        "--stage7-skip-existing",
        type=int,
        default=int(os.environ.get("STAGE7_SKIP_EXISTING", "1")),
        help="Skip jobs with .stage7.done marker or existing valid qwen3omni_global_context.json. Set 0 to force recompute.",
    )
    parser.add_argument(
        "--stage8-skip-existing",
        type=int,
        default=int(os.environ.get("STAGE8_SKIP_EXISTING", "1")),
        help="Skip jobs with .stage8.done marker or existing valid qwen36_label_plan.json. Set 0 to force recompute.",
    )
    parser.add_argument(
        "--stage9-skip-existing",
        type=int,
        default=int(os.environ.get("STAGE9_SKIP_EXISTING", "1")),
        help="Skip jobs with .stage9.done marker or existing valid qwen3omni.jsonl. Set 0 to force recompute.",
    )
    parser.add_argument("--qwen36-model", default=DEFAULT_QWEN36_MODEL)
    parser.add_argument(
        "--qwen36-plan-concurrency",
        type=int,
        default=int(os.environ.get("QWEN36_PLAN_CONCURRENCY", "64")),
    )
    parser.add_argument(
        "--qwen36-vllm-bin",
        default=os.environ.get("QWEN36_VLLM_BIN"),
        help=(
            "Path to vllm CLI binary. When provided for stage 11, the review "
            "loop manages the Qwen3.6 vLLM server lifecycle itself, stopping "
            "it before Qwen3-Omni relabel and restarting it for confirmation."
        ),
    )
    parser.add_argument(
        "--qwen36-server-port",
        type=int,
        default=int(os.environ.get("QWEN36_SERVER_PORT", "8000")),
    )
    parser.add_argument(
        "--qwen36-server-log",
        default=os.environ.get("QWEN36_SERVER_LOG"),
    )
    parser.add_argument(
        "--qwen36-tensor-parallel-size",
        type=int,
        default=int(os.environ.get("QWEN36_TENSOR_PARALLEL_SIZE", "8")),
    )
    parser.add_argument(
        "--qwen36-max-model-len",
        type=int,
        default=int(os.environ.get("QWEN36_MAX_MODEL_LEN", "65536")),
    )
    parser.add_argument(
        "--qwen36-gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("QWEN36_GPU_MEMORY_UTILIZATION", "0.85")),
    )
    parser.add_argument(
        "--qwen36-phase-c-gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("QWEN36_PHASE_C_GPU_MEMORY_UTILIZATION", "0.65")),
        help=(
            "GPU memory utilization for the Phase C (final confirm) Qwen3.6 "
            "restart. Defaults to 0.65 because by Phase C other GPU jobs may "
            "have grown their footprint relative to Phase A."
        ),
    )
    parser.add_argument(
        "--skip-phase-c",
        action="store_true",
        default=os.environ.get("QWEN36_SKIP_PHASE_C", "").lower()
        in ("1", "true", "yes"),
        help=(
            "Skip the Phase C final confirm review entirely. Useful when GPU "
            "contention makes a second Qwen3.6 cold start unreliable."
        ),
    )
    parser.add_argument(
        "--qwen36-review-concurrency",
        type=int,
        default=int(os.environ.get("QWEN36_REVIEW_CONCURRENCY", "16")),
        help=(
            "Concurrent Qwen3.6 review requests for Stage 11 Phase A / Phase C. "
            "Defaults to 8. vLLM can only batch across requests that arrive in "
            "parallel, so raising this is the main way to unlock dynamic batching."
        ),
    )
    parser.add_argument(
        "--qwen36-max-num-seqs",
        type=int,
        default=int(os.environ.get("QWEN36_MAX_NUM_SEQS", "64")),
    )
    parser.add_argument(
        "--qwen36-start-timeout-s",
        type=int,
        default=int(os.environ.get("QWEN36_START_TIMEOUT_S", "600")),
    )
    parser.add_argument(
        "--postprocess-batch-size",
        type=int,
        default=int(os.environ.get("POSTPROCESS_BATCH_SIZE", "8")),
    )
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage in (7, 9, 11):
        from tools.model_contracts import validate_omni_instruct
        validate_omni_instruct(args.qwen_omni_model)

    if args.qwen_omni_tensor_parallel_size > 0:
        os.environ["OMNI_TENSOR_PARALLEL_SIZE"] = str(args.qwen_omni_tensor_parallel_size)
    os.environ["OMNI_MAX_NUM_SEQS"] = str(args.qwen_omni_max_num_seqs)
    os.environ["OMNI_GPU_MEMORY_UTILIZATION"] = str(args.qwen_omni_gpu_memory_utilization)
    os.environ["OMNI_HOST_CHUNK"] = str(args.qwen_omni_host_chunk)
    if args.qwen3_asr_tensor_parallel_size > 0:
        os.environ["ASR_TENSOR_PARALLEL_SIZE"] = str(args.qwen3_asr_tensor_parallel_size)
    if args.qwen_omni_merge_fields:
        os.environ["OMNI_MERGE_FIELDS"] = "1"

    manifest = Path(args.manifest)
    output_root = Path(args.output_root)
    jobs = load_jobs(manifest, output_root)
    if not jobs:
        raise SystemExit(f"manifest is empty: {manifest}")

    print(f"manifest_batch stage {args.stage}: {len(jobs)} audios")

    note = ""
    includes_stages = None
    if args.stage == 9 and os.environ.get("OMNI_FUSED_9_10_11", "").lower() in (
        "1",
        "true",
        "yes",
    ):
        note = "fused stages 9+10+11"
        includes_stages = [9, 10, 11]

    with StageTimer(
        output_root=output_root,
        stage=args.stage,
        manifest=manifest,
        audio_count=len(jobs),
        note=note,
        includes_stages=includes_stages,
    ):
        STAGE_RUNNERS[args.stage](jobs, args)

    print(f"stage {args.stage} done ({len(jobs)} audios)")
    print(f"timing log: {output_root / 'manifest_stage_timings.jsonl'}")


if __name__ == "__main__":
    main()
