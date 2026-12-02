#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT="$repo_root"
if [[ -f "${PIPELINE_CONFIG:-${repo_root}/configs/local.env}" ]]; then
    set -a
    source "${PIPELINE_CONFIG:-${repo_root}/configs/local.env}"
    set +a
fi
source "${repo_root}/scripts/runtime_env.sh"
# Keep the caller's cwd so relative CLI paths retain their ordinary meaning.
exec "${DATA_PYTHON:-python3}" "${repo_root}/eval/Eval_pipeline/eval_transcript.py" \
    --qwen-hidden-model-path "${QWEN36_MODEL:-${MODEL_ROOT:-${repo_root}/models}/Qwen3.6-27B}" \
    --qwen-device cuda --qwen-device-map "${QWEN_DEVICE_MAP:-auto}" \
    --torch-dtype bfloat16 --qwen-batch-size "${QWEN_BATCH_SIZE:-256}" --max-length 512 "$@"
