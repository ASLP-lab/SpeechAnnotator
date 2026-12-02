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
exec "${DATA_PYTHON:-python3}" "${repo_root}/tools/run_pipeline.py" "$@"
