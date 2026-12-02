# Sourced after configs/local.env. Locate the separate CUDA 13 runtime shipped
# by the recorded Omni environment; retain the caller's other library paths.
export PYTHONNOUSERSITE=1
if [[ -n "${OMNI_PYTHON:-}" ]]; then
    omni_env="$(cd "$(dirname "$OMNI_PYTHON")/.." 2>/dev/null && pwd)" || omni_env=""
    if [[ -n "$omni_env" ]]; then
        export PATH="${omni_env}/bin:${PATH}"
        for runtime_dir in "${omni_env}"/lib/python*/site-packages/nvidia/cu13/lib; do
            if [[ -d "$runtime_dir" ]]; then
                export LD_LIBRARY_PATH="${runtime_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
                break
            fi
        done
    fi
fi
