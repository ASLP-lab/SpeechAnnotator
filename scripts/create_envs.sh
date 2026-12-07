#!/usr/bin/env bash
# Reference installation recipe. Run on a Linux host with NVIDIA drivers,
# conda, a CUDA toolkit (nvcc), and a C++ compiler already installed.
set -euo pipefail
export PYTHONNOUSERSITE=1
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_root="${ENV_ROOT:-${repo_root}/.venvs}"
command -v conda >/dev/null
for name in data frontend emotion sed omni; do
    version=3.12
    [[ "$name" != data && "$name" != emotion ]] || version=3.10
    if [[ -e "${env_root}/${name}" ]]; then
        echo "Refusing to overwrite an existing environment: ${env_root}/${name}" >&2
        exit 1
    fi
done
for name in data frontend emotion sed omni; do
    version=3.12
    [[ "$name" != data && "$name" != emotion ]] || version=3.10
    conda create --yes --prefix "${env_root}/${name}" "python=${version}" pip
    py="${env_root}/${name}/bin/python"
    if [[ "$name" != data ]]; then
        torch_packages=(torch==2.11.0 torchaudio==2.11.0)
        [[ "$name" != omni ]] || torch_packages+=(torchvision==0.26.0)
        "$py" -m pip install "${torch_packages[@]}" --index-url https://download.pytorch.org/whl/cu128
    fi
    "$py" -m pip install -r "${repo_root}/requirements/${name}.txt"
    if [[ "$name" = omni ]]; then
        "$py" -m pip install nvidia-cuda-runtime==13.0.48
        "$py" "${repo_root}/scripts/patch_vllm_timeouts.py" --apply
    fi
    "$py" -m pip check
done
