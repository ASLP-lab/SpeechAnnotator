#!/usr/bin/env bash
# Reference installation recipe. Run on a Linux host with NVIDIA drivers,
# conda, a CUDA toolkit (nvcc), and a C++ compiler already installed.
set -euo pipefail
export PYTHONNOUSERSITE=1
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_root="${ENV_ROOT:-${repo_root}/.venvs}"
command -v conda >/dev/null
for name in data CleanMel asr omni; do
    version=3.12
    [[ "$name" != data ]] || version=3.10
    if [[ -e "${env_root}/${name}" ]]; then
        echo "Refusing to overwrite an existing environment: ${env_root}/${name}" >&2
        exit 1
    fi
done
for name in data CleanMel asr omni; do
    version=3.12
    [[ "$name" != data ]] || version=3.10
    conda create --yes --prefix "${env_root}/${name}" "python=${version}" pip
    py="${env_root}/${name}/bin/python"
    if [[ "$name" = CleanMel || "$name" = omni ]]; then
        torch_packages=(torch==2.11.0 torchaudio==2.11.0)
        [[ "$name" != omni ]] || torch_packages+=(torchvision==0.26.0)
        "$py" -m pip install "${torch_packages[@]}" --index-url https://download.pytorch.org/whl/cu128
    fi
    if [[ "$name" = asr ]]; then
        "$py" -m pip install torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
    fi
    # Historical snapshots contain unrelated packages and overridden vLLM
    # dependencies. They are evidence, not valid clean-install constraints.
    # Resolve transitive dependencies from the declared requirements instead.
    "$py" -m pip install -r "${repo_root}/requirements/${name}.txt"
    if [[ "$name" = CleanMel ]]; then
        # Set TORCH_CUDA_ARCH_LIST to your GPUs, e.g. 8.0 for A100, 12.0 for
        # the recorded Blackwell host. CUDA_HOME must contain a full toolkit.
        "$py" -m pip install ninja==1.13.2 setuptools==78.1.0 wheel packaging
        MAMBA_FORCE_BUILD=TRUE "$py" -m pip install mamba-ssm==2.3.2.post1 --no-build-isolation
    fi
    if [[ "$name" = omni ]]; then
        "$py" -m pip install nvidia-cuda-runtime==13.0.48
        "$py" "${repo_root}/scripts/patch_vllm_timeouts.py" --apply
    fi
    "$py" -m pip check
done
