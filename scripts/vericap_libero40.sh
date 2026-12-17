#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LIBERO_CONFIG_PATH="$PWD/.libero" PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CAP_HARNESS_TOOL_PROFILE=calibrated
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
export MUJOCO_EGL_DEVICE_ID="${VC_GPU:-0}" CUDA_VISIBLE_DEVICES="${VC_GPU:-0}"
exec .venv-libero/bin/python -u -B scripts/vericap_libero40.py "$@"
