#!/usr/bin/env bash
# Source this file to activate the repository simulator client.
vericap_activate() {
  local root environment
  root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  case "${1:-}" in
    libero|robosuite) environment="$root/.venv-$1" ;;
    *) printf 'Usage: source scripts/vericap_env.sh {libero|robosuite}\n' >&2; return 2 ;;
  esac
  if [[ ! -x "$environment/bin/cap-harness" ]]; then
    printf 'Install the client with scripts/bootstrap_%s.sh first.\n' "$1" >&2
    return 1
  fi
  source "$environment/bin/activate"
  export CAP_HARNESS_PROFILE="${CAP_HARNESS_PROFILE:-rtx4090}"
  export CUDA_VISIBLE_DEVICES="${CAP_HARNESS_SIM_GPU:-1}"
  export MUJOCO_EGL_DEVICE_ID="${CAP_HARNESS_EGL_GPU:-1}"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device
  if [[ "$1" == libero ]]; then
    export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$root/.libero}"
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  fi
}
vericap_activate "$@"
