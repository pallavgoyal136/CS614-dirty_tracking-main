#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${ROOT_DIR}/bin/uvm_dt_correctness"
KIND="${1:-all}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
NVIDIA_UVM_LIB_DIR="${NVIDIA_UVM_LIB_DIR:-/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03}"

if [[ ! -x "${BINARY}" ]]; then
    "${ROOT_DIR}/scripts/build.sh"
fi

shift $(( $# > 0 ? 1 : 0 ))
sudo env LD_LIBRARY_PATH="${NVIDIA_UVM_LIB_DIR}:${CUDA_LIB_DIR}" \
    "${BINARY}" --kind "${KIND}" "$@"
