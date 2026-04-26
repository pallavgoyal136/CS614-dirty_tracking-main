#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <suite> <test> [strict|probe|all]"
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${ROOT_DIR}/bin/uvm_dt_correctness"
SUITE_NAME="$1"
TEST_NAME="$2"
KIND="${3:-all}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
NVIDIA_UVM_LIB_DIR="${NVIDIA_UVM_LIB_DIR:-/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03}"

if [[ ! -x "${BINARY}" ]]; then
    "${ROOT_DIR}/scripts/build.sh"
fi

sudo env LD_LIBRARY_PATH="${NVIDIA_UVM_LIB_DIR}:${CUDA_LIB_DIR}" \
    "${BINARY}" --suite "${SUITE_NAME}" --test "${TEST_NAME}" --kind "${KIND}"
