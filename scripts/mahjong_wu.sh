#!/usr/bin/env bash
# Server training and cross-PC result handoff. Run from anywhere in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
py="${PYTHON_BIN:-python3}"
if [[ "${1:-}" == train || "${1:-}" == pack ]]; then
    if [[ -z "${PYTHON_BIN:-}" && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
        py=.venv-cuda/bin/python
        if [[ ! -x "$py" ]]; then
            python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
            python3 -m venv .venv-cuda
        fi
        if ! "$py" -c 'import torch; assert torch.version.cuda and torch.version.cuda.startswith("13.")' 2>/dev/null; then
            "$py" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu130
        fi
        if ! "$py" -c 'import numpy, cuda.bindings.nvrtc; from importlib.metadata import version; assert version("nvidia-cuda-cccl")=="13.0.85" and version("nvidia-cuda-nvrtc").startswith("13.")' 2>/dev/null; then
            "$py" -m pip install -e '.[wt-cuda]'
        fi
    fi
fi
exec "$py" -u -m experiments.mahjong_wu "$@"
