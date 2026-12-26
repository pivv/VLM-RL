#!/usr/bin/env bash
# Server training and cross-PC result handoff. Run from anywhere in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
py="${PYTHON_BIN:-python3}"
if [[ ( "${1:-}" == compare || "${1:-}" == prepare-arena ) && -z "${PYTHON_BIN:-}" && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
    export CUDA_VISIBLE_DEVICES=""
    for candidate in .venv/bin/python .venv-cuda/bin/python .venv-wu-eval/bin/python python3; do
        if "$candidate" -c 'import torch, numpy' 2>/dev/null; then
            py="$candidate"
            break
        fi
    done
    if ! "$py" -c 'import torch, numpy' 2>/dev/null; then
        if [[ " $* " == *" --check-only "* || "${WU_ARENA_OFFLINE:-0}" == 1 || ( "$1" == compare && -f runs/refs/players/.wu-ready ) ]]; then
            echo "No Python with torch and numpy. Set PYTHON_BIN to the shared environment." >&2
            exit 1
        fi
        python3 -m venv .venv-wu-eval
        py=.venv-wu-eval/bin/python
        "$py" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        "$py" -m pip install -e .
    fi
fi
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
if [[ "${1:-}" == train && " $* " == *" --jax-tables"* && " $* " != *" --help "* ]]; then
    if [[ ! -x "${MAHJONG_JAX_VENV:-$PWD/runs/mahjax-cuda}/bin/python" ]]; then
        PYTHON_BIN="$py" bash scripts/mahjong_jax.sh setup
    fi
fi
exec "$py" -u -m experiments.mahjong_wu "$@"
