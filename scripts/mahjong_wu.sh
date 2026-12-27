#!/usr/bin/env bash
# Server training and cross-PC result handoff. Run from anywhere in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export WU_CUBIN_CACHE="${WU_CUBIN_CACHE:-$PWD/.cache/wu-cubin-$UID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
if [[ "${1:-}" == launch ]]; then
    shift
    gpus="${1:-}"
    if [[ ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "Usage: bash scripts/mahjong_wu.sh launch GPUS [--arena] --out DIR [TRAIN OPTIONS]" >&2
        exit 2
    fi
    shift
    mode=train
    if [[ "${1:-}" == --arena ]]; then
        mode=train-arena
        shift
    fi
    for arg in "$@"; do
        if [[ "$arg" == --gpus || "$arg" == --gpus=* ]]; then
            echo "Set the GPU count once, immediately after launch." >&2
            exit 2
        fi
    done
    echo "[1/4] CUDA 입력 및 대국 전이 검사"
    bash scripts/mahjong_wu.sh compat --tables 8 --steps 320
    echo "[2/4] GPU ${gpus}개 수집 및 라벨·정산·커리큘럼 전송 검사"
    bash scripts/mahjong_wu.sh compat --pipeline "$gpus"
    echo "[3/4] PRISM 순차 및 병행 수집 대조"
    bash scripts/mahjong_wu.sh compat --tables 2 --compare-prism
    echo "[4/4] WU 학습 시작 또는 재개"
    exec bash scripts/mahjong_wu.sh "$mode" --gpus "$gpus" "$@"
fi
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
if [[ "${1:-}" == train || "${1:-}" == pack || "${1:-}" == precompile || "${1:-}" == compat ]]; then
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
if [[ "${1:-}" == precompile ]]; then
    shift
    export CUDA_VISIBLE_DEVICES=""
    exec "$py" -u -m experiments.mahjong_wu_compile "$@"
fi
if [[ "${1:-}" == compat ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_compat "$@"
fi
exec "$py" -u -m experiments.mahjong_wu "$@"
