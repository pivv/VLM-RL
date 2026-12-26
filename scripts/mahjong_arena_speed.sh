#!/usr/bin/env bash
# Fixed-step self-play timing only. Does not update any checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
py="${PYTHON_BIN:-.venv-cuda/bin/python}"
if [[ ! -x "$py" ]]; then
    echo "CUDA PyTorch interpreter not found: $py. Set PYTHON_BIN." >&2
    exit 2
fi
exec "$py" -u -m experiments.mahjong_arena_speed "$@"
