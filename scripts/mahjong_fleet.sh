#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
exec "${PYTHON_BIN:-.venv-cuda/bin/python}" -u -m experiments.mahjong_fleet "$@"
