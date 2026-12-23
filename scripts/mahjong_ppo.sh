#!/usr/bin/env bash
# Use the same interpreter and CPU thread settings for all architectures.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv/bin/python -u -m experiments.mahjong_recipe "$@"
