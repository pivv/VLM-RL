#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
dir="$PWD/runs/refs/players"
if [[ ${1:-} == mahjax ]]; then
    export PYTHONPATH="$dir/mahjax-deps${PYTHONPATH:+:$PYTHONPATH}"
elif [[ ${1:-} == epsilon ]]; then
    if [[ -x "$dir/jdk/bin/javac" ]]; then export JAVA_HOME="$dir/jdk"; fi
    export PATH="${JAVA_HOME:-$dir/jdk}/bin:$PATH"
fi
exec "${PYTHON_BIN:-.venv/bin/python}" -u -m experiments.mahjong_arena "$@"
