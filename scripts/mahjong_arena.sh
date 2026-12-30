#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
dir="$PWD/runs/refs/players"
module=experiments.mahjong_arena
if [[ ${1:-} == pair-audit ]]; then
    module=experiments.mahjong_wu_pair_audit
    shift
fi
if [[ " $* " == *" mahjax "* || " $* " == *"=mahjax "* ]]; then
    export PYTHONPATH="$dir/mahjax-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ " $* " == *" epsilon "* || " $* " == *"=epsilon "* ]]; then
    if [[ -x "$dir/jdk/bin/javac" ]]; then export JAVA_HOME="$dir/jdk"; fi
    export PATH="${JAVA_HOME:-$dir/jdk}/bin:$PATH"
fi
for candidate in "${PYTHON_BIN:-}" .venv/bin/python .venv-cuda/bin/python .venv-wu-eval/bin/python python3 python; do
    [[ -n "$candidate" ]] || continue
    if "$candidate" -c 'import sys, torch, numpy; assert sys.version_info >= (3,11)' 2>/dev/null; then
        exec "$candidate" -u -m "$module" "$@"
    fi
done
echo "No Python 3.11+ with torch and numpy. Run bash scripts/mahjong_wu.sh prepare-arena." >&2
exit 1
