#!/usr/bin/env bash
# Optional JAX simulator and Transformer. Never switch backends silently.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dir="${MAHJONG_JAX_VENV:-$PWD/runs/mahjax-cuda}"
case "${1:-}" in
  setup)
    "${PYTHON_BIN:-.venv/bin/python}" -m venv "$dir"
    "$dir/bin/python" -m pip install -r scripts/mahjong_jax_requirements.txt
    exec "$dir/bin/python" -m pip check
    ;;
  gpu)
    export JAX_PLATFORMS=cuda
    ;;
  cpu)
    export JAX_PLATFORMS=cpu
    # The arena's optional CPU-only installation avoids loading any CUDA plug-in.
    if [[ -z "${MAHJONG_JAX_VENV:-}" && -d runs/refs/players/mahjax-deps/optax ]]; then
      dir="$PWD/.venv"
      export PYTHONPATH="$PWD/runs/refs/players/mahjax-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    fi
    ;;
  *)
    echo "Usage: bash scripts/mahjong_jax.sh setup | {gpu|cpu} {bench|features|train|resume|trace} [options]" >&2
    exit 2
    ;;
esac
if [[ ! -x "$dir/bin/python" ]]; then
    echo "Run bash scripts/mahjong_jax.sh setup first." >&2
    exit 1
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ "${2:-}" == speed ]]; then
    platform="$1"
    shift 2
    exec "$dir/bin/python" -um experiments.mahjong_jax_speed "$platform" "$@"
fi
if [[ "${2:-}" == wt-worker ]]; then
    exec "$dir/bin/python" -um experiments.mahjong_jax_worker "$3" "$1"
fi
if [[ "${2:-}" == trace ]]; then
    shift 2
    exec "$dir/bin/python" -um experiments.mahjong_jax_trace "$@"
fi
exec "$dir/bin/python" -um experiments.mahjong_jax "$@"
