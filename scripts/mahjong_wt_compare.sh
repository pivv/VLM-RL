#!/usr/bin/env bash
# Use the same device and counts, with optional CUDA/CPU compatibility checks
# outside the timed runs. Never write to a training directory.
set -euo pipefail
cd "$(dirname "$0")/.."
device="${1:-cuda}"
case "$device" in
    cpu)
        platform=cpu
        export PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
        ;;
    cuda)
        platform=gpu
        export PYTHON_BIN="${PYTHON_BIN:-.venv-cuda/bin/python}"
        ;;
    *) echo "Usage: bash scripts/mahjong_wt_compare.sh [cpu|cuda] [tables] [steps] [repeats]" >&2; exit 2 ;;
esac
common=(--tables "${2:-8}" --steps "${3:-32}" --repeats "${4:-3}")
wt=(bash scripts/mahjong_arena_speed.sh --experiment WT --device "$device" --threads 2 --workers 1)
if [[ "$device" == cuda ]]; then
    "${wt[@]}" --batch-features cuda --check-features --tables "${2:-8}" --steps 4
fi
"${wt[@]}" "${common[@]}" --forward-only
"${wt[@]}" "${common[@]}" --batch-features "$device"
bash scripts/mahjong_jax.sh "$platform" speed "${common[@]}" --modes forward rules features fp32 ppo
