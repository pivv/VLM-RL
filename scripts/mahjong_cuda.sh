#!/usr/bin/env bash
# Run in the user's GPU-enabled WSL shell. No CPU fallback or network calls.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON_BIN:-.venv-cuda/bin/python}"
arch="${1:-public_players_forecast_critic}"
recipe="${2:-v2}"
action="${3:-train}"
width="${4:-32}"
extra=("${@:5}")
if [[ "$action" != train && "$action" != resume && "$action" != extend ]]; then
    echo "Usage: bash scripts/mahjong_cuda.sh [architecture] [v1|v2|v3] [train|resume|extend] [width] [--experiment A..Q] [--grp-checkpoint PATH] [--workers N]" >&2
    exit 2
fi
if [[ -e /sys/class/misc/dxg && ! -e /dev/dxg ]]; then
    echo 'WSL registered dxg, but /dev/dxg is missing. Use the GPU-enabled WSL terminal.' >&2
    exit 1
fi
"$python_bin" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"No CUDA device for {torch.__version__}. Check nvidia-smi.")
x = torch.ones((64, 64), device="cuda")
assert (x @ x)[0, 0].item() == 64
print(torch.cuda.get_device_name(), torch.__version__)
PY
mkdir -p runs
log=$(mktemp "runs/mj-gpu-XXXXXXXX.csv")
printf 'GPU log %s\n' "$log"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total --format=csv -l 5 > "$log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$python_bin" -u -m experiments.mahjong_recipe "$arch" "$action" --recipe "$recipe" --device cuda --width "$width" "${extra[@]}"
