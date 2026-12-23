#!/usr/bin/env bash
# One goal per deal, separate evolving leagues for each policy.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON_BIN:-.venv-cuda/bin/python}
"$python_bin" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"CUDA unavailable in PyTorch {torch.__version__}. Check nvidia-smi in this WSL shell.")
x = torch.ones(64, 64, device="cuda")
assert (x @ x)[0, 0].item() == 64
print("CUDA verified:", torch.cuda.get_device_name(0), torch.__version__)
PY
seed=${SEED:-128}
width=${WIDTH:-32}
layers=${LAYERS:-2}
episodes=${EPISODES:-10}
microbatch=${MICROBATCH:-5}
goals=${GOALS:-16}
updates=${UPDATES:-600}
opponents=${OPPONENTS:-league}
case "$opponents" in
    league) label=league-cuda ;;
    random) label=cuda ;;  # Original control checkpoint directory
    *) echo "OPPONENTS must be league or random" >&2; exit 2 ;;
esac
out=${OUT:-runs/dalmuti-goals-${label}-${width}x${layers}-s${seed}-b${episodes}}
mkdir -p "$out"
echo "Output directory $out"
for count in "$goals" 0; do
    "$python_bin" -u -m experiments.dalmuti_goals --device cuda --seed "$seed" \
        --width "$width" --layers "$layers" --goals "$count" --episodes "$episodes" \
        --microbatch "$microbatch" --updates "$updates" --interval "${INTERVAL:-50}" \
        --opponents "$opponents" --snapshot-every "${SNAPSHOT_EVERY:-10}" \
        --pool-size "${POOL_SIZE:-8}" --evaluate "${EVALUATE:-20}" \
        --out "$out/g$count" | tee -a "$out/g$count.jsonl"
done
