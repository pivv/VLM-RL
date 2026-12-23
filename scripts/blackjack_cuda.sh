#!/usr/bin/env bash
# Run from the GPU-enabled WSL shell. No API requests, no CPU training fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=.venv-cuda/bin/python
"$python_bin" - <<'PY'
from pathlib import Path
import torch
if Path("/sys/class/misc/dxg").exists() and not Path("/dev/dxg").exists():
    raise SystemExit("WSL GPU registered, but /dev/dxg is missing in this session. Run in the GPU-enabled WSL shell.")
if not torch.cuda.is_available():
    raise SystemExit(f"CUDA unavailable in PyTorch {torch.__version__}. Check nvidia-smi in this shell.")
x=torch.ones((64,64), device="cuda")
assert (x@x)[0,0].item()==64
print("CUDA verified",torch.cuda.get_device_name(0),torch.__version__)
PY
mkdir -p runs
out=$(mktemp -d runs/cuda-XXXXXXXX)
printf 'Saving to %s\n' "$out"
for seed in 12 200012 400012; do
    "$python_bin" -u -m experiments.blackjack --device cuda --mode ppo --rules standard \
        --seed "$seed" --episodes 512 --updates 800 --eval-episodes 20000 \
        --checkpoints "$out/plateau-$seed" | tee "$out/ppo-$seed.jsonl"
    "$python_bin" -m experiments.wager_codebook "$out/plateau-$seed/update_800.pt" \
        --output "$out/initial_800_$seed.csv"
    "$python_bin" -m experiments.blackjack_plateau --seed "$seed" --root "$out"
done
