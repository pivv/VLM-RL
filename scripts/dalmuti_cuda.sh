#!/usr/bin/env bash
# Run in a CUDA-enabled WSL shell. No API key or external model needed.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=.venv-cuda/bin/python
"$python_bin" - <<'PY'
import torch
x = torch.ones(64,64,device='cuda')
assert (x@x)[0,0].item() == 64
print(torch.cuda.get_device_name(0), torch.__version__)
PY
mkdir -p runs
dir=$(mktemp -d runs/dalmuti-cuda-XXXXXX)
echo "$dir"
updates=${UPDATES:-360}
seed=${SEED:-128}
models=()
for architecture in unified split; do
    "$python_bin" -m experiments.dalmuti_compare "$architecture" \
        --device cuda --width 128 --layers 4 --seed "$seed" \
        --updates "$updates" --episodes 10 --skip-passes --microbatch 2 \
        --evaluate 150 --interval 60 --out "$dir" | tee "$dir/$architecture.jsonl"
    models+=("$dir/$architecture-128x4-$seed-0.pt" "$dir/$architecture-128x4-$seed-$updates.pt")
done
"$python_bin" -m experiments.dalmuti_match --device cuda --players mixed \
    --hands 1 --series 1000 "${models[@]}" | tee "$dir/held-out.jsonl"
