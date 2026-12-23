#!/usr/bin/env bash
# Matched dual-tower PPO runs. Increase the update count to resume the same runs.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${1:-runs/dalmuti-dual}
updates=${2:-20}
variants=(concat split split-legal)
extra=()
decoder_layers=0
if [[ ${3:-} == ab ]]; then
    variants=(ab)
elif [[ ${3:-} == ste || ${3:-} == sample || ${3:-} == decoder || ${3:-} == film ]]; then
    variants=("$3")
    extra=(--gate-temperature "${4:-1}" --balance-coef "${5:-0.01}")
elif [[ $# -gt 2 ]]; then
    echo "Usage: $0 [out [updates [ab | ste | sample | decoder | film [temperature [balance_coef]]]]]" >&2
    exit 2
fi
mkdir -p "$root"
pids=()
for replica in 1 2 3; do
    for name in "${variants[@]}"; do
        mode=${name%-legal}
        fork=()
        if [[ $name == decoder || $name == film ]]; then mode=sample; decoder_layers=2; fi
        if [[ $name == film ]]; then
            fork=(--film-from "runs/dalmuti-decoder/decoder-$replica/update-00001200.pt")
        fi
        coef=0
        if [[ $name == split-legal ]]; then coef=0.01; fi
        dest="$root/$name-$replica"
        .venv/bin/python -m experiments.dalmuti_goals --goals 0 --learned-slots 8 \
            --dual-context "$mode" --invalid-coef "$coef" --action-order rank-first \
            --decoder-layers "$decoder_layers" \
            --layers 2 --threads 1 --seed "$((200+replica))" --episodes 10 \
            --microbatch 5 --interval 20 --updates "$updates" --evaluate 20 \
            --opponents league "${extra[@]}" "${fork[@]}" --out "$dest" >>"$dest.log" 2>&1 &
        pids+=($!)
    done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
