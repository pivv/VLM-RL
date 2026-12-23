#!/usr/bin/env bash
# Train a matched set of gated actors from scratch.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${1:-runs/dalmuti-gated-scratch}
arms=(gated-skip gated)
if [[ ${2:-} == --strategy-hand ]]; then
    arms=(strategy-hand)
elif [[ ${2:-} == --slot-cross ]]; then
    arms=(slot-once slot-twice)
elif [[ $# -gt 1 ]]; then
    echo "Usage: $0 [out [--strategy-hand|--slot-cross]]" >&2
    exit 2
fi
mkdir -p "$root"
train_arm() {
    local name=$1 i=$2 mode=$1
    local out="$root/$name-$i"
    if [[ $name == gated ]]; then mode=read; fi
    if [[ $name == gated-skip ]]; then mode=skip; fi
    if [[ -s $out/update-00000600.pt ]]; then return 0; fi
    .venv/bin/python -m experiments.dalmuti_goals --goals 0 --learned-slots 8 \
        --gated-actor "$mode" --action-order rank-first --factor-prior balanced \
        --threads 1 --seed "$((200+i))" --episodes 10 --microbatch 5 \
        --interval 20 --updates 600 --evaluate 20 --opponents league \
        --out "$out" >>"$out.log" 2>&1
}
pids=()
for i in 1 2 3; do
    for arm in "${arms[@]}"; do
        echo "Starting $arm seed $((200+i)) $(date -u)"
        train_arm "$arm" "$i" &
        pids+=($!)
    done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
