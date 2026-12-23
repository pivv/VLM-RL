#!/usr/bin/env bash
# Use identical held-out deals and keep each comparison in a separate report.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=${1:-runs/dalmuti-gated-scratch}
league=${2:-runs/league-ZQlWHu/split-32x2-128-700.pt}
arms=(gated strategy-hand)
prefix=strategy
comparison=--compare-strategy-hand
steps=(20 80 160 320 480 600)
if [[ ${3:-} == --slot-cross ]]; then
    arms=(slot-once slot-twice)
    prefix=cross
    comparison=--compare-slot-cross
elif [[ ${3:-} == --dual ]]; then
    arms=(concat split split-legal)
    prefix=dual
    comparison=--compare-dual
    steps=("${4:-20}")
elif [[ ${3:-} == --ab ]]; then
    arms=(split ab)
    prefix=ab
    comparison=--compare-ab
    steps=("${4:-20}")
elif [[ $# -gt 2 ]]; then
    echo "Usage: $0 [out [league [--slot-cross | --dual [update] | --ab [update]]]]" >&2
    exit 2
fi
score_seed() {
    local seed=$1 deadline=$((SECONDS+10800)) shard
    for name in "${arms[@]}"; do
        while [[ ! -s $out/$name-$seed/update-$number.pt ]]; do
            if (( SECONDS > deadline )); then
                echo "Timed out waiting for $name seed $seed update $number" >&2
                return 1
            fi
            sleep 5
        done
    done
    for shard in 0 1 2; do
        if [[ -s "$dest/eval-$seed-$shard.json" ]]; then continue; fi
        .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}" --league "$league" \
            --seed "$seed" --shard "$shard" >"$dest/eval-$seed-$shard.log" 2>&1
    done
}
for step in "${steps[@]}"; do
    printf -v number '%08d' "$step"
    dest="$out/$prefix-$number"
    mkdir -p "$dest"
    args=("$out" "$comparison" --scratch-update "$step")
    pids=()
    for seed in 1 2 3; do
        score_seed "$seed" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}"
done
