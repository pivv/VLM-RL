#!/usr/bin/env bash
# One evaluator shares the CPU with league training. Interleave the three seeds.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=${1:-runs/dalmuti-gated-scratch}
reference=${2:-runs/dalmuti-conditional-scratch}
league=${3:-runs/league-ZQlWHu/split-32x2-128-700.pt}
for step in 20 80 160 320 480 600; do
    printf -v number '%08d' "$step"
    dest="$out/paired-$number"
    mkdir -p "$dest"
    args=("$out" --compare-gated "$reference" --scratch-update "$step")
    for shard in 0 1 2; do
        for seed in 1 2 3; do
            if [[ -s "$dest/eval-$seed-$shard.json" ]]; then continue; fi
            deadline=$((SECONDS+10800))
            for run in "$out/gated-$seed" "$out/gated-skip-$seed" "$reference/slots-rank-$seed"; do
                while [[ ! -s "$run/update-$number.pt" ]]; do
                    if (( SECONDS > deadline )); then
                        echo "Timed out waiting for $run/update-$number.pt" >&2
                        exit 1
                    fi
                    sleep 5
                done
            done
            echo "Start $step seed $seed shard $shard $(date -u)"
            .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}" --league "$league" \
                --seed "$seed" --shard "$shard" >"$dest/eval-$seed-$shard.log" 2>&1
        done
    done
    .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}"
done
