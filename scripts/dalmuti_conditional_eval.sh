#!/usr/bin/env bash
# Keep A-E and A-F reports separate so adding F never invalidates earlier results.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=${1:-runs/dalmuti-conditional-scratch}
base=${2:-runs/dalmuti-hand-pool-scratch}
groups=${3:-runs/dalmuti-group-scratch}
league=${4:-runs/league-ZQlWHu/split-32x2-128-700.pt}
prefix=paired
arms=(rank size slots rank-matched size-matched slots-matched)
steps=(0 20 80 160 320 480 600)
extra=()
if [[ ${5:-} == --add-f ]]; then
    prefix=factorial
    arms=(slots-rank slots-rank-matched)
    steps=(20 80 160 320 480 600)
    extra=(--add-f)
elif [[ $# -gt 4 ]]; then
    echo "Usage: $0 [out base groups league [--add-f]]" >&2
    exit 2
fi
wait_for_checkpoint() {
    local path="$1" deadline=$((SECONDS+10800))
    while [[ ! -s "$path" ]]; do
        if [[ "$SECONDS" -gt "$deadline" ]]; then
            echo "Timed out waiting for $path"
            return 1
        fi
        sleep 5
    done
}
run_seed() {
    local seed="$1" arm shard
    wait_for_checkpoint "$base/both-$seed/update-$number.pt"
    wait_for_checkpoint "$groups/groups-$seed/update-$number.pt"
    for arm in "${arms[@]}"; do
        wait_for_checkpoint "$out/$arm-$seed/update-$number.pt"
    done
    for shard in 0 1 2; do
        if [[ -s "$dest/eval-$seed-$shard.json" ]]; then continue; fi
        if [[ $prefix == factorial ]]; then
            wait_for_checkpoint "$out/paired-$number/eval-$seed-$shard.json"
        fi
        echo "Start $step seed $seed shard $shard $(date -u)"
        .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}" --league "$league" \
            --seed "$seed" --shard "$shard" >"$dest/eval-$seed-$shard.log" 2>&1
    done
}
for step in "${steps[@]}"; do
    printf -v number '%08d' "$step"
    dest="$out/$prefix-$number"
    mkdir -p "$dest"
    args=("$out" --compare-orders "$base" "$groups" --scratch-update "$step" "${extra[@]}")
    pids=()
    for i in 1 2 3; do
        run_seed "$i" &
        pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if [[ "$rc" != 0 ]]; then tail -n 8 "$dest"/*.log; exit "$rc"; fi
    .venv/bin/python -m experiments.dalmuti_rank_eval "${args[@]}"
    echo "Completed $step $(date -u)"
done
