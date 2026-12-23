#!/usr/bin/env bash
# Reproduce the two action orders and learned slots with both priors.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${1:-runs/dalmuti-conditional-scratch}
mkdir -p "$root"
train_arm() {
    local name="$1" update="$2" i="$3" order=size-first prior=balanced
    local -a features=(--group-attention)
    case "$name" in
        rank*) order=rank-first ;;
        slots-rank*) features=(--learned-slots 8); order=rank-first ;;
        slots*) features=(--learned-slots 8) ;;
    esac
    if [[ "$name" == *-matched ]]; then prior=matched; fi
    local out="$root/$name-$i" ckpt
    printf -v ckpt 'update-%08d.pt' "$update"
    if [[ -s "$out/$ckpt" ]]; then return 0; fi
    .venv/bin/python -m experiments.dalmuti_goals --goals 0 --hand-pool both \
        "${features[@]}" --action-order "$order" --factor-prior "$prior" \
        --threads 1 --seed "$((200+i))" --episodes 10 --microbatch 5 \
        --interval 20 --updates "$update" --evaluate 20 --opponents league \
        --out "$out" >>"$out.log" 2>&1
}
# F completes the 2 x 2 comparison without touching any A-E checkpoints.
# The same 20-update save interval covers every evaluation point.
if [[ ${2:-} == --add-f ]]; then
    pids=()
    for i in 1 2 3; do
        for arm in slots-rank slots-rank-matched; do
            echo "Starting $arm seed $((200+i)) $(date -u)"
            train_arm "$arm" 600 "$i" &
            pids+=($!)
        done
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    exit "$rc"
fi
if [[ $# -gt 1 ]]; then echo "Usage: $0 [out [--add-f]]" >&2; exit 2; fi

# Keep six single-threaded workers. Checkpoints contain optimizer, league and RNG.
for update in 20 80 160 320 480 600; do
    for i in 1 2 3; do
        echo "Starting $update seed $((200+i)) $(date -u)"
        pids=()
        for arm in rank size slots rank-matched size-matched slots-matched; do
            train_arm "$arm" "$update" "$i" &
            pids+=($!)
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        if [[ "$rc" != 0 ]]; then tail -n 10 "$root"/*-"$i".log; exit "$rc"; fi
    done
    echo "Completed $update $(date -u)"
done
