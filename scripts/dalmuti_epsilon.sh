#!/usr/bin/env bash
# Both arms train from scratch in an empty root. Reuse that root to resume.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${1:-runs/dalmuti-epsilon}
updates=${2:-3000}
case ${3:-baseline} in
    baseline) variants=(epsilon epsilon-film) ;;
    reply) variants=(epsilon-reply) ;;
    max) variants=(epsilon-max) ;;
    *) echo "Expected baseline, reply or max" >&2; exit 2 ;;
esac
mkdir -p "$root"
pids=()
for replica in 1 2 3; do
    for name in "${variants[@]}"; do
        extra=()
        if [[ $name == epsilon-film ]]; then extra=(--strategy-film); fi
        if [[ $name == epsilon-reply ]]; then extra=(--reply-legality-coef 0.05); fi
        if [[ $name == epsilon-max ]]; then extra=(--max-cards-opponent); fi
        dest="$root/$name-$replica"
        .venv/bin/python -m experiments.dalmuti_goals --goals 0 --learned-slots 8 \
            --dual-context sample --action-order rank-first --decoder-layers 2 \
            --layers 2 --threads 1 --seed "$((200+replica))" --episodes 10 \
            --microbatch 5 --interval 20 --updates "$updates" --evaluate 20 \
            --opponents league --gate-temperature 1 --balance-coef 0.01 \
            --exploration-epsilon 0.05 "${extra[@]}" --out "$dest" >>"$dest.log" 2>&1 &
        pids+=($!)
    done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
