"""Rank unresolved PPO-only decisions and audit two cheap alternatives without API requests."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti_counterfactual import (
    Continuation,
    finish,
    load,
    predict,
    replay,
)
from experiments.dalmuti_opportunity import near_ties
from experiments.dalmuti_prompt import name


def measure(model, root, probs, tied):
    seed = 2**48 + root.deal * 2**26 + root.turn * 2**16
    paths = {a: [Continuation(root.game, a, seed + j) for j in range(8)] for a in tied}
    finish(model, [p for group in paths.values() for p in group])
    ranks = {a: fmean(p.rank() for p in paths[a]) for a in tied}
    mode = max(tied, key=probs.__getitem__)
    search = min(tied, key=lambda a: (ranks[a], -probs[a]))
    # Dalmuti-specific diagnostic baseline only. Never used by PPO or the selector.
    largest = max(tied, key=lambda a: (len(root.obs.choices[a].cards), probs[a]))
    methods = {"mode": mode, "search": search, "largest": largest}
    draws = []
    for j in range(32):
        s = seed + 2**12 + j
        sampled = Random(s ^ 2**57).choices(range(len(probs)), probs)[0]
        branches = {
            a: Continuation(root.game, a, s) for a in {*methods.values(), sampled}
        }
        draws.append({k: branches[a] for k, a in dict(methods, ppo=sampled).items()})
    finish(model, [p for row in draws for p in dict.fromkeys(row.values())])
    moves = [name(a) for a in root.obs.choices]
    return {
        "deal": root.deal + 1,
        "turn": root.turn + 1,
        "ties": {moves[a]: probs[a] for a in tied},
        "screen_rank": {moves[a]: ranks[a] for a in tied},
        "choices": {k: moves[a] for k, a in methods.items()},
        "trials": [{k: p.rank() for k, p in row.items()} for row in draws],
    }


def run(args):
    model = load(args.checkpoint)
    roots = replay(model, args.source, autonomous=True)
    preds = predict(model, [r.obs for r in roots])
    cases = []
    eligible = 0
    for root, (p, _) in zip(roots, preds, strict=True):
        if any(a.kind == "play" and a.cards == root.obs.hand for a in root.obs.choices):
            continue
        eligible += 1
        tied = near_ties(p)
        if len(tied) >= 3:
            cases.append(measure(model, root, p, tied))
            print(len(cases), root.deal + 1, root.turn + 1, flush=True)
    payload = {"total": len(roots), "eligible": eligible, "cases": cases}
    (args.out / "opportunity-queue.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
