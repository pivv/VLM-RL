"""PPO-only first-action probes at archived decisions. Never use a guide label to select a move."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from experiments.astra_selected import read_log
from experiments.dalmuti_counterfactual import (
    Continuation,
    finish,
    load,
    predict,
    replay,
)
from experiments.dalmuti_prompt import name


def near_ties(probs):
    # Post-hoc hypothesis from one PPO checkpoint. Test on unseen deals before deployment.
    threshold = 0.95 * max(probs)
    return [i for i, p in enumerate(probs) if p >= threshold]


def candidates(probs, seed):
    """Keep two likely actions and sample up to two more uniformly without replacement."""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    tail = order[2:]
    return order[:2] + Random(seed).sample(tail, min(2, len(tail)))


def probe(model, root, probs, seed, draws):
    # The complete hidden deal is restored only inside the offline simulator.
    # Each agent sees only its own observation. Paired seeds reduce response noise.
    ids = candidates(probs, seed)
    paths = [Continuation(root.game, a, seed + j) for a in ids for j in range(draws)]
    finish(model, paths)
    return {
        "deal": root.deal,
        "turn": root.turn,
        "choices": [name(a) for a in root.obs.choices],
        "probabilities": probs,
        "actions": ids,
        "ranks": [
            [p.rank() for p in paths[i : i + draws]]
            for i in range(0, len(paths), draws)
        ],
    }


def sample(model, source, out, draws):
    # For the PPO subset, only the coordinates of previously audited decisions are read.
    # Selection groups and all saved teacher actions and ranks stay out of the probes.
    ids = {
        (r["deal"], r["turn"])
        for r in json.loads((out / "selector.json").read_text())["rows"]
    }
    for kind in ("ppo", "astra"):
        roots = replay(model, source, autonomous=kind == "ppo")
        if kind == "ppo":
            roots = [r for r in roots if (r.deal, r.turn) in ids]
        preds = list(predict(model, [r.obs for r in roots]))
        path = out / f"screen-{kind}-{draws}.jsonl"
        old = read_log(path)
        with path.open("a") as f:
            for j, (r, (p, _)) in enumerate(zip(roots, preds, strict=True)):
                seed = 2**46 + (kind == "ppo") * 2**40 + r.deal * 2**26 + r.turn * 2**16
                if j < len(old):
                    item = old[j]
                    if (item["deal"], item["turn"], item["probabilities"]) != (
                        r.deal,
                        r.turn,
                        p,
                    ):
                        raise ValueError("different replay or policy")
                    continue
                row = probe(model, r, p, seed, draws)
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if (j + 1) % 25 == 0 or j + 1 == len(roots):
                    print(kind, j + 1, len(roots), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--draws", type=int, default=8)
    args = p.parse_args()
    if not 2 <= args.draws <= 2**16 or args.draws % 2:
        p.error("use an even number of draws in [2,65536]")
    torch.set_num_threads(1)
    sample(load(args.checkpoint), args.source, args.out, args.draws)
