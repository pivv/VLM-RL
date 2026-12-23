"""Post-selection diagnostic. Complete the capped probes on the 31 nominated roots."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from experiments.astra_selected import read_log
from experiments.dalmuti_counterfactual import Continuation, finish, load, replay
from experiments.dalmuti_opportunity_audit import index, search_control
from experiments.dalmuti_opportunity_labels import confirm


def complete(model, root, probe):
    seen = dict(zip(probe["actions"], probe["ranks"], strict=True))
    probs = probe["probabilities"]
    draws = len(seen[probe["actions"][0]])
    seed = 2**46 + root.deal * 2**26 + root.turn * 2**16
    missing = [a for a in range(len(probs)) if a not in seen]
    paths = [
        Continuation(root.game, a, seed + j) for a in missing for j in range(draws)
    ]
    if paths:
        finish(model, paths)
    for i, a in enumerate(missing):
        seen[a] = [p.rank() for p in paths[i * draws : (i + 1) * draws]]
    winner = max(seen, key=lambda a: (-fmean(seen[a]), probs[a]))
    return probe["choices"][winner], len(paths)


def run(args):
    model = load(args.checkpoint)
    roots = {(r.deal, r.turn): r for r in replay(model, args.source)}
    probes = index(read_log(args.out / "screen-astra-8.jsonl"))
    validation = read_log(args.out / "opportunity-validation.jsonl")
    narrow = index(read_log(args.out / "search-validation.jsonl"))
    wide = {}
    for row in validation:
        key = row["deal"], row["turn"]
        move, added = complete(model, roots[key], probes[key])
        if move == narrow[key]["move"]:
            ranks = narrow[key]["ranks"]
        else:
            ranks = search_control(model, roots[key], move, row, 2**12)
        wide[key] = {
            "deal": key[0] + 1,
            "turn": key[1] + 1,
            "added": added,
            "move": move,
            "astra": row["astra"],
            "ranks": ranks,
            "narrow": narrow[key]["move"],
        }
        print(len(wide), key[0] + 1, key[1] + 1, move, row["astra"], flush=True)
    results = confirm(validation, wide)
    for key, record in wide.items():
        record.update(results[key])
    (args.out / "opportunity-expanded.json").write_text(
        json.dumps(list(wide.values()), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
