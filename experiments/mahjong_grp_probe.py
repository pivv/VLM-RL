"""Diagnostic only. Cross-validate GRP on completed four-player Tenhou hanchan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mahjong_grp import examples, fit


def evaluate(matches, epochs=20, seed=1223):
    games = []
    for match in matches:
        games.append(
            {
                **{k: match[k] for k in ("seed", "ranks", "points")},
                "length": 8,
                "boundaries": [
                    [r["next_round"], r["next_honba"], *r["scores"]]
                    for r in match["rounds"][:-1]
                ],
            }
        )
    boards, orders, change, seeds, weight = examples(games)
    walls, group = seeds.unique(return_inverse=True)
    if len(walls) < 4:
        raise ValueError("need four distinct walls with nonterminal boundaries")
    folds = torch.tensor(np.random.default_rng(seed).permutation(len(walls)) % 4)[group]
    ranks = torch.zeros(len(boards), 4, 4)
    report = {
        "matches": len(games),
        "seeds": len(walls),
        "epochs": epochs,
        "scenarios": [],
    }
    torch.manual_seed(seed)
    for i in range(4):
        test = folds == i
        model = fit(boards, orders, change, weight, test, epochs)
        with torch.no_grad():
            ranks[test] = model(boards[test]).ranks
            # Seat 0 pays 8000 to seat 1 (first) or seat 3 (third).
            # The two winners are both non-dealers in East 1 and South 3.
            for index in (1, 7):
                pair = torch.tensor(
                    [
                        [8, index, 0, 22000, 48000, 10000, 20000],
                        [8, index, 0, 22000, 40000, 10000, 28000],
                    ]
                )
                p = model(pair).ranks[:, 0]
                report["scenarios"].append(
                    {
                        "next_round": index,
                        "expected_rank": (p @ torch.arange(1.0, 5.0)).tolist(),
                        "expected_bonus": (p @ model.bonus).tolist(),
                        "rank_distribution": p.tolist(),
                    }
                )

    truth = model.orders[orders]
    current = F.one_hot((-boards[:, 3:]).argsort(stable=True).argsort(), 4).float()
    # Each match gets equal total weight across all its boundaries.
    for label, dist in (("unchanged", current), ("grp", ranks)):
        loss = dist - truth
        w = weight / weight.sum()
        rank_error = loss @ torch.arange(1.0, 5.0)
        bonus_error = loss @ model.bonus
        report[label] = {
            "boards": len(boards),
            "accuracy": float(
                w @ (dist.argmax(-1) == truth.argmax(-1)).float().mean(1)
            ),
            "rank_mse": float(w @ rank_error.square().mean(1)),
            "bonus_rmse": float((w @ bonus_error.square().mean(1)).sqrt()),
            "brier": float(w @ loss.square().sum(-1).mean(1)),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate(json.loads(path.read_bytes())["match"] for path in args.replays)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["grp"])
