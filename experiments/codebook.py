"""Evaluation-only dynamic program for the infinite-deck blackjack experiment."""

import csv
from functools import cache
from itertools import product
from pathlib import Path

import torch

from vlm_rl.envs.blackjack import score

from .policy import BlackjackTransformer

CARDS = (*range(1, 11), 10, 10, 10)
STATES = [
    (total, up, soft)
    for soft in (0, 1)
    for total in range(12 if soft else 4, 22)
    for up in range(1, 11)
]


def draw(total, soft, card):
    return score((total, card)) if not soft else score((1, total - 11, card))


def average(outcomes):
    outcomes = list(outcomes)
    return tuple(sum(column) / len(column) for column in zip(*outcomes, strict=True))


@cache
def stand_outcome(player, house, soft):
    if house >= 17:
        win = float(house > 21 or player > house)
        return win, win - float(player < house <= 21)
    return average(stand_outcome(player, *draw(house, soft, c)) for c in CARDS)


def exact_outcome(probs, *, start=None):
    """Integrate stochastic action probabilities over every deal and future draw."""
    p_hit = dict(zip(STATES, probs, strict=True))

    @cache
    def play(total, up, soft):
        if total > 21:
            return 0.0, -1.0
        p = p_hit[total, up, soft]
        stand = stand_outcome(total, *score((up,)))
        hit = average(play(*next_state(total, up, soft, c)) for c in CARDS)
        return tuple((1 - p) * s + p * h for s, h in zip(stand, hit, strict=True))

    def next_state(total, up, soft, c):
        new, usable = draw(total, soft, c)
        return new, up, usable

    def deal(a, b, up):
        total, soft = score((a, b))
        return play(total, up, soft)

    if start is not None:
        return play(*start)
    return average(deal(a, b, up) for a, b, up in product(CARDS, repeat=3))


@cache
def action_values(total, up, soft):
    _, stand = stand_outcome(total, *score((up,)))
    hit = 0.0
    for c in CARDS:
        new, usable = draw(total, soft, c)
        hit += (-1 if new > 21 else max(action_values(new, up, usable))) / 13
    return stand, hit


def compare(probabilities, output):
    rows = []
    for i, state in enumerate(STATES):
        stand, hit = action_values(*state)
        row = {
            "total": state[0],
            "dealer": state[1],
            "soft": state[2],
            "stand_ev": stand,
            "hit_ev": hit,
            "optimal": int(hit > stand),
        }
        for name, probs in probabilities.items():
            row[name] = int(probs[i] > 0.5)
            row[name + "_p_hit"] = float(probs[i])
        rows.append(row)
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        name: {
            key: sum(
                row[name] == row["optimal"]
                for row in rows
                if soft is None or row["soft"] == soft
            )
            for key, soft in [("all", None), ("hard", 0), ("soft", 1)]
        }
        for name in probabilities
    }


@torch.no_grad()
def probabilities(policy):
    logp, _, _ = policy.evaluate(STATES, [1] * len(STATES))
    return logp.exp().tolist()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", default="codebook.csv")
    args = parser.parse_args()
    results = {}
    for path in args.paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("rules", "basic") != "basic":
            parser.error("the 280-state reference applies only to --rules basic")
        policy = BlackjackTransformer(causal=data.get("architecture") == "causal")
        policy.load_state_dict(data.get("state", data))
        results[path.stem] = probabilities(policy.eval())
    print(compare(results, args.output))
    for name, probs in results.items():
        win, reward = exact_outcome(probs)
        print(f"{name} exact_win={win:.6f} exact_return={reward:.6f}")
