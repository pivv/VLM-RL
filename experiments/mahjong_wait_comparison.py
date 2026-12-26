"""Paired first-discard intervention followed by the same frozen policy to round end."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import wall_id
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_yakuman import initial_table, scenarios, yakuman_discards


def openings(seed, kind, policy):
    """Change only East's discard. Hold riichi fixed, even if the model declines."""
    _, faces, middle = next(x for x in scenarios(seed) if x[0] == kind)
    left, right = [initial_table(seed, faces) for _ in range(2)]
    assert wall_id(left) == wall_id(right)
    assert (middle in yakuman_discards(left)) == (kind == "suuankou")
    logits, _ = policy(policy._inputs([left.observation]))
    actions = left.choices
    all_actions = choose_greedy(actions, logits[0], policy)
    sides = [i for i, c in enumerate(actions) if abs(c.tiles[0] // 4 - middle) == 1]
    side = actions[
        sides[choose_greedy([actions[i] for i in sides], logits[0, sides], policy)]
    ].tiles[0]
    for t, central in ((left, True), (right, False)):
        index = next(
            i
            for i, c in enumerate(actions)
            if c.kind == "riichi"
            and (c.tiles[0] // 4 == middle if central else c.tiles[0] == side)
        )
        t.play(index)
    return left, right, actions[all_actions].tiles[0] == side


@torch.inference_mode()
def finish_rounds(policy, tables, *, inspect=None):
    """Run independent frozen greedy continuations through settlement."""
    active = list(tables)
    while active:
        multi = []
        for t in active:
            if len(t.choices) == 1:
                t.play(0)
            else:
                multi.append(t)
        if multi:
            logits, _ = policy(policy._inputs([t.observation for t in multi]))
            for t, row in zip(multi, logits, strict=True):
                if inspect is not None:
                    inspect(t)
                t.play(choose_greedy(t.choices, row[: len(t.choices)], policy))
        active = [t for t in active if t.phase == "play"]


@torch.inference_mode()
def compare(policy, count, start, batch=32):
    if count < 1 or batch < 1:
        raise ValueError("expected positive pair and batch counts")
    summary = {}
    for kind in ("suuankou", "sequence_control"):
        groups = {"middle": Counter(), "side": Counter()}
        paired = []
        preferred = 0
        for lo in range(start, start + count, batch):
            tables = {}
            for seed in range(lo, min(start + count, lo + batch)):
                left, right, chose_side = openings(seed, kind, policy)
                tables[seed, "middle"], tables[seed, "side"] = left, right
                preferred += int(chose_side)
            finish_rounds(policy, tables.values())
            for (_, arm), t in tables.items():
                wins = t.result["wins"]
                stats = groups[arm]
                stats["delta"] += t.result["delta"][0]
                stats["wins"] += sum(w["seat"] == 0 for w in wins)
                stats["yakuman"] += sum(
                    w["seat"] == 0 and bool(w["yakuman"]) for w in wins
                )
                stats["deal_in"] += any(w.get("from") == 0 for w in wins)
            for seed in range(lo, min(start + count, lo + batch)):
                paired.append(
                    tables[seed, "middle"].result["delta"][0]
                    - tables[seed, "side"].result["delta"][0]
                )
        for group in groups.values():
            group["avg_delta"] = group["delta"] / count
        rng = np.random.default_rng(2956)
        # Resample whole wall pairs, keeping the two outcomes together.
        boot = np.concatenate(
            [rng.choice(paired, size=(100, count)).mean(axis=1) for _ in range(100)]
        )
        summary[kind] = {
            "pairs": count,
            "preferred_side": preferred,
            **groups,
            "mean_difference": float(np.mean(paired)),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1000090000)
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(load(args.checkpoint), args.count, args.start), indent=2))
