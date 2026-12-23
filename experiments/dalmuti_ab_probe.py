"""Probe the number of twelves visible to each frozen A/B representation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_count_probe import readout, stats
from experiments.dalmuti_goal_eval import load
from vlm_rl.envs.dalmuti import JESTER, Action, DalmutiGame


def openings(n, start):
    # Unexchanged hands, no revolution. Each deal contributes one observation.
    for i in range(n):
        game = DalmutiGame(4 + i % 5, seed=start + i, first_revolution=True)
        if game.choices[0].kind == "decline":
            game.play(0)
        yield game.observe(game.turn)


@torch.inference_mode()
def extract(model, obs):
    """Use the same frozen forward pass as PPO, before legal-action masking."""
    blocks = {}

    def save_first(module, args, output):
        blocks["first"] = output

    handle = model.towers.first.register_forward_hook(save_first)
    results = []
    try:
        for start in range(0, len(obs), 50):
            batch = obs[start : start + 50]
            inputs = model._inputs(batch)
            actor, critic, gates = model.representations(inputs)
            ranks = inputs.hand[..., 0]
            # Take one copy per hand so five twelves do not count five times.
            cards = blocks["first"][:, -ranks.size(1) :]
            held = ranks.eq(12)
            card = cards[torch.arange(len(batch)), held.long().argmax(-1)]
            results.append(
                {
                    "copies": held.sum(-1),
                    "first_card": card,
                    "gates": gates,
                    "actor": model.actor[0](actor),
                    "critic": critic,
                }
            )
    finally:
        handle.remove()
    return {k: torch.cat([r[k] for r in results]) for k in results[0]}


@torch.inference_mode()
def probe(model, train, test):
    old, new = extract(model, train), extract(model, test)
    # Matched support for every representation, including the card itself.
    a, b = old["copies"] > 0, new["copies"] > 0
    y, z = old["copies"][a].float(), new["copies"][b].float()
    report = {}
    for key in ("first_card", "gates", "actor", "critic"):
        pred = readout(old[key][a], y, new[key][b])
        report[key] = {
            "present": stats(z, pred),
            "five_plus": stats(z[z >= 5], pred[z >= 5]),
        }
    report["train_mode"] = stats(z, y.mode().values.expand_as(z))
    rng = Random(491)
    max_tv = max_value = 0
    for i in range(0, len(test), 50):
        group = test[i : i + 50]
        shuffled = [
            replace(o, hand=tuple(rng.sample(o.hand, len(o.hand)))) for o in group
        ]
        logits, values = model(model._inputs(group + shuffled))
        p, q = logits.softmax(-1).chunk(2)
        v, w = values.chunk(2)
        max_tv = max(max_tv, float((p - q).abs().sum(-1).max()) / 2)
        max_value = max(max_value, float((v - w).abs().max()))
    report.update(max_shuffle_tv=max_tv, max_shuffle_value_delta=max_value)
    # Compare within-rank odds, holding the state and the two sizes fixed.
    pairs = [
        o
        for o in test
        if JESTER not in o.hand and o.hand.count(11) == 2 and o.hand.count(12) == 5
    ]
    if pairs:
        logits, _ = model(model._inputs(pairs))
        odds = []
        for row, o in zip(logits, pairs, strict=True):
            odds.append(
                [
                    (
                        row[o.choices.index(Action("play", (r, r)))]
                        - row[o.choices.index(Action("play", (r,)))]
                    )
                    .exp()
                    .item()
                    for r in (11, 12)
                ]
            )
        report["pair_vs_single_odds_11_12"] = odds
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("update", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = list(openings(4000, 2**48))
    test = list(openings(1000, 2**49))
    result = {"train": len(train), "test": len(test), "replicas": {}}
    for replica in range(1, 4):
        model = load(args.root / f"ab-{replica}/update-{args.update:08d}.pt")
        result["replicas"][replica] = probe(model, train, test)
    dest = args.root / f"ab-{args.update:08d}"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "counts.json").write_text(json.dumps(result, indent=2))
