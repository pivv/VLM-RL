"""Paired first-decision probe under Tenhou rules. No change to PPO training."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from statistics import mean

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.hands import ORPHANS


def opening(seed, kinds):
    """East has distinct terminal/honor tiles and distinct simples, no pair."""
    if not 9 <= kinds <= 13:
        raise ValueError("expected 9 through 13 terminal/honor types")
    rng = Random(seed)
    orphan = rng.sample(ORPHANS, 13)
    simple = rng.sample([i for i in range(27) if i not in ORPHANS], 5)

    def arrange(wall, _):
        rest = wall.tolist()

        def take(face):
            i = next(i for i, t in enumerate(rest) if t // 4 == face)
            return rest.pop(i)

        # Use the same indicator and first draw across the five shapes on this seed.
        indicator = take(12)
        east = [take(i) for i in orphan[:kinds] + simple[: 13 - kinds]]
        drawn = take(simple[-1])
        wall[:] = [indicator, *east, *rest[:39], drawn, *rest[39:]]

    table = Table((), seed, 169, wall_transform=arrange)
    assert [c.kind for c in table.choices] == ["pass", "yao9"]
    return table


@torch.inference_mode()
def probe(policy, seeds, kinds):
    games = [opening(s, kinds) for s in seeds]
    scores = policy.action_logits([t.observation for t in games])
    abort = scores.softmax(-1)[:, 1].tolist()
    for t in games:
        alternate = deepcopy(t)
        alternate.play(1)
        assert alternate.result["delta"] == [0] * 4
        assert alternate.board.combo == t.board.combo + 1
        assert alternate.board.oya == t.board.oya
        assert alternate.board.reach_stick == t.board.reach_stick
        t.play(0)  # Intervene only at the initial abort/continue choice.
    active = games
    while active:
        logits = policy.action_logits([t.observation for t in active])
        for table, row in zip(active, logits, strict=True):
            table.play(choose_greedy(table.choices, row, policy))
        active = [t for t in active if t.phase == "play"]
    return {
        "offers": len(games),
        "abort_greedy": int((scores.argmax(-1) == 1).sum()),
        "abort_probability": mean(abort),
        "continue_wins": sum(
            any(w["seat"] == 0 for w in t.result["wins"]) for t in games
        ),
        "continue_yakuman": sum(
            any(w["seat"] == 0 and w["yakuman"] for w in t.result["wins"])
            for t in games
        ),
        "continue_mean_points": mean(int(t.result["delta"][0]) for t in games),
        "abort_points": 0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--start", type=int, default=21100)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument(
        "--kinds", type=int, choices=range(9, 14), nargs="+", default=[9, 13]
    )
    args = ap.parse_args()
    if args.count < 1:
        ap.error("positive count required")
    torch.set_num_threads(1)
    player = load(args.checkpoint)
    seeds = range(args.start, args.start + args.count)
    print(json.dumps({k: probe(player, seeds, k) for k in args.kinds}, indent=2))
