"""Collect matched action choices from autonomous PPO; no Astra labels or teacher forcing."""

import argparse
from copy import deepcopy
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_counterfactual import Continuation, finish, predict
from experiments.dalmuti_goal_eval import Sampler, load
from experiments.dalmuti_match import matches


def families(obs):
    """Same rank on the lead, with optional variations in size or Joker use."""
    if obs.table or obs.choices[0].kind != "play":
        return []
    groups = {}
    for i, a in enumerate(obs.choices):
        groups.setdefault(a.cards[0], []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def collect(model, start, count, draws):
    lineup = [
        (2**42 + j, 4 + j % 5, (j // 5) % (4 + j % 5))
        for j in range(start, start + count)
    ]
    states = []

    def capture(i, game):
        if families(game.observe(game.turn)):
            states.append((start + i, deepcopy(game)))

    player = Sampler(model, "policy", [s for s, _, _ in lineup])
    matches(None, model, lineup, 1, decide=player, on_decision=capture)
    rows = []
    for k in range(0, len(states), 24):
        chunk = states[k : k + 24]
        obs = [game.observe(game.turn) for _, game in chunk]
        branches = []
        for j, ((deal, game), o, (p, _)) in enumerate(
            zip(chunk, obs, predict(model, obs), strict=True)
        ):
            base = 2**57 + (deal << 24) + ((j + k) << 10)
            rng = Random(base ^ 0xC31)
            # Sample a legal family in proportion to current mass, then explore
            # uniformly within it. Neither size nor resource use is a target.
            groups = families(o)
            group = rng.choices(groups, [sum(p[i] for i in g) for g in groups])[0]
            a, b = rng.sample(group, 2)
            paths = [
                Continuation(game, move, base + r)
                for move in (a, b)
                for r in range(draws)
            ]
            branches.append((deal, o, a, b, paths))
        finish(model, [x for *_, group in branches for x in group])
        for deal, o, a, b, paths in branches:
            ranks = [x.rank() for x in paths]
            rows.append((deal, o, a, b, ranks[:draws], ranks[draws:]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--draws", type=int, default=2)
    args = p.parse_args()
    if args.offset < 0 or args.count < 1 or not 1 <= args.draws <= 1024:
        p.error("invalid experiment size")
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    rows = []
    for start in range(args.offset, args.offset + args.count, 40):
        rows.extend(
            collect(model, start, min(40, args.offset + args.count - start), args.draws)
        )
        print(start, len(rows), flush=True)
    torch.save(rows, args.out)
