"""Local paired experiment on naturally reached leads. No guide or policy updates."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_counterfactual import (
    Continuation,
    finish,
    load,
    predict,
    replay,
)
from experiments.dalmuti_opportunity_features import latent
from vlm_rl.envs.dalmuti import JESTER, Action, DalmutiGame


def contrast(obs):
    """Hold the number of natural cards fixed. Exclude immediately finishing hands."""
    count = obs.hand.count(12)
    if (
        obs.table
        or count < 2
        or obs.hand.count(JESTER) != 1
        or len(obs.hand) < count + 3
    ):
        return None
    natural = (12,) * count
    moves = [Action("play", natural), Action("play", natural + (JESTER,))]
    if not all(m in obs.choices for m in moves):
        return None
    return tuple(obs.choices.index(m) for m in moves)


def leads(model, seeds):
    """Take at most the first eligible decision per independent six-seat PPO deal."""
    active = [(s, DalmutiGame(6, seed=s), Random(s ^ 0xD3A1)) for s in seeds]
    found = {}
    while active:
        waiting = []
        for seed, game, rng in active:
            while game.turn is not None and len(game.choices) == 1:
                game.play(0)
            if game.turn is None:
                continue
            if contrast(game.observe(game.turn)) is not None:
                found[seed] = game
            else:
                waiting.append((seed, game, rng))
        active = waiting
        states = [g.observe(g.turn) for _, g, _ in active]
        for (_, game, rng), (p, _) in zip(active, predict(model, states), strict=True):
            game.play(rng.choices(range(len(p)), p)[0])
    return sorted(found.items())


def measure(model, seed, game, draws, offset=0):
    obs = game.observe(game.turn)
    actions = contrast(obs)
    p, _ = next(predict(model, [obs]))
    base = 2**55 + (seed << 12) + offset
    paths = [Continuation(game, a, base + i) for a in actions for i in range(draws)]
    finish(model, paths)
    z, moves = latent(model, [obs])
    return {
        "seed": seed,
        "offset": offset,
        "hand": obs.hand,
        "sizes": obs.sizes,
        "seat": obs.seat,
        "finished": len(obs.finished),
        "history": len(obs.history),
        "probabilities": [p[a] for a in actions],
        "keep": [x.rank() for x in paths[:draws]],
        "spend": [x.rank() for x in paths[draws:]],
        "state": z[0].tolist(),
        "actions": moves[0].tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Audit the original 35/4 separately."
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--deals", type=int, default=64)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--draw-offset", type=int, default=0)
    args = parser.parse_args()
    if (
        args.draws < 1
        or args.draw_offset < 0
        or args.draws + args.draw_offset > 4096
        or args.deals < 1
        or args.offset < 0
    ):
        parser.error("invalid experiment size")
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    if args.source:
        original = next(
            r for r in replay(model, args.source) if (r.deal, r.turn) == (34, 3)
        )
        cases = [(0, original.game)]
    else:
        start = 2**38 + args.offset
        cases = leads(model, range(start, start + args.deals))
    print("eligible", len(cases), flush=True)
    with args.out.open("w") as f:
        for i, (seed, game) in enumerate(cases):
            row = measure(model, seed, game, args.draws, args.draw_offset)
            print(json.dumps(row), file=f, flush=True)
            print(
                i + 1,
                seed,
                sum(row["keep"]) / args.draws,
                sum(row["spend"]) / args.draws,
                flush=True,
            )
