"""Re-test opening contrasts on the realized deal and on compatible hidden deals."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_counterfactual import Continuation, finish, load, predict
from experiments.dalmuti_joker_pairs import contrast, leads
from vlm_rl.envs.dalmuti import DECK, JESTER, Action, DalmutiGame


def before_second_tax(obs, rng):
    """Only the first leader of a standard six-seat deal, with one pre-tax Joker."""
    if (
        obs.history
        or obs.table
        or obs.seat != obs.order[0]
        or len(obs.order) != 6
        or len(obs.received) != 2
        or len(obs.given) != 2
        or obs.total_hands != 1
        or obs.stripped
    ):
        raise ValueError("expected a standard initial lead after tax")
    own = list(obs.hand)
    for v in obs.received:
        own.remove(v)
    own.extend(obs.given)
    # One Joker here rules out any preceding revolution decision.
    if own.count(JESTER) != 1:
        raise ValueError("unsupported revolution history")
    rest = list(DECK)
    for v in own:
        rest.remove(v)
    # Uniform physical-card deals conditional on the last player's two lowest
    # cards. No private opponent information is read from the original game.
    for _ in range(100000):
        rng.shuffle(rest)
        if tuple(sorted(rest[:13])[:2]) == obs.received:
            break
    else:
        raise ValueError("could not sample a compatible tribute")
    game = DalmutiGame(6, seed=0)
    game.order = obs.order
    game.hands[obs.seat] = tuple(sorted(own))
    game.hands[obs.order[-1]] = tuple(sorted(rest[:13]))
    offset = 13
    for seat in obs.order[1:-1]:
        n = obs.sizes[seat]
        game.hands[seat] = tuple(sorted(rest[offset : offset + n]))
        offset += n
    game._ask_tax(0)
    game.play(game.choices.index(Action("tax", obs.given)))
    return game


def compatible(model, obs, seed, draws):
    rng = Random(seed)
    games = [before_second_tax(obs, rng) for _ in range(draws)]
    for game, (p, _) in zip(
        games, predict(model, [g.observe(g.turn) for g in games]), strict=True
    ):
        game.play(rng.choices(range(len(p)), p)[0])
        if game.observe(game.turn) != obs:
            raise ValueError("changed information set")
    return games


def compare(model, games, base):
    obs = games[0].observe(games[0].turn)
    out = {}
    for label, action in zip(("keep", "spend"), contrast(obs), strict=True):
        paths = [Continuation(g, action, base + j) for j, g in enumerate(games)]
        finish(model, paths)
        out[label] = [p.rank() for p in paths]
    return out


def openings(model, folder, offset):
    """Audit all supported initial leads in one shard, including uneventful cases."""
    with (folder / f"joker-{offset}.jsonl").open() as f:
        seeds = [r["seed"] for r in map(json.loads, f) if r["history"] == 0]
    with (folder / f"joker-hidden-{offset}.jsonl").open("w") as f:
        for seed, game in leads(model, seeds):
            o = game.observe(game.turn)
            if JESTER in o.given or JESTER in o.received:
                continue
            start = 2**55 + (seed << 12)
            games = compatible(model, o, start + 2048, 96)
            result = compare(model, games, start + 2304)
            print(json.dumps(dict(result, seed=seed, hand=o.hand)), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--shard", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    if args.shard is not None:
        openings(model, args.out, args.shard)
        raise SystemExit
    _, game = leads(model, [args.seed])[0]
    obs = game.observe(game.turn)
    base = 2**55 + (args.seed << 12)
    fixed = compare(model, [game] * 128, base + 128)
    games = compatible(model, obs, base + 512, 256)
    varied = compare(model, games, base + 1024)
    record = {
        "seed": args.seed,
        "hand": obs.hand,
        "given": obs.given,
        "received": obs.received,
        "fixed": fixed,
        "varied": varied,
    }
    (args.out / f"joker-opening-{args.seed}.json").write_text(json.dumps(record))
