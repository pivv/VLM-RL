"""Batched tables against a frozen opponent, including multi-deal rank changes."""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti import load_policy
from experiments.dalmuti_league import League, max_card_counts, opponent_probs
from vlm_rl.envs.dalmuti import DalmutiGame


@dataclass
class Match:
    game: DalmutiGame
    learner: int
    rng: Random
    # Social ranks before any revolution, followed by finishing places (1-based).
    places: list[int]

    def play(self, index):
        game = self.game
        number = game.hand_number
        game.play(index)
        if game.turn is None or game.hand_number != number:
            order = game.finished if game.turn is None else game.order
            self.places.append(order.index(self.learner) + 1)


@torch.no_grad()
def matches(
    policy,
    opponent,
    deals,
    hands,
    *,
    decide=None,
    on_decision=None,
    on_forced=None,
    sample_opponent_slots=False,
):
    """deals = (seed, player count, zero-based initial social position).

    Advance each table to its next learner decision. Opponent actions use a
    per-table RNG, independent of the policy and batching. A forced move has
    probability one. An optional batched sampler receives stable table indices
    and the same public observations as the ordinary actor. A frozen League
    assigns generations to player identities for the entire series.
    on_decision observes a live table before the learner acts. Copy it to retain it.
    on_forced receives the learner's single-choice turns skipped by the sampler.
    sample_opponent_slots uses training's per-table slot draws instead of marginal logits.
    """
    tables = []
    lineups = []
    max_seats = []
    for seed, players, position in deals:
        game = DalmutiGame(players, seed=seed, hands=hands)
        role = None
        if isinstance(opponent, League):
            lineups.append(opponent.lineup(seed, players, game.order[position]))
            role = opponent.max_cards_seat(seed, players, game.order[position])
        max_seats.append(role)
        tables.append(
            Match(game, game.order[position], Random(seed ^ 0xDA1), [position + 1])
        )
    indices = {id(t): i for i, t in enumerate(tables)}
    goals = [{} for _ in tables]
    active = tables
    while active:
        waiting = active
        while waiting:
            bots = []
            for t in waiting:
                g = t.game
                while g.turn is not None and len(g.choices) == 1:
                    if on_forced is not None and g.turn == t.learner:
                        on_forced(indices[id(t)], g.observe(t.learner))
                    t.play(0)
                if g.turn is not None and g.turn != t.learner:
                    bots.append(t)
            if bots and opponent is None:
                for t in bots:
                    t.play(t.rng.randrange(len(t.game.choices)))
            elif bots:
                batches = {}
                for t in bots:
                    i = indices[id(t)]
                    obs = t.game.observe(t.game.turn)
                    actor = opponent
                    if lineups:
                        actor = opponent.models[lineups[i][obs.seat]]
                    counts = max_card_counts(obs) if obs.seat == max_seats[i] else ()
                    if hasattr(actor, "opponent_input"):
                        actor, obs = actor.opponent_input(obs, t.rng, goals[i])
                    batches.setdefault(actor, []).append((t, obs, counts))
                for actor, batch in batches.items():
                    group, inputs, counts = zip(*batch, strict=True)
                    streams = [t.rng for t in group] if sample_opponent_slots else None
                    weights = opponent_probs(actor, inputs, streams, counts)
                    for t, probs in zip(group, weights, strict=True):
                        t.play(t.rng.choices(range(len(probs)), weights=probs)[0])
            waiting = bots
        active = [t for t in active if t.game.turn is not None]
        if not active:
            break
        if on_decision is not None:
            for t in active:
                on_decision(indices[id(t)], t.game)
        obs = [t.game.observe(t.learner) for t in active]
        actions = (
            [a for a, _, _ in policy.act_batch(obs)]
            if decide is None
            else decide([indices[id(t)] for t in active], obs)
        )
        for t, index in zip(active, actions, strict=True):
            t.play(index)
    return tables


def stats(tables):
    """Ratios across deals, plus streaks conditional on starting position."""
    results = [t.places for t in tables]
    pairs = [(a, b) for r in results for a, b in itertools.pairwise(r)]
    top = [r for r in results if r[0] == 1]
    challengers = [r for r in results if r[0] != 1]
    low = [t.places for t in tables if t.places[0] == t.game.players]
    after_win = [b for r in results for a, b in itertools.pairwise(r[1:]) if a == 1]

    def rate(xs):
        xs = list(xs)
        return fmean(xs) if xs else None

    return {
        "series": len(tables),
        "hands": len(results[0]) - 1,
        "first": rate(b == 1 for _, b in pairs),
        "mean_place": fmean(b for _, b in pairs),
        "score": rate(
            (t.game.players - p) / (t.game.players - 1)
            for t in tables
            for p in t.places[1:]
        ),
        "score_by_players": {
            n: rate(
                (n - p) / (n - 1)
                for t in tables
                if t.game.players == n
                for p in t.places[1:]
            )
            for n in sorted({t.game.players for t in tables})
        },
        "first_by_start": {
            k: rate(r[1] == 1 for r in results if r[0] == k)
            for k in sorted({r[0] for r in results})
        },
        "top_starts": len(top),
        "first_from_top": rate(r[1] == 1 for r in top),
        "non_top_starts": len(challengers),
        "reached_first_by_hand": [
            rate(1 in r[1 : i + 1] for r in challengers)
            for i in range(1, len(results[0]))
        ],
        "swept_from_top": rate(all(p == 1 for p in r[1:]) for r in top),
        "defenses": len(after_win),
        "defend_after_win": rate(p == 1 for p in after_win),
        "bottom_starts": len(low),
        "promoted_from_bottom": rate(1 in r[1:] for r in low),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument(
        "--opponent",
        type=Path,
        help="Frozen checkpoint. Uses uniform legal moves if omitted.",
    )
    p.add_argument("--players", choices=["mixed", "4", "5", "6", "7", "8"], default="6")
    p.add_argument("--hands", type=int, default=3)
    p.add_argument("--series", type=int, default=120)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if min(args.series, args.hands, args.batch) < 1:
        p.error("all counts must be positive")
    torch.set_num_threads(2)
    bot = load_policy(args.opponent, args.device) if args.opponent else None
    for path in args.models:
        policy = load_policy(path, args.device)
        torch.manual_seed(777)
        tables = []
        for i in range(0, args.series, args.batch):
            deals = []
            for j in range(i, min(i + args.batch, args.series)):
                mix = args.players == "mixed"
                n = 4 + j % 5 if mix else int(args.players)
                position = (j // 5 if mix else j) % n
                deals.append((2**34 + j, n, position))
            tables.extend(matches(policy, bot, deals, args.hands))
        print(
            json.dumps(
                {
                    "policy": str(path),
                    "opponent": str(args.opponent or "random"),
                    "players": args.players,
                    **stats(tables),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
