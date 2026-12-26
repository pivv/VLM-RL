"""CPU benchmark of seat-visible features on recorded, non-forced discard offers."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter, thread_time

import numpy as np
import torch

from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.env import Choice, PublicMove
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE, MahjongPolicy
from vlm_rl.envs.mahjong.prospects import discard_routes, visible_tiles
from vlm_rl.envs.mahjong.shape import _available, distance


def samples(root, n):
    offers = []

    def inspect(t, row):
        if not row["forced"] and t.choices[0].kind == "discard":
            offers.append(t.observation)

    for file in sorted(root.glob("*-web.json"))[:4]:
        raw = json.loads(file.read_text())
        seed = raw["match"]["seed"]
        play_match(
            Table((), seed, 169),
            seed,
            0,
            raw["moves"],
            None,
            None,
            inspect_move=inspect,
        )
    return Random(1222).sample(offers, n)


def quotes(obs, choices, faces):
    # Score only the requested follow-ups, including their own furiten.
    rows = yd.features(
        replace(obs, choices=choices), np.ones((len(choices), 1)), faces, plans=True
    )
    return {
        int(r[yd.PARENT]) - 1: (int(r[yd.RON_WIDTH + 1]), int(r[yd.TSUMO_WIDTH + 1]))
        for r in rows
    }, int(rows[:, yd.POINTS].max()) * 100


def next_draw(obs, *, score=True):
    """Offline sensitivity check, one extra self draw with no intervening calls.

    Enumerate dama discards only. Red fives split for value. No simulation of
    other seats, the wall, a riichi lock, or the probability of reaching a draw.
    A best reachable quote is not a return. Separate maxima may use different plays.
    """
    if obs.seats[obs.seat].reached or obs.remaining < 4:
        return None
    faces = PLAIN_FACE if obs.game_type & 2 else FACE
    first = {faces[c.tiles[0]]: c for c in obs.choices if c.kind == "discard"}
    seen = visible_tiles(obs)
    unseen = Counter(faces[i] for i in range(136) if i not in seen)
    draws = {faces[i]: i for i in range(136) if i not in seen}
    vis = list(yd._counts(seen))
    out = Counter(discards=len(first))
    states = {}

    def evaluate(hand):
        counts = yd._counts(hand)
        if counts not in states:
            states[counts] = distance(counts)
        return states[counts]

    for action in first.values():
        throw = action.tiles[0]
        hand = tuple(t for t in obs.hand if t != throw)
        shanten, useful = evaluate(hand)
        old_width = _available(useful, vis)[1]
        base_points = quotes(obs, (action,), faces)[1] if score and shanten == 0 else 0
        for token, tile in draws.items():
            face = tile // 4
            out["draws"] += 1
            if useful & (1 << face):
                out["improve"] += 1
                continue
            new = (*hand, tile)
            vis[face] += 1
            ready = []
            widest = 0
            for drop in {faces[t]: t for t in hand}.values():
                d, mask = evaluate([t for t in new if t != drop])
                if d != shanten:
                    continue
                widest = max(widest, _available(mask, vis)[1])
                if d == 0:
                    ready.append(Choice("discard", (drop,)))
            vis[face] -= 1
            if widest > old_width:
                out["wider_draws"] += 1
                out["wider_copies"] += unseen[token]
            if score and ready:
                move = PublicMove(obs.seat, "discard", (throw,))
                me = obs.seats[obs.seat]
                seats = list(obs.seats)
                seats[obs.seat] = replace(me, discards=(*me.discards, throw))
                after = replace(
                    obs,
                    hand=new,
                    seats=tuple(seats),
                    history=(*obs.history, move),
                    drawn=True,
                )
                _, points = quotes(after, tuple(ready), faces)
                out["scored_draws"] += 1
                out["higher_draws"] += int(points > base_points)
    return out


def measure(items, fn, batch=1):
    cpu, wall = [], []
    for item in items:
        begin = perf_counter()
        start = thread_time()
        fn(item)
        cpu.append((thread_time() - start) * 1000 / batch)
        wall.append((perf_counter() - begin) * 1000 / batch)
    return {
        "decisions": len(cpu) * batch,
        "cpu_ms": float(np.mean(cpu)),
        "wall_ms": float(np.mean(wall)),
        "cpu_median": float(np.median(cpu)),
        "cpu_p95": float(np.quantile(cpu, 0.95)),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(1222)
    views = samples(args.root, args.decisions + 16)
    warm, views = views[:16], views[16:]
    cfg = {
        "width": 96,
        "layers": 4,
        "hand_shape": True,
        "architecture": "public_players_forecast_critic",
        "opponent_aux": True,
        "opponent_points": True,
        "opponent_history": True,
        "action_tokens": True,
        "yaku_features": True,
        "tile_safety": True,
        "call_aux": True,
        "structured_aux": True,
        "value_head": "hlgauss",
        "public_layers": 2,
        "critic_layers": 3,
        "separate_public": True,
        "opponent_yaku": True,
        "rank_forecast": True,
    }
    base = MahjongPolicy(**cfg).eval()
    newer = MahjongPolicy(**cfg, tile_context=True).eval()
    base(warm_inputs := base._inputs(warm))
    newer(warm_inputs)
    for obs in warm:
        discard_routes(obs)
    result = {}

    def report(name, stats):
        result[name] = stats
        print(name, stats, flush=True)

    report("Q_encode", measure(views, base.encode))
    report("routes_first", measure(views, discard_routes))
    report("routes_repeat", measure(views, discard_routes))
    inputs = [base._inputs(views[i : i + 16]) for i in range(0, len(views), 16)]
    # Alternate order to reduce frequency/temperature effects.
    for k in range(2):
        for model, label in [(base, "Q"), (newer, "R")][:: 1 if k == 0 else -1]:
            report(f"{label}_forward_{k}", measure(inputs, model, 16))
    if args.search:
        eligible = [
            o for o in views if o.remaining >= 4 and not o.seats[o.seat].reached
        ][: args.search]
        total = Counter()
        report("next_draw", measure(eligible, lambda o: total.update(next_draw(o))))
        report("search_counts", dict(total))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/mj-arena-mahjax"))
    p.add_argument("--decisions", type=int, default=256)
    p.add_argument("--search", type=int, default=16)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (
        args.decisions <= 0
        or args.decisions % 16
        or not 0 <= args.search <= args.decisions
    ):
        p.error("use a positive multiple of 16 with 0 <= search <= decisions")
    run(args)
