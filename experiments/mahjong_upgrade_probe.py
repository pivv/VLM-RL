"""Public-only hand changes. Compare structural paths with actual score quotes.

Keep the table, counters and rivals' scores fixed. Assume the next draw arrives,
no new calls, no declarations and no new indicators. No attempt to play out
the deal or predict a player's choice of discard.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_changes import TRACK, approaches
from experiments.mahjong_observer_fit import samples
from experiments.mahjong_path_exposure import decisions
from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import overtake, placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE, encode
from vlm_rl.envs.mahjong.prospects import visible_tiles
from vlm_rl.envs.mahjong.shape import distance


def physical(tiles, faces):
    return {faces[t]: t for t in tiles}.values()


def improvements(v, first, visible, melds, need, chasing):
    """Enumerate available switches for a fixed non-declaration discard."""
    faces = PLAIN_FACE if v.game_type & 2 else FACE
    holding = [t for t in v.hand if t != first]
    old = set(waits(yd._counts(holding)))
    river = {t // 4 for t in v.seats[v.seat].discards} | {first // 4}
    board = yd._preview(v, melds, False)
    cache = {}

    def assess(cards, river, seen, waiting):
        values = np.zeros(3, dtype=int)
        base = np.zeros(yd.WIDTH, dtype=int)
        base[yd.FURITEN] = not river.isdisjoint(waiting)
        for row in yd._quotes(base, board, v, cards, waiting, seen, faces):
            i = 2 if row[yd.MODE] == yd.TSUMO else 0
            values[i] = max(values[i], row[yd.POINTS] * 100)
        values[1] = values[0]
        return values

    now = assess(holding, river, visible, old)
    # A threshold may be zero when deposits alone cover the gap. We still
    # need a legal win and cannot treat a missing score as a successful one.
    blocked = ((now < need) | (now == 0)) & chasing[:, None]
    unreachable = blocked.all(1)
    dead = all(t in visible for f in old for t in range(f * 4, f * 4 + 4))
    result = Counter(
        ready=1, dead=int(dead), no_quote=int(not now.any()), blocked=int(blocked.any())
    )
    upgraded = np.zeros_like(blocked)
    live = legal = better = False
    for draw in physical(
        (t for t in range(136) if t not in visible and t // 4 not in old), faces
    ):
        seen = visible | {draw}
        for cut in physical(holding, faces):
            if faces[cut] == faces[draw]:
                continue
            after = [t for t in holding if t != cut] + [draw]
            key = yd._counts(after)
            if key not in cache:
                cache[key] = waits(key)
            current = cache[key]
            if not any(t not in seen for f in current for t in range(f * 4, f * 4 + 4)):
                continue
            live = True
            score = assess(after, river | {cut // 4}, seen, current)
            legal |= bool(score.any())
            better |= bool((score > now).any())
            upgraded |= blocked & (score > 0) & (score >= need)
    result.update(
        dead_to_live=int(dead and live),
        dead_to_legal=int(dead and legal),
        no_quote_to_legal=int(not now.any() and legal),
        higher=int(better),
        unreachable=int(unreachable.any()),
        new_rival=int((unreachable & upgraded.any(1)).any()),
        priced_unreachable=int(now.any() and unreachable.any()),
        priced_new_rival=int(now.any() and (unreachable & upgraded.any(1)).any()),
        new_cross=int(upgraded.any()),
        direct=int(upgraded[:, 0].any()),
        third=int(upgraded[:, 1].any()),
        tsumo=int(upgraded[:, 2].any()),
    )
    return result


def run(folder, arena, stride):
    keys = sorted({r[4][:2] for r in samples(folder, True)})
    totals = Counter()
    paths = Counter()
    elapsed = []
    priced = []
    for key in keys:
        for v, *_ in decisions(arena, *key, stride):
            if v.seats[v.seat].reached or v.remaining < 5:
                continue
            tiles = {c.tiles[0] for c in v.choices if c.kind == "discard"}
            if not tiles:
                continue
            visible = visible_tiles(v)
            left = [4 - n for n in yd._counts(visible)]
            before = yd._counts(v.hand)
            melds = [(kind, group) for kind, _, _, group in v.seats[v.seat].melds]
            packed = er.pack_melds(melds)
            winds = ((v.seat - v.dealer) % 4, v.round_index // 4)
            # The per-discard columns are already in the policy input.
            baseline = er.routes(before, packed, *winds)[:, TRACK]
            options = {}
            for cut in sorted({t // 4 for t in tiles}):
                h = list(before)
                h[cut] -= 1
                s, mask = distance(h)
                options[cut] = (tuple(h), s, mask)
            near = [
                f for f in options if ((baseline[f] >= 1) & (baseline[f] <= 2)).any()
            ]
            start = perf_counter()
            counts = {
                f: approaches(options[f][0], packed, winds, left, options[f][2])
                for f in near
            }
            elapsed.append((perf_counter() - start) * 1e3)
            paths["views"] += 1
            paths["evaluated"] += bool(near)
            for j, name in enumerate(er.FAMILIES[TRACK]):
                tied = {}
                for f, (width, overlap) in counts.items():
                    if not 1 <= baseline[f, j] <= 2:
                        continue
                    k = (int(baseline[f, j]), options[f][1])
                    tied.setdefault(k, set()).add(int(width[j]))
                paths[name + "_near"] += bool(tied)
                paths[name + "_diff"] += any(len(x) > 1 for x in tied.values())
                paths[name + "_outside"] += any(
                    1 <= baseline[f, j] <= 2 and w[j] > o[j]
                    for f, (w, o) in counts.items()
                )
            ready = [
                t
                for t in physical(tiles, PLAIN_FACE if v.game_type & 2 else FACE)
                if options[t // 4][1] == 0
            ]
            if not ready:
                continue
            state = torch.from_numpy(encode(v).state[None])
            need, chasing = overtake.requirements(placement.overtake_thresholds(state))
            start = perf_counter()
            for first in ready:
                totals.update(
                    improvements(
                        v, first, visible, melds, need[0].numpy(), chasing[0].numpy()
                    )
                )
            priced.append((perf_counter() - start) * 1e3)

    def times(values):
        return {
            "views": len(values),
            "mean_ms": float(np.mean(values)),
            "p95_ms": float(np.percentile(values, 95)),
        }

    return {
        "matches": len(keys),
        "stride": stride,
        "paths": paths,
        "path_time": times(elapsed),
        "unchanged_riichi_status": totals,
        "switch_time": times(priced),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arena", type=Path)
    parser.add_argument("--stride", type=int, default=4)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
