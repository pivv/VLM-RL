"""One draw from a visible hand, including discards that temporarily lose tenpai.

The first pass never chooses a second discard. The audit checks attainable
waits against *all* immediate-tenpai lines after the same draw. Neither pass
uses a wall, opponent hands, future actions or predicted scores.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.mahjong_changes import TRACK
from experiments.mahjong_path_exposure import decisions
from experiments.mahjong_wait_change_probe import branches, tile
from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.prospects import visible_tiles
from vlm_rl.envs.mahjong.shape import distance


def local(hand, draw):
    """A generous local filter relative to any remaining concealed tile."""
    if draw >= 27:
        return bool(hand[draw])
    base = draw // 9 * 9
    return any(hand[max(base, draw - 2) : min(base + 9, draw + 3)])


def options(view):
    h = list(yd._counts(view.hand))
    result = {}
    for cut in sorted({a.tiles[0] // 4 for a in view.choices if a.kind == "discard"}):
        h[cut] -= 1
        result[cut] = (tuple(h), *distance(h))
        h[cut] += 1
    return result


def draw_only(cuts, packed, winds, left):
    """One DP table per discard. Count unseen draws, not future discard choices."""
    live = np.asarray(left)
    faces = np.arange(34, dtype=np.int64)
    result = {}
    for cut, (hand, s, mask) in cuts.items():
        if s != 1:
            continue
        m = er.routes(hand, packed, *winds)[:, TRACK]
        near = (m[34] >= 1) & (m[34] <= 2)
        closer = (m[:34] >= 0) & (m[:34] < m[34]) & near
        recover = ((mask >> faces) & 1).astype(bool)
        result[cut] = (
            int(live @ recover),
            int(live @ (closer.any(1) & ~recover)),
            int(live @ (closer.any(1) & recover)),
        )
    return result


def wait_lines(cuts, left, river):
    """Audit all 34 faces. Only shanten-improving draws can restore tenpai.

    A winning shape on a ready line excludes that draw from comparisons
    even if the actual hand would have no yaku. Furiten is kept separate.
    """
    ready = {i: h for i, (h, s, _) in cuts.items() if s == 0}
    now = {i: waits(h) for i, h in ready.items()}
    win = {w for faces in now.values() for w in faces}
    old_best = max(sum(left[w] for w in faces) for faces in now.values())
    keep = defaultdict(int)
    recover = {}
    wider = remote = False
    for first, (hand, s, mask) in cuts.items():
        if s > 1:
            continue
        draws = [d for d in range(34) if left[d] and (not s or mask >> d & 1)]
        for draw, lines in branches(hand, left, river | {first}, draws):
            if not s:
                if draw in now[first]:
                    continue
                # Tsumogiri retains the old wait. Compare the sacrifice with
                # the strongest ready line even if that line is furiten.
                base = sum(left[w] for w in now[first])
                best = max((l.copies for l in lines), default=0)
                keep[draw] = max(keep[draw], base, best)
                if best > base:
                    wider = True
                    remote |= not local(hand, draw)
            elif draw not in win and lines:
                line = max(lines, key=lambda l: (l.copies, not l.river_conflict))
                recover[first, draw] = line
    better = {
        pair: line for pair, line in recover.items() if line.copies > keep[pair[1]]
    }
    return old_best, wider, remote, keep, recover, better


def run(arena, matches):
    files = sorted(
        p for p in arena.glob("*-[01].json") if int(p.stem.split("-")[0]) % 5 == 4
    )[:matches]
    counts = Counter()
    times = defaultdict(list)
    example = None
    for path in files:
        seed, side = map(int, path.stem.split("-"))
        for v, _, deal, *_ in decisions(arena, seed, side, 1):
            me = v.seats[v.seat]
            if me.reached or v.remaining < 5:
                continue
            cuts = options(v)
            if not cuts:
                continue
            counts["eligible"] += 1
            if not any(s == 0 for _, s, _ in cuts.values()):
                continue
            counts["ready"] += 1
            left = [4 - x for x in yd._counts(visible_tiles(v))]
            river = {t // 4 for t in me.discards}
            packed = er.pack_melds([(k, g) for k, _, _, g in me.melds])
            winds = ((v.seat - v.dealer) % 4, v.round_index // 4)
            # Build the same pre-discard table as WQ, outside additional cost.
            er.routes(yd._counts(v.hand), packed, *winds)
            start = perf_counter()
            summary = draw_only(cuts, packed, winds, left)
            mid = perf_counter()
            old, wider, remote, keep, back, better = wait_lines(cuts, left, river)
            end = perf_counter()
            times["draw_only"].append((mid - start) * 1000)
            times["wait_audit"].append((end - mid) * 1000)
            counts["one_offered"] += bool(summary)
            counts["one_actions"] += len(summary)
            counts["recover"] += any(r for r, _, _ in summary.values())
            counts["near_yaku_only"] += any(a for _, a, _ in summary.values())
            counts["joint_draw"] += any(b for _, _, b in summary.values())
            counts["ready_widen"] += wider
            counts["widen_outside_local"] += remote
            counts["wider_than_now"] += any(l.copies > old for l in back.values())
            counts["wider_same_draw"] += bool(better)
            counts["wider_same_draw_clean"] += any(
                not l.river_conflict for l in better.values()
            )
            if example or packed:
                continue
            for (first, d), line in better.items():
                if line.river_conflict or keep[d] < 1 or line.copies - keep[d] < 3:
                    continue
                example = {
                    "seed": seed,
                    "side": side,
                    "deal": deal,
                    "seat": v.seat,
                    "hand": sorted(t // 4 for t in v.hand),
                    "left": left,
                    "river": sorted(river),
                    "first": tile(first),
                    "draw": tile(d),
                    "draw_copies": left[d],
                    "second": tile(line.cut),
                    "ready_cuts": [tile(f) for f, (_, s, _) in cuts.items() if not s],
                    "best_now": old,
                    "best_ready_after_draw": keep[d],
                    "waits": {tile(w): left[w] - int(w == d) for w in line.faces},
                    "width": line.copies,
                }
                break
    return {
        "matches": len(files),
        "counts": counts,
        "example": example,
        "ms": {
            k: {"mean": np.mean(v), "p95": np.percentile(v, 95)}
            for k, v in times.items()
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arena", type=Path)
    ap.add_argument("--matches", type=int, default=20)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2, allow_nan=False))
