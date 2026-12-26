"""Cost and additional information of one more *own* draw. No game lookahead.

A draw here is any unseen face, not a tile from an actual wall. Each line is
structural. Score, yaku and opponent reactions are intentionally left out.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np

from experiments.mahjong_observer_fit import samples
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.shape import _available, _half, _local, distance


class Line(NamedTuple):
    cut: int
    faces: tuple
    copies: int
    river_conflict: bool


def branches(hand, left, river, draws, *, widen=False, preserve=1):
    """For a discarded hand, draw, discard again, count unseen copies.

    By default seek tenpai. For widen=True keep the specified shanten.
    Tsumogiri cannot improve the original shape and is omitted. The next
    discarded tile was already visible, so decrement only the new draw.
    """
    cards = list(hand)
    cuts = [i for i, count in enumerate(cards) if count]
    for draw in draws:
        if not left[draw]:
            continue
        cards[draw] += 1
        lines = []
        for cut in cuts:
            if cut == draw:
                continue
            cards[cut] -= 1
            if widen:
                s, mask = distance(cards)
                faces = (
                    tuple(i for i in range(34) if mask >> i & 1)
                    if s == preserve
                    else ()
                )
            else:
                faces = tuple(waits(cards))
            cards[cut] += 1
            if faces:
                copies = sum(left[i] for i in faces) - int(draw in faces)
                conflict = not widen and (cut in faces or not river.isdisjoint(faces))
                lines.append(Line(cut, faces, copies, conflict))
        cards[draw] -= 1
        yield draw, lines


def measure(candidates, before, left, river, mode, *, preserve=1):
    result = {}
    for cut, mask in candidates.items():
        hand = list(before)
        hand[cut] -= 1
        improving = {i for i in range(34) if mask >> i & 1}
        width = sum(left[i] for i in improving)
        draws = (
            sorted(improving) if mode == "ready" else sorted(set(range(34)) - improving)
        )
        n, quality, clean, changes, upgrades = 0, 0, 0, 0, 0
        for draw, lines in branches(
            hand, left, river | {cut}, draws, widen=mode == "widen", preserve=preserve
        ):
            copies = left[draw]
            best = max((r.copies for r in lines), default=0)
            safe = max((r.copies for r in lines if not r.river_conflict), default=0)
            n += copies
            quality += copies * best
            clean += copies * safe
            if any(r.copies and improving != set(r.faces) for r in lines):
                changes += copies
            if best > width:
                upgrades += copies
        result[cut] = {
            "width": width,
            "kinds": sum(left[i] > 0 for i in improving),
            "mean": quality / max(1, n),
            "clean": clean / max(1, n),
            "changes": changes,
            "upgrades": upgrades,
        }
    return result


def extract(obs):
    # One ordinary candidate per face. Structural waits merge red and plain fives.
    if obs.state[4] or round(float(obs.state[19]) * 70) < 4 or obs.choices[0, 0] != 1:
        return
    shanten = int(obs.outcomes[:, yd.SHANTEN].min())
    if shanten not in (0, 1):
        return
    candidates = {}
    for row in obs.outcomes:
        idx = int(row[yd.PARENT]) - 1
        if row[yd.SHANTEN] != shanten or obs.choices[idx, 1] == 1:
            continue
        face = (int(obs.tokens[obs.choices[idx, 2] - 1, 1]) - 1) % 34
        candidates[face] = sum(
            int(a) << (12 * i)
            for i, a in enumerate(row[yd.EXTENDED_END : yd.EXTENDED_END + 3])
        )
    before = (obs.state[20:54] * 4).astype(int).tolist()
    left = (4 - obs.state[54:88] * 4).astype(int).tolist()
    river = set(np.flatnonzero(obs.wait_codes[0] >> wp.S & 1).tolist())
    return shanten, (candidates, before, left, river)


def tile(i):
    return str(i % 9 + 1) + "mpsz"[i // 9]


def tied_upgrades(candidates, before, left):
    """Same widening test only for ties in both kinds and copies at max width.

    Stop on the first witness. Reversing the order of the two discards gives
    the same final hand and unseen pool. This reuse is for width only.
    """
    visible = [4 - x for x in left]
    widths = {i: _available(mask, visible) for i, mask in candidates.items()}
    widest = max(c for _, c in widths.values())
    cache = {}
    answer = {}
    for i, (kinds, copies) in widths.items():
        if (
            not copies
            or copies < widest
            or list(widths.values()).count((kinds, copies)) < 2
        ):
            continue
        hand = before.copy()
        hand[i] -= 1
        cuts = sorted(
            (j for j, n in enumerate(hand) if n), key=lambda j: j not in candidates
        )
        answer[i] = 0
        for draw, n in enumerate(left):
            if not n or candidates[i] >> draw & 1:
                continue
            hand[draw] += 1
            for j in cuts:
                if j == draw:
                    continue
                key = min(i, j), max(i, j), draw
                if key not in cache:
                    hand[j] -= 1
                    s, mask = distance(hand)
                    hand[j] += 1
                    count = -(mask >> draw & 1)
                    while s == 1 and mask and count <= widest:
                        bit = mask & -mask
                        count += left[bit.bit_length() - 1]
                        mask ^= bit
                    cache[key] = count > widest
                if cache[key]:
                    answer[i] += n
                    break
            hand[draw] -= 1
    return answer


def summary(data, mode):
    multi = same = differs = ties = upgrade = changes = reduced = 0
    matched = new_information = best_matched = best_different = 0
    largest = 0
    example = None
    time_ms = []
    filtered = []
    retained = []
    if mode == "widen":
        _half.cache_clear()
        _local.cache_clear()
        for args in data:
            start = perf_counter_ns()
            retained.append(tied_upgrades(*args[:3]))
            filtered.append((perf_counter_ns() - start) / 1e6)
        # Avoid warming the exhaustive search with the exact same layouts.
        _half.cache_clear()
        _local.cache_clear()
    for idx, args in enumerate(data):
        start = perf_counter_ns()
        result = measure(*args, mode)
        time_ms.append((perf_counter_ns() - start) / 1e6)
        multi += len(result) > 1
        upgrade += any(r["upgrades"] for r in result.values())
        changes += any(r["changes"] for r in result.values())
        reduced += any(r["clean"] < r["mean"] for r in result.values())
        gaps, equal_kinds, equal_best = [], [], []
        widest = max(r["width"] for r in result.values())
        for a, b in combinations(result, 2):
            x, y = result[a], result[b]
            if x["width"] != y["width"] or not x["width"]:
                continue
            key = "mean" if mode == "ready" else "upgrades"
            gap = abs(x[key] - y[key])
            gaps.append(gap)
            if x["kinds"] == y["kinds"]:
                equal_kinds.append(gap)
                if x["width"] == widest:
                    equal_best.append(gap)
            if gap > largest:
                largest = gap
                example = {
                    "hand": [tile(i) for i, n in enumerate(args[1]) for _ in range(n)],
                    "left": args[2],
                    "river": sorted(map(tile, args[3])),
                    "choices": {tile(a): x, tile(b): y},
                }
        same += bool(gaps)
        differs += max(gaps, default=0) > 1e-6
        ties += max(gaps, default=0) >= 1 - 1e-6
        matched += bool(equal_kinds)
        new_information += max(equal_kinds, default=0) > 1e-6
        best_matched += bool(equal_best)
        best_different += max(equal_best, default=0) > 1e-6
        if mode == "widen":
            assert bool(retained[idx]) == bool(equal_best)
            assert all(result[k]["upgrades"] == n for k, n in retained[idx].items())
    return {
        "views": len(data),
        "multiple": multi,
        "tied_width": same,
        "tied_but_different": differs,
        "tied_gap_one_or_more": ties,
        "tied_kinds_and_width": matched,
        "tied_kinds_and_width_different": new_information,
        "widest_tied_kinds_and_width": best_matched,
        "widest_tied_kinds_and_width_different": best_different,
        "any_change": changes,
        "any_upgrade": upgrade,
        "any_river_penalty": reduced,
        "example": example,
        "mean_ms": float(np.mean(time_ms)),
        "median_ms": float(np.median(time_ms)),
        "p95_ms": float(np.percentile(time_ms, 95)),
        "tied_first_ms": float(np.mean(filtered)) if filtered else None,
        "tied_first_p95_ms": float(np.percentile(filtered, 95)) if filtered else None,
    }


def run(folder, limit):
    rows = samples(folder, True)
    groups = [[], []]
    for obs, *_ in rows:
        item = extract(obs)
        if item:
            groups[item[0]].append(item[1])
    rng = np.random.default_rng(1222)
    rng.shuffle(groups[1])
    # Do not include one-time table construction in steady-state timing.
    distance([1] * 13 + [0] * 21)
    return {
        "validation": len(rows),
        "ready": summary(groups[1], "ready"),
        "dama": summary(groups[0], "dama"),
        "widen": summary(groups[1][:limit], "widen"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--limit", type=int, default=100)
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
