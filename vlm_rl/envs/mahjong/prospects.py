"""Rule-based, seat-visible draws toward named hand shapes.

Distances count missing tiles minus one, ignoring draw order, rival actions
and exhaustion. Widths then exclude *known* tiles. A live wall is never read.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .hands import ORPHANS
from .shape import SPLITS, _available, _targets, distance
from .wt_batch import prepared
from .yaku_distance import INF, YAKU, _allowed, _counts

GOALS = (*YAKU, *(f"{name}_{s}" for s in "mps" for name in ("honitsu", "chinitsu")))
IMPOSSIBLE = (INF, 0)


class Route(NamedTuple):
    shanten: int
    improving: int  # 34-bit face mask, before visibility filtering


def _best(options):
    """Union over ties, including equally short seven-pair paths."""
    cost, mask = IMPOSSIBLE
    for n, m in options:
        if n < cost:
            cost, mask = n, m
        elif n == cost:
            mask |= m
    return cost, mask


def _bits(values):
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


@lru_cache(maxsize=32)
def _requirements(width, index):
    # One bit per legal target shape. Row t, column k marks targets needing
    # more than k copies of t, including the mask for exhausted tiles.
    targets = _targets(width)[index]
    return tuple(tuple(_bits(row > k) for k in range(5)) for row in targets.T)


@lru_cache(maxsize=256)
def _families(width, index, required):
    return tuple(_bits(v) for v in _allowed(width, index, required).T)


@lru_cache(maxsize=16384)
def _block(counts, fixed, required, needed):
    """Maximize overlap with each family of local shapes simultaneously.

    Four bit planes encode 0..14 matched tiles per target. No target matrix
    is allocated per discard. Keep every tied target for its improving draws.
    """
    out = []
    for i in range(needed + 1):
        goals = _requirements(len(counts), i)
        blocked = 0
        remaining = []
        b0 = b1 = b2 = b3 = 0
        for j, (masks, n) in enumerate(zip(goals, counts, strict=True)):
            if fixed[j]:
                blocked |= masks[4 - fixed[j]]
            remaining.append(masks[n])
            for added in masks[:n]:
                carry = b0 & added
                b0 ^= added
                next_carry = b1 & carry
                b1 ^= carry
                b3 ^= b2 & next_carry
                b2 ^= next_carry
        row = []
        size = 3 * (i // 2) + 2 * (i % 2)
        for candidates in _families(len(counts), i, required):
            candidates &= ~blocked
            if not candidates:
                row.append(IMPOSSIBLE)
                continue
            cost = size
            for amount, plane in ((8, b3), (4, b2), (2, b1), (1, b0)):
                if kept := candidates & plane:
                    candidates = kept
                    cost -= amount
            mask = 0
            if cost:
                for j, m in enumerate(remaining):
                    if candidates & m:
                        mask |= 1 << j
            row.append((cost, mask))
        out.append(tuple(row))
    return tuple(out)


def _merge(a, b, index, shift, col):
    return _best(
        (a[i][col][0] + b[j][col][0], a[i][col][1] | (b[j][col][1] << shift))
        for i, j in SPLITS[index]
    )


@lru_cache(maxsize=8192)
def _half(a, b):
    return tuple(
        tuple(_merge(a, b, i, 9, col) for col in range(3)) for i in range(len(a))
    )


def _pairs(counts, faces, n):
    # All incomplete faces at or below the cut-off can be on a shortest path.
    costs = sorted((max(0, 2 - counts[i]), i) for i in faces)
    cutoff = costs[n - 1][0]
    return sum(v for v, _ in costs[:n]), sum(
        1 << i for v, i in costs if 0 < v <= cutoff
    )


@lru_cache(maxsize=16384)
def _flush(suit, honors, start, fixed_suit, fixed_honors, needed):
    # Mixed flush must use both an honor and a suited tile, possibly in melds.
    mixed = _best(
        (
            suit[i][1][0] + honors[j][1][0],
            (suit[i][1][1] << start) | (honors[j][1][1] << 27),
        )
        for i, j in SPLITS[needed]
        if (i or fixed_suit) and (j or fixed_honors)
    )
    cost, mask = suit[needed][1]
    pure = IMPOSSIBLE if fixed_honors else (cost, mask << start)
    return mixed, pure


@lru_cache(maxsize=8192)
def _pair_flush(suit, honors):
    counts = suit + honors
    a = range(9)
    b = range(9, 16)
    mixed = []
    for i in range(1, 7):
        x, y = _pairs(counts, a, i), _pairs(counts, b, 7 - i)
        mixed.append((x[0] + y[0], x[1] | y[1]))
    return _best(mixed), _pairs(counts, a, 7)


def routes(counts, fixed, valuable, *, chi, open_simple):
    batch = prepared()
    if batch is not None:
        return batch.paths((counts, fixed, valuable, chi, open_simple))
    return _routes(counts, fixed, valuable, chi=chi, open_simple=open_simple)


@lru_cache(maxsize=8192)
def _routes(counts, fixed, valuable, *, chi, open_simple):
    """Return GOALS order. Incompatible routes have distance -1 and no draws."""
    n = sum(counts)
    if n not in (1, 4, 7, 10, 13):
        raise ValueError("expected a concealed hand after discarding")
    needed = 2 * (n // 3) + 1
    required = (
        () if any(fixed[f] >= 3 for f in valuable) else tuple(f - 27 for f in valuable)
    )
    suits = [
        _block(counts[i : i + 9], fixed[i : i + 9], (), needed) for i in (0, 9, 18)
    ]
    honors = _block(counts[27:], fixed[27:], required, needed)
    left = _half(suits[0], suits[1])
    right = _half(suits[2], honors)
    base = [_merge(left, right, needed, 18, col) for col in range(3)]
    pairs = orphans = IMPOSSIBLE
    if n == 13:
        pairs = _pairs(counts, range(34), 7)
        base[0] = _best(
            [base[0], _pairs(counts, (i for i in range(27) if i % 9 not in (0, 8)), 7)]
        )
        dup = any(counts[i] >= 2 for i in ORPHANS)
        orphans = (
            sum(not counts[i] for i in ORPHANS) + int(not dup),
            sum(1 << i for i in ORPHANS if not dup or not counts[i]),
        )
    if not open_simple or any(fixed[i] for i in ORPHANS):
        base[0] = IMPOSSIBLE
    if chi:
        base[2] = IMPOSSIBLE
    base.extend((pairs, orphans))
    all_honors = _block(counts[27:], fixed[27:], (), needed)
    for start, suit in zip((0, 9, 18), suits, strict=True):
        if any(fixed[:start]) or any(fixed[start + 9 : 27]):
            base.extend([IMPOSSIBLE] * 2)
            continue
        mixed, pure = _flush(
            suit,
            all_honors,
            start,
            any(fixed[start : start + 9]),
            any(fixed[27:]),
            needed,
        )
        if n == 13:
            m, p = _pair_flush(counts[start : start + 9], counts[27:])
            mixed = _best(
                [mixed, (m[0], ((m[1] & 511) << start) | ((m[1] >> 9) << 27))]
            )
            pure = _best([pure, (p[0], p[1] << start)])
        base.extend((mixed, pure))
    return tuple(Route(d - 1, mask) if d < INF else Route(-1, 0) for d, mask in base)


def call_support(counts, fixed, valuable, chi, opened, open_simple, s, useful, visible):
    """Shortest named routes at a specific post-call discard.

    The closed path can always aim at closed tsumo. This does not promise
    a live draw, a ron yaku or enough turns/points for a riichi declaration.
    An untracked yaku can still make an open hand winnable.
    """
    if not opened:
        return (1, 1, 0, *_available(useful, visible) * 2)
    paths = routes(counts, fixed, valuable, chi=chi, open_simple=open_simple)
    best = min((r.shanten for r in paths if r.shanten >= 0), default=None)
    if best is None:
        return (1, 0, 0, 0, 0, 0, 0)
    mask = 0
    for r in paths:
        if r.shanten == best:
            mask |= r.improving
    aligned = mask & useful if best == s else 0
    return (1, 1, best - s, *_available(aligned, visible), *_available(mask, visible))


def visible_tiles(obs):
    """A called discard is public in both a river and a meld, count its ID once."""
    seen = set(obs.hand) | set(obs.indicators)
    seen.update(t for m in obs.history for t in m.tiles)
    for seat in obs.seats:
        seen.update(seat.discards)
        seen.update(t for *_, tiles in seat.melds for t in tiles)
    return seen


def discard_routes(obs):
    """Map each discard face to [goal, distance/kinds/copies/shared copies].

    The intersection counts draws that also reduce overall shanten. Red and
    regular fives have the same shape. Keep their scoring separate elsewhere.
    """
    batch = prepared()
    if batch is not None and id(obs) in batch.discard_rows:
        return {f: batch.widths[i] for f, i in batch.discard_rows[id(obs)].items()}
    me = obs.seats[obs.seat]
    visible = _counts(visible_tiles(obs))
    fixed = _counts({t for *_, tiles in me.melds for t in tiles})
    chi = any(k == "chi" for k, *_ in me.melds)
    closed = all(k == "ankan" for k, *_ in me.melds)
    valuable = tuple(
        sorted(
            {27 + (obs.seat - obs.dealer) % 4, 27 + obs.round_index // 4, 31, 32, 33}
        )
    )
    counts = list(_counts(obs.hand))
    result = {}
    for action in obs.choices:
        if action.kind not in ("discard", "riichi"):
            continue
        f = action.tiles[0] // 4
        if f in result:
            continue
        counts[f] -= 1
        _, useful = distance(counts)
        paths = routes(
            tuple(counts),
            fixed,
            valuable,
            chi=chi,
            open_simple=closed or not (obs.game_type & 4),
        )
        result[f] = np.array(
            [
                (s, *_available(mask, visible), _available(mask & useful, visible)[1])
                for s, mask in paths
            ],
            np.int16,
        )
        counts[f] += 1
    return result
