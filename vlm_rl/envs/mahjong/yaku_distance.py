"""Structural yaku shanten for legal candidates, using only the acting seat's view."""

from functools import lru_cache

import numpy as np

from .board import MahjongBoard
from .constants import YAKUS
from .hands import ORPHANS, waits
from .open_yaku import CALLS, after_call
from .shape import SPLITS, _available, _targets, distance

YAKU = ("tanyao", "yakuhai", "toitoi", "chiitoitsu", "kokushi")
INF = 99


@lru_cache(maxsize=128)
def _allowed(width, index, valuable):
    shapes = _targets(width)[index]
    simple = (
        (shapes[:, 0] == 0) & (shapes[:, -1] == 0)
        if width == 9
        else np.full(len(shapes), index == 0)
    )
    value = (
        (shapes[:, valuable] == 3).any(axis=1)
        if valuable
        else np.ones(len(shapes), bool)
    )
    triplets = (shapes == 3).sum(1) == index // 2
    if index % 2:
        triplets &= (shapes == 2).any(1)
    return np.stack((simple, value, triplets), axis=1)


@lru_cache(maxsize=32768)
def _costs(counts, fixed, valuable, needed):
    # Minimize missing tiles separately for each yaku and (melds, pair) shape.
    # A called tile can never become a fifth copy in the concealed completion.
    current = np.asarray(counts, np.int8)
    available = 4 - np.asarray(fixed, np.int8) if any(fixed) else None
    out = []
    for i, shapes in enumerate(_targets(len(counts))[: needed + 1]):
        cost = np.maximum(shapes - current, 0).sum(1, dtype=np.int16)
        if available is not None:
            cost[(shapes > available).any(1)] = INF
        allowed = _allowed(len(counts), i, valuable)
        out.append(tuple(int(cost.min(where=mask, initial=INF)) for mask in allowed.T))
    return tuple(out)


def _join(left, right, index):
    return tuple(
        min(left[i][k] + right[j][k] for i, j in SPLITS[index]) for k in range(3)
    )


@lru_cache(maxsize=32768)
def _half(a, b, needed):
    return tuple(_join(a, b, i) for i in range(needed + 1))


def _pairs(counts):
    return 6 - sum(n >= 2 for n in counts) + max(0, 7 - sum(n > 0 for n in counts))


def distances(counts, fixed, valuable, *, chi, open_simple):
    """Minimum missing tiles minus one. -1 means incompatible with existing calls."""
    n = sum(counts)
    if n not in (1, 4, 7, 10, 13):
        raise ValueError("expected a concealed hand after discarding")
    needed = 2 * (n // 3) + 1
    required = (
        () if any(fixed[f] >= 3 for f in valuable) else tuple(f - 27 for f in valuable)
    )
    groups = [
        _costs(counts[i : i + 9], fixed[i : i + 9], required if i == 27 else (), needed)
        for i in (0, 9, 18, 27)
    ]
    left = _half(*groups[:2], needed)
    right = _half(*groups[2:], needed)
    simple, value, triplets = _join(left, right, needed)
    pairs = orphans = -1
    if n == 13:
        pairs = _pairs(counts)
        simple = min(
            simple, 1 + _pairs([v for i, v in enumerate(counts) if i not in ORPHANS])
        )
        orphans = sum(counts[i] == 0 for i in ORPHANS) - int(
            any(counts[i] >= 2 for i in ORPHANS)
        )
    if not open_simple or any(fixed[i] for i in ORPHANS):
        simple = INF
    if chi:
        triplets = INF
    return tuple(v - 1 if v < INF else -1 for v in (simple, value, triplets)) + (
        pairs,
        orphans,
    )


# A ragged list of scenarios. Index 0 is padding for all four categorical fields.
PARENT, FOLLOWUP, WAIT, MODE = range(4)
UNKNOWN, RON, TSUMO, WIN_RON, WIN_TSUMO, ABORT = range(6)
DIST = 4
POSSIBLE = DIST + len(YAKU)
SHAPE = POSSIBLE + len(YAKU)
(
    KNOWN,
    SHANTEN,
    CLOSED,
    REACHED,
    YAKUHAI,
    KAN,
    TEMP,
    FURITEN,
    UNSEEN,
    POINTS,
    HAN,
    FU,
) = range(SHAPE, SHAPE + 12)
TYPES = FU + 1
WIDTH = TYPES + len(YAKUS)
SCALE = (
    (4, 4, 4, 6, 13)
    + (1,) * len(YAKU)
    + (1, 4, 1, 1, 3, 1, 1, 1, 4, 80, 13, 100)
    + (1,) * len(YAKUS)
)
KANS = ("daiminkan", "ankan", "chakan")
MELDS = ("chi", "pon", *KANS)

# Optional extra columns after the legacy outcomes. Each route has a distance
# and its nominal han. Zero han marks incompatible routes, including fixed calls.
ROUTES = (
    "honitsu",
    "chinitsu",
    "honitsu_chiitoitsu",
    "chinitsu_chiitoitsu",
    "honitsu_yakuhai",
)
ROUTE_SCALE = (13, 8) * (3 * len(ROUTES)) + (34, 136, 34, 136, 34, 136)
IMPROVING = WIDTH + 3 * len(ROUTES) * 2
RON_WIDTH, TSUMO_WIDTH = IMPROVING + 2, IMPROVING + 4
IMMEDIATE = WIDTH + len(ROUTE_SCALE)


@lru_cache(maxsize=32768)
def suit_routes(counts, fixed, valuable, opened):
    """Structural routes after one candidate. These are not probabilities or EVs."""
    n = sum(counts)
    needed = 2 * (n // 3) + 1
    honors = counts[27:]
    pinned = any(fixed[27:])
    required = (
        () if any(fixed[f] >= 3 for f in valuable) else tuple(f - 27 for f in valuable)
    )
    # In _costs the second column is unrestricted unless valuable is nonempty.
    any_honor = _costs(honors, fixed[27:], (), needed)
    with_value = _costs(honors, fixed[27:], required, needed)
    out = []
    for start in (0, 9, 18):
        if any(fixed[:start]) or any(fixed[start + 9 : 27]):
            out.extend((0, 0) * len(ROUTES))
            continue
        suit, melds = counts[start : start + 9], fixed[start : start + 9]
        costs = _costs(suit, melds, (), needed)
        pure = INF if pinned else costs[needed][1]
        mixed = mixed_value = INF
        for i, j in SPLITS[needed]:
            if (not i and not any(melds)) or (not j and not pinned):
                continue
            mixed = min(mixed, costs[i][1] + any_honor[j][1])
            mixed_value = min(mixed_value, costs[i][1] + with_value[j][1])

        pure_pairs = mixed_pairs = INF
        if n == 13:
            # Seven distinct pairs. Honitsu needs at least one of each group.
            a = sorted(max(0, 2 - x) for x in suit)
            b = sorted(max(0, 2 - x) for x in honors)
            pure_pairs = sum(a[:7])
            mixed_pairs = min(sum(a[:i]) + sum(b[: 7 - i]) for i in range(1, 7))
        for cost, han in (
            (min(mixed, mixed_pairs), 3 - opened),
            (min(pure, pure_pairs), 6 - opened),
            (mixed_pairs, 5),
            (pure_pairs, 8),
            (mixed_value, 4 - opened),
        ):
            out.extend((cost - 1, han) if cost < INF else (0, 0))
    return tuple(out)


def _counts(hand):
    return tuple(np.bincount([t // 4 for t in hand], minlength=34).tolist())


def _preview(obs, melds, reached):
    # Create an empty scoring context. Never copy the live board or sample a wall.
    board = MahjongBoard(obs.game_type, rules=obs.rules)
    board.oya, board.current_round = obs.dealer, obs.round_index
    board.doras = [board.compute_dora_tile_type(t) for t in obs.indicators]
    p = board.players[obs.seat]
    p.is_first, p.is_reached = False, reached
    for kind, tiles in melds:
        if kind == "chakan":
            p.pons = [pon for pon in p.pons if pon[0] // 4 != tiles[0] // 4]
        getattr(p, kind + "s").append(list(tiles))
    return board


def _quotes(base, board, obs, hand, waiting, seen, faces):
    """Keep the winning tile, form of win, yaku, fu and points together."""
    seat = obs.seat
    player = board.players[seat]
    for face in waiting:
        copies = {}
        for tile in range(face * 4, face * 4 + 4):
            if tile not in seen:
                copies.setdefault(faces[tile], []).append(tile)
        for token, tiles in copies.items():
            tile = tiles[0]
            player.hand = [*hand, tile]
            for mode, kind in ((RON, "ron"), (TSUMO, "tsumo")):
                if mode == RON and (base[FURITEN] or base[TEMP]):
                    continue
                value, fu, _, _, values, kinds = board.compute_best_agari(
                    seat, tile, kind
                )
                if value <= 0:
                    continue
                basic = board.compute_basic_score(value, fu)[0]
                source = seat if mode == TSUMO else (seat + 1) % 4
                row = base.copy()
                row[WAIT], row[MODE], row[UNSEEN] = token, mode, len(tiles)
                row[POINTS] = board.compute_score(seat, source, basic, False)[seat]
                row[HAN], row[FU] = sum(values), fu
                row[TYPES + np.asarray(kinds, dtype=int)] = 1
                yield row


def _continuations(obs, choice, faces):
    if choice.kind in ("discard", "riichi"):
        yield [t for t in obs.hand if t != choice.tiles[0]]
    elif choice.kind in KANS:
        yield [t for t in obs.hand if t not in choice.tiles]
    elif choice.kind in CALLS:
        yield from after_call(obs, choice, split_red=not (obs.game_type & 2))
    elif choice.kind == "pass":
        if len(obs.hand) % 3 == 1:
            yield obs.hand
        else:
            # A pass on a self-draw offer leaves the discard unresolved.
            options = obs.hand[-1:] if obs.seats[obs.seat].reached else obs.hand
            for tile in {faces[t]: t for t in options}.values():
                yield [t for t in obs.hand if t != tile]


def features(obs, choices, faces, *, plans=False, immediate=False):
    """Independent post-action descriptions. No comparisons, rewards or wall reads."""
    if immediate and not plans:
        raise ValueError("immediate waits require hand plans")
    rows = []
    me = obs.seats[obs.seat]
    winds = (27 + (obs.seat - obs.dealer) % 4, 27 + obs.round_index // 4)
    valuable = tuple(sorted({*winds, 31, 32, 33}))
    seen = (
        set(obs.hand) | set(obs.indicators) | {t for m in obs.history for t in m.tiles}
    )
    for seat in obs.seats:
        seen.update(seat.discards)
        seen.update(t for *_, tiles in seat.melds for t in tiles)
    visible = _counts(seen) if plans else None
    cache = {}
    for i, choice in enumerate(obs.choices):
        if not choices[i, 0]:
            continue
        width = IMMEDIATE if plans else WIDTH
        base = np.zeros(width + 34 * immediate, dtype=np.int16)
        base[PARENT] = i + 1
        if choice.kind in ("ron", "tsumo", "yao9"):
            if choice.kind == "yao9":
                base[MODE] = ABORT
            elif obs.win is not None:
                win = obs.win
                base[WAIT] = faces[choice.tiles[0]]
                base[MODE] = WIN_RON if choice.kind == "ron" else WIN_TSUMO
                base[POINTS:TYPES] = (win.points // 100, sum(win.values), win.fu)
                base[TYPES + np.asarray(win.yaku, dtype=int)] = 1
            rows.append(base)
            continue
        melds = [(kind, tiles) for kind, _, _, tiles in me.melds]
        if choice.kind in MELDS:
            melds.append((choice.kind, choice.tiles))
        public = {t for _, tiles in melds for t in tiles}
        fixed = _counts(public)
        chi = any(k == "chi" for k, _ in melds)
        opened = any(k != "ankan" for k, _ in melds)
        base[CLOSED] = not opened
        base[REACHED] = me.reached or choice.kind == "riichi"
        base[YAKUHAI] = sum(fixed[f] >= 3 for f in (*winds, 31, 32, 33))
        base[KAN] = choice.kind in KANS
        if choice.kind == "pass" and obs.choices[1].kind == "ron":
            base[FURITEN if me.reached else TEMP] = 1
        board = None
        for hand in _continuations(obs, choice, faces):
            row = base.copy()
            counts = _counts(hand)
            key = (counts, fixed, chi, opened)
            if key not in cache:
                cache[key] = (
                    distance(counts),
                    distances(
                        counts,
                        fixed,
                        valuable,
                        chi=chi,
                        open_simple=not opened or not (obs.game_type & 4),
                    ),
                )
            (s, improving), values = cache[key]
            row[KNOWN], row[SHANTEN] = 1, s
            if plans:
                row[WIDTH:IMPROVING] = suit_routes(counts, fixed, valuable, opened)
                row[IMPROVING : IMPROVING + 2] = _available(improving, visible)
            for j, v in enumerate(values):
                if v >= 0:
                    row[DIST + j], row[POSSIBLE + j] = v, 1
            thrown = set(obs.hand) - set(hand) - public
            if thrown and choice.kind not in ("discard", "riichi"):
                row[FOLLOWUP] = faces[next(iter(thrown))]
            if s == 0:
                waiting = waits(counts)
                # A chi/pon or passing on a draw still requires another choice.
                # Structural waits include exhausted, furiten and no-yaku faces.
                if immediate and not row[FOLLOWUP]:
                    row[IMMEDIATE:][waiting] = 1
                if any(t // 4 in waiting for t in (*me.discards, *thrown)):
                    row[FURITEN] = 1
                if board is None:
                    board = _preview(obs, melds, bool(base[REACHED]))
                quotes = list(_quotes(row, board, obs, hand, waiting, seen, faces))
                if quotes:
                    if plans:
                        # Count a red and a normal five once as a wait type, but
                        # retain their distinct payments and physical copy counts.
                        for mode, col in ((RON, RON_WIDTH), (TSUMO, TSUMO_WIDTH)):
                            same = [q for q in quotes if q[MODE] == mode]
                            kinds = len({(q[WAIT] - 1) % 34 for q in same})
                            copies = sum(int(q[UNSEEN]) for q in same)
                            for q in quotes:
                                q[col : col + 2] = kinds, copies
                    rows.extend(quotes)
                    continue
            rows.append(row)
    return np.stack(rows)
