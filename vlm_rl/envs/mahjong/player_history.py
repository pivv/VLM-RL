"""Public player histories. The only hidden tiles accepted here are revealed at settlement."""

from dataclasses import dataclass
from math import log1p

import numpy as np

from .constants import AKADORAS, YAKUS
from .hands import waits
from .scoring import Scoring
from .wait_profiles import WIDTH, river_codes, shape_code

KINDS = ("pad", "discard", "riichi", "chi", "pon", "daiminkan", "ankan", "chakan")
THREATS = 3
# Move kind, physical IDs + 1, relative source and called position, then public facts.
MOVE = 16 + 7 * THREATS
# Round index, wind, seat, honba, deposits, four relative scores/ranks, dealer,
# wall, dora indicators, own and other players' open sets and declarations.
BOARD = 28
# Win, tsumo, deal-in, draw, net transfer, hand points, han, fu, yakuman,
# reveal, winning tile, then yaku, wait faces and shape/river flags.
END = 11 + len(YAKUS) + 34 + WIDTH
RIVER, AFTER, CYCLE = 1, 2, 3


@dataclass(frozen=True)
class PublicResult:
    win: bool = False
    tsumo: bool = False
    dealt_in: bool = False
    draw: bool = False
    delta: int = 0  # table units of 100 points
    points: int = 0  # raw scoring quote in points
    han: int = 0
    fu: int = 0
    yakuman: bool = False
    yaku: tuple[int, ...] = ()
    # Standing concealed tiles *as revealed* at settlement, excluding winning tile.
    shown: tuple[int, ...] | None = None
    winning_tile: int = -1


@dataclass(frozen=True)
class CompletedHand:
    board: np.ndarray
    actions: np.ndarray
    result: np.ndarray


class PublicRound:
    """Incremental public stream in absolute seats. No hidden draw or choice-set API."""

    def __init__(self, index, dealer, honba, sticks, scores, indicators):
        self.index, self.dealer = index, dealer
        self.honba, self.sticks = honba, sticks
        self.scores = list(scores)
        self.wall = 70
        self.indicators, self.dora = [], []
        self.remaining = [4] * 34
        self.exposed = set()
        self.river = [set() for _ in range(4)]
        self.after = [set() for _ in range(4)]
        self.cycle = [set() for _ in range(4)]
        self.ready = [-1] * 4
        self.ippatsu = [False] * 4
        self.open = [0] * 4
        self.actions = [[] for _ in range(4)]
        self.frozen_river = [None] * 4
        self.time = 0
        for tile in indicators:
            self.indicator(tile)
        self.start = [self.context(s) for s in range(4)]

    def reveal(self, tile):
        if tile not in self.exposed:
            self.exposed.add(tile)
            self.remaining[tile // 4] -= 1

    def indicator(self, tile):
        self.indicators.append(tile)
        self.dora.append(Scoring.compute_dora_tile_type(tile))
        self.reveal(tile)

    def deposit(self, seat):
        self.scores[seat] -= 10
        self.sticks += 1

    def context(self, seat):
        seats = [(seat + j) % 4 for j in range(4)]
        initial = (self.dealer - self.index) % 4
        order = sorted(seats, key=lambda s: (-self.scores[s], (s - initial) % 4))
        return np.array(
            [
                self.index / 12,
                (self.index // 4) / 3,
                (self.index % 4) / 3,
                self.honba / 5,
                self.sticks / 5,
                *((self.scores[s] - 250) / 250 for s in seats),
                *(order.index(s) / 3 for s in seats),
                ((self.dealer - seat) % 4) / 3,
                self.wall / 70,
                *[(t // 4 + 1) / 34 for t in self.indicators],
                *[0] * (5 - len(self.indicators)),
                *(self.open[s] / 4 for s in seats),
                *(self.ready[s] >= 0 for s in seats),
            ],
            np.float32,
        )

    def evidence(self, seat, face):
        if face in self.river[seat]:
            return RIVER
        if face in self.after[seat]:
            return AFTER
        return CYCLE if face in self.cycle[seat] else 0

    def relations(self, seat):
        river = self.frozen_river[seat]
        return river_codes(
            frozenset(self.river[seat]) if river is None else river, self.ready[seat]
        )

    def observe(self, move, *, record=True):
        s, tiles = move.seat, move.tiles
        discard = move.kind in ("discard", "riichi")
        t = tiles[0] if discard or move.called < 0 else tiles[move.called]
        f = t // 4
        self.time += 1
        if record:
            left = self.remaining[f - 1] if f < 27 and f % 9 > 0 else 0
            right = self.remaining[f + 1] if f < 27 and f % 9 < 8 else 0
            # Facts are from immediately before this event. No eventual outcome or
            # future reactions are retroactively attached to early discard tokens.
            row = [
                KINDS.index(move.kind),
                *(tile + 1 for tile in tiles),
                *[0] * (4 - len(tiles)),
                0 if move.source < 0 else (move.source - s) % 4 + 1,
                move.called + 1,
                self.time,
                self.wall,
                move.drawn,
                self.ready[s] >= 0,
                self.dora.count(f),
                t in AKADORAS,
                self.remaining[f],
                left,
                right,
            ]
            for j in (1, 2, 3):
                o = (s + j) % 4
                ev = self.evidence(o, f)
                # Suji here concerns the threat at the time, never a safety mask.
                river = self.river[o] if self.ready[o] < 0 else self.frozen_river[o]
                suji = (
                    f < 27
                    and (f % 9 < 3 or f - 3 in river)
                    and (f % 9 > 5 or f + 3 in river)
                )
                row.extend(
                    (
                        self.ready[o] >= 0,
                        self.ippatsu[o],
                        self.open[o],
                        ev == RIVER,
                        ev == AFTER,
                        ev == CYCLE,
                        suji,
                    )
                )
            self.actions[s].append(row)
        self.cycle[s].clear()
        for tile in tiles:
            self.reveal(tile)
        if discard:
            self.river[s].add(f)
            for o in range(4):
                if o != s:
                    self.cycle[o].add(f)
                    if self.ready[o] >= 0:
                        self.after[o].add(f)
            self.ippatsu[s] = move.kind == "riichi"
            if self.ippatsu[s]:
                self.ready[s] = f
                self.frozen_river[s] = frozenset(self.river[s])
        else:
            self.ippatsu = [False] * 4
            if move.kind in ("chi", "pon", "daiminkan"):
                self.open[s] += 1

    def outcome(self, s, result):
        v = np.zeros(END, np.float32)
        v[:11] = (
            result.win,
            result.tsumo,
            result.dealt_in,
            result.draw,
            result.delta / 80,
            log1p(result.points / 1000),
            result.han / 13,
            result.fu / 100,
            result.yakuman,
            result.shown is not None,
            (result.winning_tile // 4 + 1) / 34,
        )
        for kind in result.yaku:
            v[11 + kind] = 1
        if result.shown is not None:
            counts = tuple(
                np.bincount([t // 4 for t in result.shown], minlength=34).tolist()
            )
            rel = self.relations(s)
            for face in waits(counts):
                v[11 + len(YAKUS) + face] = 1
                code = shape_code(counts, face) | rel[face]
                for i in range(WIDTH):
                    if code & (1 << i):
                        v[-WIDTH + i] = 1
        return v

    def finish(self, seat, result):
        return CompletedHand(
            self.start[seat],
            np.asarray(self.actions[seat], np.uint8).reshape(-1, MOVE),
            self.outcome(seat, result),
        )


class MatchHistory:
    """Optional public event sink for local self-play. One instance per table."""

    def __init__(self, window=16):
        if window < 1:
            raise ValueError("positive history window required")
        self.window = window
        self.hands = [[] for _ in range(4)]
        self.current = None

    def relative(self, observer):
        return tuple(tuple(self.hands[(observer + i) % 4]) for i in range(4))

    def begin(self, view):
        self.current = PublicRound(
            view.round_index,
            view.dealer,
            view.honba,
            view.sticks,
            view.scores,
            view.indicators,
        )

    def action(self, move, remaining, indicators):
        hand = self.current
        hand.wall = remaining
        for tile in indicators[len(hand.indicators) :]:
            hand.indicator(tile)
        hand.observe(move)

    def settle(self, result, revealed, *, deposits):
        """Accept the same win and exhaustive-draw disclosures as a spectator."""
        wins = {win["seat"]: win for win in result["wins"]}
        for s in range(4):
            delta = result["delta"][s] // 100
            # Tenhou's settlement deltas exclude deposits already paid.
            # Ron on the declaration tile may prevent the deposit.
            if s in deposits:
                delta += 10
            if s in wins:
                win = wins[s]
                outcome = PublicResult(
                    win=True,
                    tsumo=win["kind"] == "tsumo",
                    delta=delta,
                    points=win["hand_points"],
                    han=win["han"] or 0,
                    fu=win["fu"] or 0,
                    yakuman=bool(win["yakuman"]),
                    yaku=tuple(k for k, _ in win["yaku"]),
                    shown=tuple(win["concealed"]),
                    winning_tile=win["tiles"][0],
                )
            else:
                shown = tuple(revealed[s]) if s in result["tenpai"] else None
                outcome = PublicResult(
                    draw=bool(result["draw"]),
                    delta=delta,
                    dealt_in=any(w.get("from") == s for w in wins.values()),
                    shown=shown,
                )
            self.hands[s].insert(0, self.current.finish(s, outcome))
            del self.hands[s][self.window :]
        self.current = None
