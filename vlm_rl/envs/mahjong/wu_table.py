"""Persistent four-player WU tables. See native/wu_table.hpp for the row ABI.

The two banks keep the pre-action state available for supervision and PRISM
until commit. The native input path reads the table directly. A scalar
observation is reconstructed on demand for diagnostics and legacy callers.
"""

import ctypes
from copy import copy
from dataclasses import replace
from functools import cached_property, lru_cache
from types import SimpleNamespace

import numpy as np

from . import latency, wt_kernels, wu_review
from .board import MahjongBoard
from .calls import Calls
from .constants import AKADORAS
from .env import Choice, Observation, PublicMove, PublicSeat, WinOffer
from .history import EMPTY, finish_hand
from .rules import rules_for
from .scoring import Scoring
from .wu_turn import _faces, _mask

_WIDTH, _REPORT = 800, 306
_KINDS = [
    "pass",
    "discard",
    "riichi",
    "tsumo",
    "ron",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "chakan",
    "yao9",
]
_LENGTHS = (0, 1, 1, 1, 1, 3, 3, 4, 4, 4, 0)
_DRAWS = (None, "exhaustive", "nm", "yao9", "reach4", "kaze4", "kan4", "ron3", None)
_EMPTY = (PublicSeat((), (), (), (), False),) * 4
_FLAGS = (
    "last_tsumoed",
    "is_first",
    "is_reached",
    "is_double_reached",
    "is_ippatsu",
    "is_temp_furiten",
    "is_furiten",
    "last_rinshan",
    "last_minkanned",
    "is_ready_to_reach",
)


def _tiles(code, packed):
    return tuple((packed >> (8 * i)) & 255 for i in range(_LENGTHS[code & 15]))


@lru_cache(maxsize=4096)
def _choice(kind, packed):
    # Only the immutable value is shared. The source and called offset stay
    # on the originating table's row. Keep physical tile IDs, including reds.
    return Choice(_KINDS[kind], _tiles(kind, packed))


@latency.timed("legal_choices")
def _choices(row):
    return tuple(
        _choice(row[i] & 15, row[i + 1]) for i in range(152, 152 + row[19] * 2, 2)
    )


@lru_cache(maxsize=4 * 2 * 136 * 2)
def _discard_move(seat, kind, tiles, drawn):
    return PublicMove(seat, kind, tiles, drawn)


def _pack(kind, tiles, source=0, called=-1):
    packed = sum(int(tile) << (8 * i) for i, tile in enumerate(tiles))
    return _KINDS.index(kind) + 16 * int(source) + 64 * (int(called) + 1), packed - (
        1 << 32
    ) if packed >= 1 << 31 else packed


def _player(row, i):
    start = 40 + i * 28
    p = SimpleNamespace(
        hand=row[start + 1 : start + 1 + row[start]],
        waiting_type=list(_faces(row[start + 15 : start + 17])),
        pao_who=row[start + 18],
        chis=[],
        pons=[],
        daiminkans=[],
        ankans=[],
        chakans=[],
    )
    for j, name in enumerate(_FLAGS):
        setattr(p, name, bool(row[start + 17] & (1 << j)))
    for k in range(row[start + 19]):
        code, packed = row[start + 20 + 2 * k : start + 22 + 2 * k]
        getattr(p, _KINDS[code & 15] + "s").append(list(_tiles(code, packed)))
    return p


def tenpai_signature(row, seat):
    """Concealed tiles and structural waits in an already reported post-cut row."""
    start = 40 + 28 * seat
    hand = row[start + 1 : start + 1 + row[start]]
    reds = () if row[25] & 2 else AKADORAS
    # Copies of a face are interchangeable, except for a red five.
    tiles = tuple(sorted((tile // 4, tile in reds) for tile in hand))
    return tiles, tuple(row[start + 15 : start + 17])


class LabelView(Calls, Scoring):
    """Private training targets and public score quotes. No transition API."""

    num_player = 4
    target_score = 300
    win_payments = MahjongBoard.win_payments

    def __init__(self, row):
        self.current_round, self.oya, self.combo, self.reach_stick = row[:4]
        self.player_scores = np.asarray(row[4:8], dtype=np.int64)
        self.remain_tile_num, self.num_kan = row[9:11]
        self.dora_indicators = row[12 : 12 + row[11]]
        self.doras = [self.compute_dora_tile_type(x) for x in self.dora_indicators]
        self.uradoras = []
        self.agari_tile = row[21]
        self.game_type = row[25]
        self.rules = rules_for("majsoul" if row[26] else "tenhou")
        self.num_round = 8 if self.game_type & 8 else 4
        self.max_num_round = self.num_round + 4
        self.allow_kuitan = not self.game_type & 4
        self.akadoras = [] if self.game_type & 2 else AKADORAS
        self._row = row

    @cached_property
    def players(self):
        return [_player(self._row, i) for i in range(4)]

    def quote(self, row):
        i = 258 + 16 * row[22]
        seat, source, fu, han, dora, red, lo, hi, yakuman = row[i : i + 9]
        mask = lo & 0xFFFFFFFF | hi << 32
        closed = self.check_player_is_menzen(seat)
        if yakuman:
            keys = tuple(k for k in range(37, 52) if mask >> k & 1)
            values = tuple(
                26 if row[26] and k in (41, 46, 48, 49) else 13 for k in keys
            )
        else:
            order = (
                *range(9),
                *range(10, 23),
                *range(24, 33),
                9,
                33,
                23,
                35,
                34,
                52,
                54,
            )
            keys = tuple(k for k in order if mask >> k & 1)
            # The scalar log orders stacked yakuhai by completed sets.
            if (mask & 0x1FFC00).bit_count() > 1:
                p = self.players[seat]
                f = row[21] // 4
                seen = [m[0] // 4 for m in p.pons]
                kans = [m[0] // 4 for m in p.daiminkans + p.chakans + p.ankans]
                honors = [k for k in keys if 10 <= k <= 20]

                def index(k):
                    face = k + 13 if k >= 14 else k + 17
                    if face in seen:
                        return seen.index(face)
                    if face in kans:
                        return 50 + kans.index(face)
                    return -1 if face == f and seat != source else 10 + face

                keys = (
                    tuple(k for k in keys if k < 10)
                    + tuple(sorted(honors, key=index))
                    + tuple(k for k in keys if k > 20)
                )
            special = {
                52: dora,
                54: red,
                32: 3,
                33: 2 + closed,
                34: 2 + closed,
                35: 5 + closed,
                23: 1 + closed,
                24: 1 + closed,
                25: 1 + closed,
            }
            values = tuple(special.get(k, 1 + (k >= 21)) for k in keys)
        if sum(values) != han:
            raise ValueError(f"WU invalid win quote {keys} {values} vs {han}")
        payment = tuple(row[i + 12 : i + 16])
        points = (payment[seat] - 3 * self.combo - 10 * self.reach_stick) * 100
        ends = bool(row[i + 9])
        return WinOffer(
            points,
            fu,
            keys,
            values,
            source,
            payment,
            ends,
            bool(self.players[seat].is_reached and not yakuman and han < 13),
        )


class _Game:
    """Identity key for WallPool and the independent shuffle stream."""

    def __init__(self, seed, transform):
        self.rng = np.random.RandomState(seed)
        self.wall_transform = transform
        self.mahjong_tiles = np.arange(136)
        self.tile_index = 0


class Lane:
    def __init__(
        self, seed, game_type, *, wall_transform=None, rules="tenhou", previous=EMPTY
    ):
        if game_type & 16:
            raise ValueError("WU requires four seats")
        self.game_type = game_type
        self._state = SimpleNamespace(
            game=_Game(seed, wall_transform), history=(), previous=previous
        )
        self._snap = np.zeros(_WIDTH, np.int32)
        self._snap[4:8] = 250
        self._snap[25:27] = game_type, rules_for(rules).name == "majsoul"
        self.pool = None

    @property
    def previous(self):
        return self._state.previous

    @cached_property
    def board(self):
        return LabelView(self._row)

    @property
    def remaining(self):
        """Public live-wall count from the latest report, without building a view."""
        return self._row[9]

    def scores(self):
        return [100 * x for x in self._row[4:8]]

    def deal(self):
        game = self._state.game
        # Pending reviews still refer to the previous immutable wall.
        game.mahjong_tiles = game.__dict__.pop("_shuffled").astype(np.int64)
        if game.wall_transform:
            game.wall_transform(game.mahjong_tiles, game.rng)
        self._clear_hand()

    def _clear_hand(self):
        self.log = []
        self._wins = ()
        self._seats = _EMPTY
        self._seat_start = 0
        self._state.history = ()
        self.phase = "play"
        self.result = None

    @latency.timed("review_mirror")
    def for_review(self, snapshot=None):
        """Freeze metadata without issuing CUDA work from the CPU consumer."""
        t = object.__new__(Lane)
        t.__dict__ = self.__dict__.copy()
        t._state = copy(self._state)
        t._state.game = copy(self._state.game)
        t.log = self.log.copy()
        t.pool, t._snap = None, snapshot
        return t

    def fork(self):
        t = copy(self)
        t._state = copy(self._state)
        t._state.game = g = copy(self._state.game)
        g.mahjong_tiles = g.mahjong_tiles.copy()
        t.log = self.log.copy()
        t.__dict__.pop("board", None)
        if self.pool is not None:
            src = self.pool.states[self.slot]
            t._snap = src.copy() if isinstance(src, np.ndarray) else src.clone()
            t.pool = None
        return t

    def __deepcopy__(self, memo):
        return self.fork()

    @latency.timed("public_move")
    def _record(self, action):
        c = self.choices[action]
        if c.kind == "pass":
            return
        s = self.turn
        code = self._row[152 + 2 * action]
        event = {"seat": s, "kind": c.kind, "tiles": c.tiles}
        if c.kind in ("discard", "riichi"):
            start = 40 + 28 * s
            drawn = self.drawn and self._row[start + self._row[start]] == c.tiles[0]
            event["tsumogiri"] = drawn
            self._state.history += (_discard_move(s, c.kind, c.tiles, drawn),)
        elif 5 <= code & 15 <= 9:
            source, called = (code >> 4) & 3, (code >> 6) - 1
            self._state.history += (
                PublicMove(s, c.kind, c.tiles, False, called, source),
            )
        elif c.kind in ("ron", "tsumo"):
            win = self.board.quote(self._row)
            if c.kind == "ron":
                event["from"] = win.source
            self._wins += ((event, win),)
        self.log.append(event)

    @latency.timed("round_summary")
    def _settle(self, r):
        self.turn = None
        self.phase = "end" if r[24] else "round"
        draw = _DRAWS[r[23]]
        details = []
        ura = []
        if not draw:
            for j, (event, quote) in enumerate(self._wins):
                i = 258 + 16 * j
                s = event["seat"]
                p = self.board.players[s]
                if p.is_reached:
                    ura = list(
                        map(int, self._state.game.mahjong_tiles[r[8] : r[8] + r[11]])
                    )
                yaku = list(zip(quote.yaku, quote.values, strict=True))
                if r[i + 11]:
                    yaku.append((53, r[i + 11]))
                han = sum(v for _, v in yaku)
                limit = r[i + 10]
                yakuman = r[i + 8]
                paid = r[i + 12 : i + 16]
                received = 100 * paid[s]
                pot = 0 if j else self._win_sticks * 1000
                honba = 0 if j else self.honba * 300
                details.append(
                    dict(
                        event,
                        concealed=[t for t in p.hand if t != event["tiles"][0]],
                        han=None if yakuman else han,
                        fu=None if yakuman else quote.fu,
                        yakuman=han // 13 if yakuman else 0,
                        limit=limit,
                        yaku=yaku,
                        hand_points=received - pot - honba,
                        honba_points=honba,
                        pot=pot,
                        received=received,
                        payments=[max(0, -100 * x) for x in paid],
                    )
                )
        a, b = self.board.rules.uma
        self.result = {
            "draw": draw,
            "tenpai": self.board.compute_tenpai_players()
            if draw in ("exhaustive", "nm")
            else [],
            "nagashi": [s for s in range(4) if r[27] >> s & 1] if draw == "nm" else [],
            "wins": details,
            "next_round": None if r[24] else r[0],
            "next_honba": r[2],
            "ura": ura,
            "delta": [
                a - b for a, b in zip(self.scores(), self.start_scores, strict=True)
            ],
            "points": [r[30 + i] / 10.0 + (a, b, -b, -a)[r[34 + i]] for i in range(4)]
            if r[24]
            else None,
        }
        self._state.previous = finish_hand(self.previous, self._state.history)

    @latency.timed("events")
    def commit(self, action, r):
        if r[38] != (self._row[38] if hasattr(self, "_row") else 0) + 1:
            raise ValueError("Stale WU transition")
        if action >= 0:
            self._record(action)
            if r[23]:
                self._win_sticks = self._row[3]
        self.__dict__.pop("observation", None)
        self.__dict__.pop("seats", None)
        self.slot ^= 1
        self._row = r
        self.__dict__.pop("board", None)
        self._state.game.tile_index = r[8]
        if action < 0:
            self.round, self.dealer, self.honba = r[:3]
            self.start_scores = self.scores()
        if r[23]:
            self._settle(r)
            return
        self.turn = r[17]
        self.choices = _choices(r)

    @property
    def drawn(self):
        return bool(self._row[57 + 28 * self.turn] & 1)

    @property
    def hand(self):
        start = 40 + 28 * self.turn
        return tuple(self._row[start + 1 : start + 1 + self._row[start]])

    @cached_property
    def seats(self):
        # Scripted openings may start with a partial public history. Replay
        # only moves made after import, from the imported public seats.
        r = self._row
        seats = list(self._seats)
        for m in self._state.history[self._seat_start :]:
            p = seats[m.seat]
            if m.kind in ("discard", "riichi"):
                seats[m.seat] = replace(
                    p,
                    discards=p.discards + m.tiles,
                    called=p.called + (False,),
                    reach_discards=p.reach_discards + (m.kind == "riichi",),
                )
            else:
                if m.kind in ("chi", "pon", "daiminkan"):
                    q = seats[m.source]
                    seats[m.source] = replace(q, called=q.called[:-1] + (True,))
                seats[m.seat] = replace(
                    p, melds=p.melds + ((m.kind, m.source, m.called, m.tiles),)
                )
        for j, p in enumerate(seats):
            f = r[57 + 28 * j]
            if (f >> 2) & 7 != p.reached + 2 * p.double_riichi + 4 * p.ippatsu:
                seats[j] = replace(
                    p,
                    reached=bool(f & 4),
                    double_riichi=bool(f & 8),
                    ippatsu=bool(f & 16),
                )
        return tuple(seats)

    @cached_property
    def observation(self):
        s, r = self.turn, self._row
        start = 40 + 28 * s
        f = r[start + 17]
        win = self.board.quote(r) if r[18] in (3, 4) else None
        return Observation(
            s,
            r[25],
            r[0],
            r[1],
            r[2],
            r[3],
            tuple(r[4:8]),
            self.remaining,
            tuple(r[12 : 12 + r[11]]),
            self.seats,
            self.hand,
            self.choices,
            bool(f & 1),
            self._state.history,
            "majsoul" if r[26] else "tenhou",
            self.previous,
            win,
            bool(f & 64 and r[18] != 4),
            bool(f & 32 and r[18] != 4),
        )

    @classmethod
    def from_table(cls, t):
        """One-time import of a scripted curriculum opening."""
        b = t.board
        g = t._state.game
        o = t.observation
        lane = cls(0, b.game_type, rules=o.rules, previous=t.previous)
        lane._state.game.rng = g.rng
        lane._state.game.wall_transform = g.wall_transform
        lane._state.game.mahjong_tiles = g.mahjong_tiles.copy()
        lane._state.game.tile_index = g.tile_index
        lane._state.history = o.history
        lane._seats = o.seats
        lane._seat_start = len(o.history)
        lane.log = t.log.copy()
        lane._wins = ()
        for key in (
            "round",
            "honba",
            "dealer",
            "turn",
            "observation",
            "choices",
            "phase",
            "result",
            "start_scores",
            "branch_wall_bounds",
            "branch_pair_seed",
        ):
            if hasattr(t, key):
                setattr(lane, key, getattr(t, key))
        _import(lane._snap, t)
        lane._row = lane._snap[:_REPORT].tolist()
        return lane


def _write_players(x, b, o):
    for i, p in enumerate(b.players):
        pos = 40 + i * 28
        x[pos] = len(p.hand)
        x[pos + 1 : pos + 1 + len(p.hand)] = p.hand
        x[pos + 15 : pos + 17] = _mask(p.waiting_type)
        x[pos + 17] = sum((1 << j) for j, k in enumerate(_FLAGS) if getattr(p, k))
        x[pos + 18] = p.pao_who
        melds = o.seats[i].melds
        upgraded = {tiles[0] // 4 for k, _, _, tiles in melds if k == "chakan"}
        for k, source, called, tiles in melds:
            if k == "pon" and tiles[0] // 4 in upgraded:
                continue
            j = pos + 20 + 2 * x[pos + 19]
            x[j : j + 2] = _pack(k, tiles, source, called)
            x[pos + 19] += 1


def oracle_snapshot(t):
    """Only the seat and player rows consumed by the offline oracle.

    Another player may already have accepted ron. These read-only facts
    remain valid through all responses, even when play cannot be resumed
    from a fresh curriculum opening. Do not import the queue or the wall.
    """
    row = np.zeros(152, np.int32)
    o = t.observation
    row[17], row[25] = o.seat, o.game_type
    _write_players(row, t.board, o)
    return row


def _import(x, t):
    b = t.board
    o = t.observation
    if len(o.history) > 128:
        raise ValueError("WU opening exceeds the per-hand event capacity")
    x[533] = len(o.history)
    for j, m in enumerate(o.history):
        code, tiles = _pack(m.kind, m.tiles, max(0, m.source), m.called)
        x[544 + 2 * j : 546 + 2 * j] = (
            code | (m.seat << 12) | (int(m.drawn) << 14),
            tiles,
        )
    x[:10] = (
        o.round_index,
        o.dealer,
        o.honba,
        o.sticks,
        *o.scores,
        t._state.game.tile_index,
        o.remaining,
    )
    x[10:12] = b.num_kan, len(o.indicators)
    x[12 : 12 + len(o.indicators)] = o.indicators
    kind = o.choices[0].kind if o.choices[0].kind != "pass" else o.choices[1].kind
    x[17:20] = o.seat, _KINDS.index(kind), len(o.choices)
    x[20] = o.history[-1].seat if o.history else o.seat
    x[21] = b.agari_tile if b.agari_tile is not None else -1
    x[27] = sum(1 << i for i in b.compute_nm_players())
    if t._state.accepted_wins:
        raise ValueError("Cannot import a partially settled curriculum opening")
    if o.win:
        w = o.win
        x[20] = w.source
        mask = sum(1 << k for k in w.yaku)
        v = dict(zip(w.yaku, w.values, strict=True))
        x[258:264] = o.seat, w.source, w.fu, sum(w.values), v.get(52, 0), v.get(54, 0)
        x[264:266] = np.asarray([mask & 0xFFFFFFFF, mask >> 32], np.uint32).view(
            np.int32
        )
        x[266] = any(37 <= k <= 51 for k in w.yaku)
        x[267] = w.ends
        if w.payments:
            x[270:274] = w.payments
    _write_players(x, b, o)
    for i, p in enumerate(b.players):
        x[306 + 2 * i : 308 + 2 * i] = _mask(tile // 4 for tile in p.thrown)
        x[314 + i] = p.thrown[0] // 4 if p.thrown else -1
    for j, c in enumerate(o.choices):
        args = ()
        if c.kind in _KINDS[5:10]:
            args = t._events[j][0][3][:2]
        x[152 + 2 * j : 154 + 2 * j] = _pack(c.kind, c.tiles, *args)
    if o.history and o.history[-1].kind in ("ankan", "chakan") and kind == "ron":
        x[323] = _KINDS.index(o.history[-1].kind)
    for e in (t._state.offer, *t._state.game.events):
        if e[0] == "defg":
            banned = sorted({int(z) // 4 + 1 for z in e[2]})
            x[318 : 318 + len(banned)] = banned
        if e is t._state.offer:
            continue
        opts = ()
        seat = o.seat
        if e[0] == "defg":
            k, seat = 1, e[1]
        elif e[0] == "agari":
            k, seat = 4, e[1]
            x[20] = e[2][0]
        elif e[0] == "n":
            k, seat, opts = _KINDS.index(e[1]), e[2], e[3]
        elif e[0] == "reach":
            if e[2] == 1:
                continue
            k, seat = 11, e[1]
        elif e[0] == "tuvw":
            k, seat = 12, e[1]
        elif e[0] == "dora":
            k = 13
        elif e[0] == "ryuukyoku":
            k = {"yao9": 10, "": 14, "nm": 14, "reach4": 15, "kaze4": 16, "kan4": 17}[
                e[1]
            ]
            if k == 10:
                seat = e[2]
        else:
            raise ValueError(f"Unsupported WU curriculum event {e[0]}")
        if x[320] >= 20 or x[322] + len(opts) > 64:
            raise ValueError("WU opening queue overflow")
        j = 324 + 4 * x[320]
        x[j : j + 4] = k, seat, x[322], len(opts)
        x[320] += 1
        for source, called, tiles in opts:
            j = 404 + 2 * x[322]
            x[j : j + 2] = _pack(e[1], tiles, source, called)
            x[322] += 1


class Engine:
    """One fleet for each collection shard or PRISM evaluation batch."""

    def __init__(self, tables, walls, *, branch_sources=None):
        tables = list(tables)
        self.walls = walls
        mirrored = branch_sources is None
        if not tables or (mirrored and not walls.bound) or walls.data is None:
            raise ValueError("WU tables require installed walls")
        self.cuda = not isinstance(walls.data, np.ndarray)
        if mirrored and any(
            t.pool is not None or t._state.game not in walls.slot for t in tables
        ):
            raise ValueError("WU lane already active or missing its wall")
        # A device-only trial reads each decision snapshot just once. Its
        # source lane must stay unchanged, even when the same root is reused.
        n = len(tables) if mirrored else len(branch_sources)
        snapshots = []
        for t in tables:
            state = t.pool.states[t.slot] if t.pool is not None else t._snap
            snapshots.append(
                state.read() if isinstance(state, wu_review.Snapshot) else state
            )
        timer = latency.current()
        if timer and timer.phase:
            timer.native["fork_rows"] += n - len({id(t._snap) for t in tables})
        if self.cuda:
            import torch

            device = walls.data.device
            self.states = torch.empty((2 * n, _WIDTH), device=device, dtype=torch.int32)
            if isinstance(snapshots[0], np.ndarray):
                initial = torch.from_numpy(np.stack(snapshots)).to(
                    device, non_blocking=True
                )
            else:
                initial = torch.stack(snapshots)
            if not mirrored:
                ids = torch.tensor(branch_sources, dtype=torch.long).to(
                    device, non_blocking=True
                )
                initial = initial.index_select(0, ids)
            self.states[::2].copy_(initial)
        else:
            self.states = np.empty((2 * n, _WIDTH), np.int32)
            initial = np.stack(snapshots)
            self.states[::2] = initial if mirrored else initial[branch_sources]
        if not mirrored:
            return
        for i, t in enumerate(tables):
            t.pool = self
            t.slot = i * 2
            t._snap = None

    def restart(self, t, seed):
        """Reuse one finished timing lane without disturbing other matches."""
        if t.pool is not self or t.phase != "end":
            raise ValueError("Expected a completed WU match")
        new = Lane(seed, t.game_type, rules=t.board.rules.name)
        new.pool, new.slot = self, t.slot
        self.walls.slot[new._state.game] = self.walls.slot.pop(t._state.game)
        if self.cuda:
            import torch

            self.states[t.slot].copy_(torch.from_numpy(new._snap), non_blocking=True)
        else:
            self.states[t.slot] = new._snap
        new._snap = None
        return new

    @latency.timed("environment")
    @latency.timed("turn")
    def prepare(self, tables, actions, *, deferred=False):
        tables = list(tables)
        n = len(tables)
        if not n:
            return {}
        jobs = np.empty((n, 4), np.int32)
        for i, (t, a) in enumerate(zip(tables, actions, strict=True)):
            if (
                t.pool is not self
                or a < -1
                or (a >= 0 and (t.phase != "play" or a >= len(t.choices)))
            ):
                raise ValueError("Invalid WU table/action")
            jobs[i] = t.slot, t.slot ^ 1, self.walls.slot[t._state.game], a
        if len({t.slot for t in tables}) != n:
            raise ValueError("WU lane stepped twice in one batch")
        if self.cuda:
            import torch

            device = self.states.device
            with torch.cuda.device(device):
                device_jobs = torch.from_numpy(jobs).to(device, non_blocking=True)
                if deferred:
                    return self.defer_jobs(
                        tables, actions, device_jobs, upload=jobs.nbytes
                    )
                rows = self.launch(device_jobs).cpu().numpy()
        else:
            if deferred:
                raise ValueError("deferred table reports require CUDA")
            rows = self.launch(jobs)
        return self.finish(tables, jobs[:, 3], rows, upload=jobs.nbytes)

    def launch(self, jobs):
        n = len(jobs)
        if not self.cuda:
            rows = np.empty((n, _REPORT), np.int32)
            fn = wt_kernels._module().wu_tables
            fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
            fn.restype = None
            fn(
                self.states.ctypes.data,
                jobs.ctypes.data,
                self.walls.data.ctypes.data,
                rows.ctypes.data,
                n,
            )
            return rows

        import torch

        _, launch = wt_kernels._launcher()
        report = torch.empty((n, _REPORT), device=self.states.device, dtype=torch.int32)
        launch("wu_tables", n, self.states, jobs, self.walls.data, report, n)
        return report

    def defer_jobs(self, tables, actions, jobs, *, upload=0):
        """Submit scheduling-device rows, keeping Python only as a log sink."""
        if jobs.shape != (len(tables), 4) or jobs.device != self.states.device:
            raise ValueError("invalid deferred WU routes")
        ready, host = wu_review.stage_report(self.launch(jobs))

        def commit():
            wu_review.wait_report(ready, "prism_report_wait_ns")
            rows = self.finish(tables, actions, host.numpy(), upload=upload)
            for t, action in zip(tables, actions, strict=True):
                t.commit(action, rows.pop(id(t)))

        return commit

    @latency.timed("report_unpack")
    def finish(self, tables, actions, rows, *, upload=0):
        n = len(tables)
        if np.any(rows[:, 39]):
            i = int(np.flatnonzero(rows[:, 39])[0])
            raise RuntimeError(
                f"WU table failure {rows[i, 39]} in lane {tables[i].slot // 2}, action {actions[i]}, version {rows[i, 38]}"
            )
        timer = latency.current()
        if timer and timer.phase:
            timer.native["table_steps"] += n
            if self.cuda:
                timer.native["table_upload"] += upload
                timer.native["table_download"] += rows.nbytes
            timer.native["draws"] += int(rows[:, 28].sum())
            timer.native["melds"] += int(rows[:, 29].sum())
            timer.native["payments"] += int((rows[:, 23] == 8).sum())
            timer.native["draw_prices"] += int(np.isin(rows[:, 23], (1, 2)).sum())
            timer.native["turns"] += sum(
                t.choices[a].kind in ("discard", "riichi")
                for t, a in zip(tables, actions, strict=True)
                if a >= 0
            )
        return {id(t): row for t, row in zip(tables, rows.tolist(), strict=True)}

    def auto_deal(self, slots, wall_ids, deal):
        """Deal closed lanes before publishing their next observation sizes."""
        arrays = (
            self.states,
            self.walls.data,
            self.walls.streams,
            self.walls.mirrored,
            slots,
            wall_ids,
            deal,
        )
        if self.cuda:
            _, launch = wt_kernels._launcher()
            launch("wu_redeal", len(slots), *arrays, len(slots))
        else:
            fn = wt_kernels._module().wu_redeal
            fn.argtypes = [ctypes.c_void_p] * len(arrays) + [ctypes.c_int]
            fn.restype = None
            fn(
                *(
                    a.ctypes.data if isinstance(a, np.ndarray) else a.data_ptr()
                    for a in arrays
                ),
                len(slots),
            )

    def mirror_deals(self, tables, slots, wall_ids):
        """Stage the Python review mirror without blocking input submission."""
        import torch

        rows = torch.as_tensor(self.states)[:, :_REPORT].index_select(0, slots)
        walls = torch.as_tensor(self.walls.data).index_select(0, wall_ids)
        packet = torch.cat((rows, walls), 1)
        ready, host = wu_review.stage_report(packet) if self.cuda else (None, packet)

        def commit():
            if ready is not None:
                wu_review.wait_report(ready, "deal_report_wait_ns")
            results = self.finish(tables, [-1] * len(tables), host[:, :_REPORT].numpy())
            timer = latency.current()
            if timer and timer.phase:
                timer.native["auto_deals"] += len(tables)
            self._commit_deal(tables, results, host[:, _REPORT:])

        return commit

    def deal(self, tables, *, jobs=None, schedule=None):
        import torch

        planned = schedule.planned if schedule is not None else None
        state = None
        if self.walls.streams is not None and tables:
            if jobs is None:
                # Initial normal deals cover the full pool, before any step.
                ids = torch.arange(
                    len(tables), device=self.walls.streams.device, dtype=torch.int32
                )
                jobs = torch.stack(
                    (ids * 2, ids * 2 + 1, ids, torch.full_like(ids, -1)), 1
                )
            state = self.walls.advance(jobs[:, 2].long())
        if jobs is None or not self.cuda:
            results = self.prepare(tables, [-1] * len(tables))
            if planned is not None:
                planned.receive(planned.redeal(schedule.deals, jobs))
        else:
            report = self.launch(jobs)
            # The public-view / PRISM mirror is downstream of the actual deal.
            columns = [report.flatten()]
            if state is not None:
                columns.append(state[:, :136].flatten())
            if planned is not None:
                columns.append(planned.redeal(schedule.deals, jobs))
            host = torch.cat(columns).cpu()
            if planned is not None:
                planned.receive(host)
            report = host[: report.numel()].view_as(report)
            if state is not None:
                state = host[report.numel() : report.numel() + 136 * len(tables)].view(
                    -1, 136
                )
            results = self.finish(tables, [-1] * len(tables), report.numpy())
        self._commit_deal(tables, results, state)

    def _commit_deal(self, tables, results, state):
        if state is not None:
            from .wt_batch import backend_settings

            check = backend_settings()[1]
            for t, row in zip(tables, state[:, :136].numpy(), strict=True):
                game = t._state.game
                if check:
                    expected = game.mahjong_tiles.copy()
                    game.rng.shuffle(expected)
                    if game.wall_transform:
                        game.wall_transform(expected, game.rng)
                    if not np.array_equal(expected, row):
                        raise ValueError("WU resident shuffle mismatch")
                game.mahjong_tiles = row.astype(np.int64)
                t._clear_hand()
            timer = latency.current()
            if timer and timer.phase:
                timer.native["resident_deals"] += len(tables)
                timer.native["deals"] += len(tables)
        for t in tables:
            t.commit(-1, results.pop(id(t)))
