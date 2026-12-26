"""Batch the private discard transition of our four-seat engine.

Only called after sampling. Neither the observation encoder nor PPO can
inspect these buffers. Each result is valid for exactly one physical move.
"""

from dataclasses import dataclass

import numpy as np

from . import latency
from .hands import waits


def _mask(faces):
    n = 0
    for face in faces:
        n |= 1 << int(face)
    return n & 131071, n >> 17


@dataclass
class Transition:
    board: object
    seat: int
    tile: int
    drawn: bool
    hand: list
    waiting: list
    furiten: bool
    ron: int
    claims: list
    draw: object = None
    meld: object = None
    settlement: object = None
    exhaustive: object = None
    queue: tuple = ()
    permanent: int = 0
    temporary: int = 0
    clear_safe: bool = False
    check: bool = False

    def events(self):
        """Materialize the private kernel's queue, preserving every ron offer."""
        b, seat = self.board, self.seat
        out = []
        for event in self.queue:
            if event <= 3:
                target = (seat + event) % 4
                wins = b.compute_agari_availables(target, seat, self.tile, "ron")
                if wins:
                    out.append(("agari", target, wins[0]))
            elif event == 4:
                out.append(("reach", seat, 2))
            elif event <= 7:
                out.append(("ryuukyoku", ("reach4", "kaze4", "kan4")[event - 5]))
            elif event == 8:
                nagashi, scores, _ = self.exhaustive
                out.append(("ryuukyoku", "nm" if nagashi else "", scores))
            elif event == 9:
                out.extend(self.claims)
            elif event == 10:
                out.append(("tuvw", (seat + 1) % 4))
            else:
                raise ValueError("unknown native discard event")
        return out

    def apply_flags(self):
        players = self.board.players
        if self.clear_safe:
            players[self.seat].safe_tile_types.clear()
        for i in range(4):
            player = players[(self.seat + i) % 4]
            if i:
                player.safe_tile_types.append(self.tile // 4)
            player.is_furiten = bool(self.permanent & (1 << i))
            player.is_temp_furiten = bool(self.temporary & (1 << i))

    def check_events(self, reference):
        offers = self.events()

        def equal(x, y):
            if x[0] == y[0] == "ryuukyoku" and len(x) == len(y) == 3:
                return x[1] == y[1] and np.array_equal(x[2], y[2])
            return x == y

        if len(offers) != len(reference) or not all(
            equal(x, y) for x, y in zip(offers, reference, strict=True)
        ):
            raise ValueError(
                f"WU discard event queue mismatch {offers!r} != {reference!r}"
            )
        for i in range(4):
            p = self.board.players[(self.seat + i) % 4]
            if (p.is_furiten, p.is_temp_furiten) != (
                bool(self.permanent & (1 << i)),
                bool(self.temporary & (1 << i)),
            ):
                raise ValueError(f"WU furiten mismatch for relative seat {i}")

    def validate(self):
        """Test/preflight only. Compare all physical candidates, including order."""
        board, seat, tile = self.board, self.seat, self.tile
        player = board.players[seat]
        after = list(player.hand)
        after.remove(tile)
        counts = np.bincount([t // 4 for t in after], minlength=34)
        expected = player.waiting_type if self.drawn else waits(counts)
        ron = 0
        claims = []
        for i in (1, 2, 3):
            target = (seat + i) % 4
            other = board.players[target]
            if (
                not other.is_furiten
                and not other.is_temp_furiten
                and tile // 4 in other.waiting_type
            ):
                ron |= 1 << i
            if not board.remain_tile_num or other.is_reached:
                continue
            for kind in ("pon", "daiminkan"):
                if kind == "daiminkan" and board.num_kan >= 4:
                    continue
                opts = getattr(board, "compute_" + kind + "_availables")(
                    target, seat, tile
                )
                if opts:
                    claims.append(("n", kind, target, opts))
        target = (seat + 1) % 4
        if board.remain_tile_num and not board.players[target].is_reached:
            opts = board.compute_chi_availables(target, seat, tile)
            if opts:
                claims.append(("n", "chi", target, opts))
        fields = {
            "hand": self.hand == sorted(after),
            "tsumogiri": self.drawn
            == bool(player.last_tsumoed and player.hand[-1] == tile),
            "waits": self.waiting == list(expected),
            "furiten": self.furiten
            == any(t // 4 in expected for t in [*player.thrown, tile]),
            "ron": self.ron == ron,
            "calls": self.claims == claims,
        }
        if not all(fields.values()):
            raise ValueError(f"WU private transition mismatch {fields}")


def _unpack(table, tile, row):
    if not row[0]:
        raise ValueError("invalid WU discard in native batch")
    seat = table.turn
    n = len(table.board.players[seat].hand) - 1
    wait = int(row[4]) | (int(row[5]) << 17)
    waiting = []
    while wait:
        bit = wait & -wait
        waiting.append(bit.bit_length() - 1)
        wait -= bit
    claims = []
    for kind, other, called, *tiles in row[20:384].reshape(-1, 7)[: row[19]].tolist():
        k = {5: "chi", 6: "pon", 7: "daiminkan"}[kind]
        s = (seat + other) % 4
        if not claims or claims[-1][1:3] != (k, s):
            claims.append(("n", k, s, []))
        claims[-1][-1].append((seat, called, tiles if kind == 7 else tiles[:3]))
    return Transition(
        table.board,
        seat,
        tile,
        bool(row[1]),
        row[6 : 6 + n].tolist(),
        waiting,
        bool(row[2]),
        int(row[3]),
        claims,
    )


@dataclass
class Draw:
    seat: int
    tile: int
    hand: list
    reach: bool
    nine: bool
    tsumo: bool
    ankan: list
    added: int
    ready: list
    check: bool

    def offers(self, b, seat, tile):
        p = b.players[seat]
        if seat != self.seat or tile != self.tile or self.hand != p.hand:
            raise ValueError("stale WU draw")
        ankan = [(seat, -1, list(range(f * 4, f * 4 + 4))) for f in self.ankan]
        chakan = []
        for i, pon in enumerate(p.pons):
            j = (self.added >> (4 * i)) & 15
            if j:
                chakan.append(
                    (p.pons_from_who[i], p.pons_called[i], pon + [self.hand[j - 1]])
                )
        if self.check:
            allowed = b.remain_tile_num > 0 and b.num_kan < 4
            a = (
                (
                    b.compute_reach_ankan_availables(seat, tile)
                    if p.is_reached
                    else b.compute_ankan_availables(seat)
                )
                if allowed
                else []
            )
            c = (
                b.compute_chakan_availables(seat)
                if allowed and not p.is_reached
                else []
            )
            expected = (
                [
                    int(b.compute_hand_is_tenpai(p.hand[:i] + p.hand[i + 1 :]))
                    for i in range(len(p.hand))
                ]
                if self.reach
                else [0] * len(p.hand)
            )
            if (ankan, chakan, self.nine, self.reach, self.tsumo, self.ready) != (
                a,
                c,
                b.check_yao9(seat),
                b.check_reach_available(seat),
                tile // 4 in p.waiting_type,
                expected,
            ):
                raise ValueError("WU draw candidates differ from scalar engine")
        return ankan, chakan


@dataclass
class Meld:
    event: tuple
    hand: list
    forbidden: list
    waiting: list
    furiten: bool
    check: bool


def _faces(pair):
    x = int(pair[0]) | (int(pair[1]) << 17)
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x -= bit


def _intent(table, index):
    c = table.choices[index]
    b = table.board
    if b.play_mode != "self_play":
        return None
    if table._state.offer[0] == "agari":
        pending = table._state.game.events
        if not pending or pending[0][0] != "agari":
            wins = table._state.accepted_wins + tuple(table._events[index])
            if wins and not (len(wins) == 3 and not b.rules.triple_ron):
                return 10, -1, wins
    if c.kind in ("discard", "riichi"):
        return 1, 1 if b.remain_tile_num else -1, 0
    if c.kind == "pass":
        # Only a run of notifications before the next draw is automatic.
        # A claim or a pending ron returns control to the policy first.
        offset = 0
        for event in table._state.game.events:
            if event[0] == "tuvw":
                return 2, (event[1] - table.turn) % 4, offset
            if event[0] == "dora":
                offset += 1
            elif event[0] != "reach":
                break
        return None
    kind = {"chi": 5, "pon": 6, "daiminkan": 7, "ankan": 8, "chakan": 9}.get(c.kind)
    if not kind:
        return None
    offset = (kind == 8) + (kind >= 8 and b.players[table.turn].last_minkanned)
    return kind, 0 if kind >= 7 else -1, offset


def _packet(t, a, intent, x):
    b = t.board
    p = b.players[t.turn]
    kind, nxt, offset = intent
    if kind == 10:
        wins = offset
        n = len(b.dora_indicators)
        x[76] = 10
        x[95:101] = t.turn, b.oya, b.combo, b.reach_stick, len(wins), n
        for j, (_, seat, (source, _, fu, style, types, values)) in enumerate(wins):
            q = b.players[seat]
            liable = q.pao_who
            split = (
                8000
                * sum(
                    int(v) // 13
                    for k, v in zip(types, values, strict=True)
                    if k in (39, 49)
                )
                if b.rules.split_liability and liable >= 0
                else -1
            )
            cards = []
            if q.is_reached and style == "yaku":
                cards = list(q.hand)
                if source != seat:
                    cards.append(b.agari_tile)
                cards.extend(t for meld in q.ankans for t in meld)
            if len(cards) > 18:
                raise ValueError("bad WU scoring hand")
            start = 107 + j * 26
            x[start : start + 8] = (
                seat,
                source,
                liable,
                split,
                sum(values),
                style == "yakuman",
                fu,
                len(cards),
            )
            x[start + 8 : start + 8 + len(cards)] = cards
        return
    if kind == 1 and b.remain_tile_num == 0:
        from .hands import ORPHANS

        x[106] = sum(
            1 << i
            for i, q in enumerate(b.players)
            if not q.is_called_by_other
            and all(tile // 4 in ORPHANS for tile in q.thrown)
        )
    x[0:4] = (
        t.choices[a].tiles[0] if kind == 1 else -1,
        p.last_tsumoed,
        b.remain_tile_num,
        b.num_kan,
    )
    x[6:8] = _mask(k // 4 for k in p.thrown)
    if kind == 1:
        x[95:97] = t.turn, b.oya
        x[187:189] = p.is_ready_to_reach or t.choices[a].kind == "riichi", p.is_first
    reached = blocked = 0
    for i in range(4):
        other = b.players[(t.turn + i) % 4]
        if other.is_reached:
            reached |= 1 << i
        if kind == 1:
            if other.is_furiten:
                x[185] |= 1 << i
            if other.is_temp_furiten:
                x[186] |= 1 << i
            if i and p.is_first:
                x[188 + i] = other.thrown[0] // 4 if other.thrown else -1
            if b.num_kan == 4:
                x[192 + i] = (
                    len(other.daiminkans) + len(other.chakans) + len(other.ankans)
                )
        if other.is_furiten or other.is_temp_furiten:
            blocked |= 1 << i
        if kind != 1 and i != nxt and i != 0:
            continue
        x[8 + i * 2 : 10 + i * 2] = _mask(other.waiting_type)
        size = len(other.hand)
        if size > 14:
            raise ValueError("invalid concealed hand size")
        x[16 + i] = size
        x[20 + i * 14 : 20 + i * 14 + size] = other.hand
    x[4:6] = reached, blocked
    x[76] = kind
    if kind >= 5:
        _, called, tiles = t._events[a][0][3]
        x[77] = called
        x[78 : 78 + len(tiles)] = tiles
    x[82:84] = nxt, offset
    if nxt < 0:
        return
    seat = (t.turn + nxt) % 4
    q = b.players[seat]
    closed = b.check_player_is_menzen(seat) and kind not in (7, 9)
    pons = [pon[0] // 4 for pon in q.pons if kind != 9 or pon[0] // 4 != x[78] // 4]
    x[87:91] = closed, q.is_first and kind < 5, b.player_scores[seat], len(pons)
    x[91 : 91 + len(pons)] = pons


def _decode(t, a, intent, row, check):
    kind, nxt, _ = intent
    if not row[0]:
        raise ValueError("invalid WU transition")
    if kind == 1:
        turn = _unpack(t, t.choices[a].tiles[0], row)
        turn.queue = tuple(e for e in row[448:458].tolist() if e)
        if not turn.queue or turn.queue[-1] != 10:
            raise ValueError("incomplete WU event queue")
        turn.permanent, turn.temporary, clear = row[458:461].tolist()
        turn.clear_safe = bool(clear)
        turn.check = check
        if check:
            turn.validate()
    else:
        turn = Transition(t.board, t.turn, -1, False, [], [], False, 0, [])
    hand = row[385 : 385 + int(row[384])].tolist()
    if row[401]:
        turn.draw = Draw(
            (t.turn + nxt) % 4,
            int(row[401]) - 1,
            hand,
            bool(row[402]),
            bool(row[403]),
            bool(row[404]),
            list(_faces(row[405:407])),
            int(row[407]),
            row[408 : 408 + len(hand)].tolist(),
            check,
        )
    if kind == 1 and not t.board.remain_tile_num:
        turn.exhaustive = (bool(row[422]), row[423:427].astype(np.int64), check)
    if kind == 10:
        turn.settlement = (row[427:448].reshape(3, 7).astype(np.int64), check)
    elif kind >= 5:
        banned = [(f - 1) * 4 + i for f in row[399:401].tolist() if f for i in range(4)]
        turn.meld = Meld(
            t._events[a][0],
            hand[:-1] if turn.draw else hand,
            banned,
            list(_faces(row[4:6])),
            bool(row[2]),
            check,
        )
    return turn


@latency.timed("environment")
@latency.timed("turn")
def prepare(tables, actions, *, backend=None, walls=None, roots=None):
    """Compile actions and any subsequent automatic draws as one private batch."""
    from .wt_batch import backend_settings
    from .wt_kernels import turn_batch

    device, check = backend or backend_settings()
    if not device:
        return {}
    jobs = [
        (t, a, intent)
        for t, a in zip(tables, actions, strict=True)
        if (intent := _intent(t, a)) is not None
    ]
    if not jobs:
        return {}
    if walls is None:
        from .wu_wall import WallPool

        walls = WallPool()
    if not walls.bound:
        walls.reset([t for t, _, _ in jobs], device)
    # Only the first PRISM decision repeats the same private state across
    # trials. Clone those packets on device and bind each to its own wall.
    repeat = None
    sources = jobs
    if roots is not None:
        sources = []
        slots = {}
        repeat = np.empty((len(jobs), 2), np.int64)
        for j, (t, a, intent) in enumerate(jobs):
            key = (roots[id(t)], a)
            if key not in slots:
                slots[key] = len(sources)
                sources.append((t, a, intent))
            repeat[j] = slots[key], walls.slot[t._state.game]
    inputs = np.zeros((len(sources), 198), np.int32)
    for x, (t, a, intent) in zip(inputs, sources, strict=True):
        _packet(t, a, intent, x)
        game = t._state.game
        x[196:] = walls.slot[game], game.tile_index
    rows = turn_batch(inputs, device, walls.data, repeat=repeat)
    result = {
        id(t): _decode(t, a, intent, row, check)
        for (t, a, intent), row in zip(jobs, rows, strict=True)
    }
    timer = latency.current()
    if timer and timer.phase:
        timer.native["fork_rows"] += len(jobs) - len(sources)
        timer.native["turns"] += sum(v.tile >= 0 for v in result.values())
        timer.native["payments"] += sum(
            v.settlement is not None for v in result.values()
        )
        timer.native["draw_prices"] += sum(
            v.exhaustive is not None for v in result.values()
        )
        timer.native["melds"] += sum(v.meld is not None for v in result.values())
    return result


@latency.timed("events")
def play(table, action, turns):
    turn = turns.pop(id(table), None)
    if turn is None:
        table.play(action)
    else:
        table.play(action, transition=turn)


def play_batch(pairs, *, walls=None, roots=None):
    if not pairs:
        return
    tables, actions = zip(*pairs, strict=True)
    from .wu_table import Lane

    if isinstance(tables[0], Lane):
        prepared = tables[0].pool.prepare(tables, actions)
        for table, action in pairs:
            table.commit(action, prepared.pop(id(table)))
        return
    prepared = prepare(tables, actions, walls=walls, roots=roots)
    for table, action in pairs:
        play(table, action, prepared)
