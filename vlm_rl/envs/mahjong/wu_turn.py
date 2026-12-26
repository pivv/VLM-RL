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
    for kind, other, called, *tiles in row[20:].reshape(-1, 7)[: row[19]].tolist():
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


@latency.timed("environment")
def prepare(tables, actions, *, backend=None):
    """Keep the scalar engine available for Web, blind play and old policies."""
    from .wt_batch import backend_settings
    from .wt_kernels import turn_batch

    device, check = backend or backend_settings()
    if not device:
        return {}
    jobs = []
    for t, a in zip(tables, actions, strict=True):
        if (
            t.choices[a].kind in ("discard", "riichi")
            and t.board.play_mode == "self_play"
        ):
            jobs.append((t, t.choices[a].tiles[0]))
    if not jobs:
        return {}
    inputs = np.zeros((len(jobs), 76), np.int32)
    for x, (t, tile) in zip(inputs, jobs, strict=True):
        b = t.board
        p = b.players[t.turn]
        x[:4] = tile, p.last_tsumoed, b.remain_tile_num, b.num_kan
        x[6:8] = _mask(k // 4 for k in p.thrown)
        reached = blocked = 0
        for i in range(4):
            other = b.players[(t.turn + i) % 4]
            if other.is_reached:
                reached |= 1 << i
            if other.is_furiten or other.is_temp_furiten:
                blocked |= 1 << i
            x[8 + i * 2 : 10 + i * 2] = _mask(other.waiting_type)
            size = len(other.hand)
            if size > 14:
                raise ValueError("invalid concealed hand size")
            x[16 + i] = size
            x[20 + i * 14 : 20 + i * 14 + size] = other.hand
        x[4:6] = reached, blocked
    rows = turn_batch(inputs, device)
    result = {}
    for (table, tile), row in zip(jobs, rows, strict=True):
        turn = _unpack(table, tile, row)
        if check:
            turn.validate()
        result[id(table)] = turn
    timer = latency.current()
    if timer and timer.phase:
        timer.native["turns"] += len(result)
    return result


def play(table, action, turns):
    turn = turns.pop(id(table), None)
    if turn is None:
        table.play(action)
    else:
        table.play(action, transition=turn)


def play_batch(pairs):
    if not pairs:
        return
    tables, actions = zip(*pairs, strict=True)
    prepared = prepare(tables, actions)
    for table, action in pairs:
        play(table, action, prepared)
