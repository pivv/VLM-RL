"""WU discard observations and supervised labels. No PPO actions or rewards are imported."""

import zlib
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from experiments.mahjong_style_joint import light_input
from experiments.mahjong_tenhou_archive import hands, ints, public_events
from vlm_rl.envs.mahjong import (
    discard_calls,
    dora_forecast,
    placement,
    rival_shape,
    shape,
    turn_forecast,
    wait_profiles,
    wu_link,
)
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong.board import MahjongBoard
from vlm_rl.envs.mahjong.env import decision_view
from vlm_rl.envs.mahjong.history import EMPTY
from vlm_rl.envs.mahjong.safety import face_safety


@dataclass
class Cut:
    view: object
    tile: int
    declare: bool
    ready: bool
    call: tuple | None = None
    stance: object = None

    def response(self, other):
        # Same logic as native/wu_link.hpp response(), separately per observer.
        v = self.view
        if v.seats[v.seat].reached:
            return -1
        if self.stance is None:
            faces = {c.tiles[0] // 4 for c in v.choices if c.kind == "discard"}
            self.stance = [-1] * 4
            if len(faces) > 1:
                counts = np.bincount(np.asarray(v.hand) // 4, minlength=34)
                sh = {}
                for f in faces:
                    counts[f] -= 1
                    sh[f] = shape.distance(counts)[0]
                    counts[f] += 1
                best = min(sh.values())
                before = sh.get(v.hand[-1] // 4, 99) if v.drawn else 99
                chosen = self.tile // 4
                for j, safe in enumerate(face_safety(v)):
                    known = {f for f in faces if safe[f]}
                    value = 3
                    if not known:
                        value = 4
                    elif chosen in known:
                        if known != faces and sh[chosen] > best:
                            value = 2
                    elif sh[chosen] == best:
                        value = 0 if best < before < 99 else 1
                    self.stance[j] = value
        return self.stance[other]


def widths(state, seats):
    stock = 4 - (4 * state[54:88]).round().astype(int) - seats[:3, 63:97].sum(0)
    if (stock < 0).any():
        raise ValueError("inconsistent known copies")
    result = np.full((3, 3), -1, np.int16)
    for j, row in enumerate(seats[:3]):
        dist, useful = shape.distance(row[63:97])
        if dist > 0:
            result[0, j] = min(dist - 1, 2)
        if not useful:
            continue
        copies = sum(int(stock[f]) for f in range(34) if useful & (1 << f))
        limits = rival_shape.IMPROVE if dist else rival_shape.WAIT
        result[1 if dist else 2, j] = sum(copies > k for k in limits)
    return result


def interactions(link, cuts, i, held, scores, wins):
    """Observed quiet/riichi scenario only. Skip the immediate losing cut."""
    cut = cuts[i]
    v = cut.view
    if i == len(cuts) - 1 and any(
        payer == v.seat and seat != payer for seat, payer, _ in wins
    ):
        return
    link[wu_link.INTERACTION] = int(cut.declare)
    targets = link[wu_link.INTERACTION + 1 :].reshape(4, 24)
    order = [(v.seat + j) % 4 for j in range(4)]
    future = [[c for c in cuts[i + 1 :] if c.view.seat == a][:3] for a in range(4)]
    dealer = (v.dealer - v.round_index) % 4
    for j, a in enumerate(order):
        row = targets[j]
        row[3:6] = 34
        for k, c in enumerate(future[a]):
            if c.tile in held[a]:
                row[3 + k] = c.tile // 4
        nxt = future[a][0] if future[a] else None
        prior = next((c for c in reversed(cuts[:i]) if c.view.seat == a), None)
        if nxt and not nxt.view.seats[a].reached:
            view = nxt.view
            if (
                view.scores[a] >= 10
                and view.remaining >= 4
                and all(m[0] == "ankan" for m in view.seats[a].melds)
            ):
                row[0] = 1 if nxt.declare else 2 if nxt.ready else 0
        draw = next((value for w, p, value in wins if w == p == a), None)
        row[1] = int(draw is not None)
        if draw is not None:
            row[2] = draw
        for k in range(3):
            b = (a + k + 1) % 4
            pair = row[6 + 6 * k : 12 + 6 * k]
            if nxt:
                pair[0] = nxt.response(b)
                if prior and pair[0] in (0, 1, 2) and prior.response(b) in (0, 1):
                    pair[1] = int(pair[0] == 2)
            loss = next((value for w, p, value in wins if w == b and p == a), None)
            pair[2] = int(loss is not None)
            if loss is not None:
                pair[3] = loss
                if placement.index(v.scores, a, dealer) < placement.index(
                    v.scores, b, dealer
                ):
                    pair[4] = int(
                        placement.index(scores, a, dealer)
                        > placement.index(scores, b, dealer)
                    )
            if future[b]:
                call = future[b][0].call
                pair[5] = int(call is not None and call[0] == a)


class Hand:
    def __init__(self):
        self.cuts = []
        self.samples = {}
        self.timeline = turn_forecast.Timeline()

    def call(self, seat, kind):
        if kind in discard_calls.CALLS:
            self.cuts[-1].call = (seat, kind)

    def cut(self, board, view, tile, declare, sample):
        i = len(self.cuts)
        seat = view.seat
        if not i:
            self.timeline.start(board)
        keep = sample and not view.seats[seat].reached and len(view.choices) > 1
        if keep:
            link = np.full(wu_link.WIDTH, -1, np.int16)
            link[wu_link.HIDDEN_DORA] = dora_forecast.target(board, view)
            y = link[:820].reshape(4, 205)
            y[:] = op.discard_targets(
                board,
                view,
                points=True,
                public_players=True,
                calls=True,
                opponent_tiles=True,
                rank_changes=True,
                turn_forecasts=True,
            )
            self.timeline.record(i, seat, True)
            y[:, op.STAGE] = np.roll(self.timeline.stage, -seat - 1)
            codes = link[824:960].reshape(4, 34)
            codes.fill(0)
            for j, row in enumerate(y):
                if row[0] == 1:
                    counts = tuple(row[63:97].tolist())
                    for f in np.flatnonzero(row[1:35] == 1):
                        codes[(j + 1) % 4, f] = wait_profiles.shape_code(counts, int(f))
            held = [set(p.hand) for p in board.players]
            self.samples[i] = link, held
        from vlm_rl.envs.mahjong.hands import waits

        hand = list(view.hand)
        hand.remove(tile)
        waiting = waits(np.bincount(np.asarray(hand, dtype=int) // 4, minlength=34))
        self.timeline.advance(
            seat, waiting, declared=declare, reached=view.seats[seat].reached
        )
        self.cuts.append(Cut(view, tile, declare, bool(waiting)))

    def finish(self, scores, wins):
        for i, (link, held) in self.samples.items():
            c = self.cuts[i]
            v = c.view
            y = link[:820].reshape(4, 205)
            for j in range(4):
                y[j, op.TURNS] = self.timeline.future(i, (v.seat + j + 1) % 4)
            slot = v.hand.index(c.tile)
            pending = discard_calls.begin(y, v.seat, slot)
            if c.call:
                discard_calls.observe(pending, *c.call)
            interactions(link, self.cuts, i, held, scores, wins)
            state, tokens, _, riichi, river, safety = light_input(v)
            legal = np.zeros(14, np.uint8)
            for choice in v.choices:
                if choice.kind == "discard":
                    legal[v.hand.index(choice.tiles[0])] = 1
            # Never export concealed rival hands, future events or scores as inputs.
            yield (
                state,
                tokens.astype(np.int16),
                riichi,
                river,
                safety,
                legal,
                slot,
                link,
                widths(state, y),
            )


def settlement(events):
    scores = None
    wins = []
    for item in events:
        if "sc" not in item.attrib:
            raise ValueError("settlement missing")
        sc = np.array(ints(item.attrib["sc"])).reshape(4, 2)
        if scores is None:
            scores = sc[:, 0].copy()
        scores += sc[:, 1]
        if item.tag.lower() == "agari":
            w, p = int(item.attrib["who"]), int(item.attrib["fromWho"])
            # Exclude sticks and include honba. For ron use the payer's loss.
            gain = -sum(sc[j, 1] for j in range(4) if j != w) if p == w else -sc[p, 1]
            wins.append((w, p, int(gain)))
    if scores is None:
        raise ValueError("missing final scores")
    return scores, wins


def xml_rows(blob, samples, rng):
    root = ET.fromstring(zlib.decompress(blob, 47))
    ends = []
    for item in root:
        tag = item.tag.lower()
        if tag == "go" and int(item.attrib["type"]) != 169:
            raise ValueError("not a 00a9 game")
        if tag == "init":
            ends.append([])
        if tag in ("agari", "ryuukyoku"):
            ends[-1].append(item)
    for events, end in zip(hands(root), ends, strict=True):
        board = MahjongBoard(169, play_mode="log_self_play")
        trace = Hand()
        moves = []
        reach = None
        n = sum(e[0] == "defg" for e in events)
        # Uniform within each portion, never select by the result.
        parts = min(n, samples)
        chosen = {
            rng.randrange(k * n // parts, (k + 1) * n // parts) for k in range(parts)
        }
        for e, move in public_events(events):
            kind = e[0]
            if kind == "reach" and e[2] == 1:
                reach = e
                continue
            if kind == "defg":
                s, t = e[1:3]
                v = decision_view(
                    board,
                    s,
                    ("defg", s, board.players[s].tiles_cannot_be_thrown),
                    tuple(moves),
                    EMPTY,
                )[0]
                trace.cut(board, v, t, reach is not None, len(trace.cuts) in chosen)
                if reach:
                    board.process_reach(reach)
                    reach = None
            if kind == "n":
                trace.call(e[2], e[1])
            getattr(board, "process_" + kind)(e)
            if move:
                moves.append(move)
        yield from trace.finish(*settlement(end))
