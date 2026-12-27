"""Sparse WU score and wait jobs for the variable-width decisions.

A job is identified by the original physical option and, for a mandatory
follow-up, the discard chosen by the preview actor. No hidden state is used.
"""

import ctypes
from dataclasses import replace

import numpy as np

from . import extra_routes
from .policy import FACE, KINDS, PLAIN_FACE, RESPONSES

DETAIL = 1574
PRICE = 12
YAKU_BITS = np.arange(55)


def _context(o, index, begin, end, utility):
    red = set() if o.game_type & 2 else {16, 52, 88}
    owned = set(o.hand)
    owned.update(t for *_, tiles in o.seats[o.seat].melds for t in tiles)
    visible = owned.union(o.indicators)
    visible.update(t for event in o.history for t in event.tiles)
    visible_red = sum(1 << (t // 36) for t in red & visible)
    first = not o.seats[o.seat].discards and not any(s.melds for s in o.seats)
    w = o.win
    multi = False
    pays = [0] * 4
    if w and w.payments:
        pays = [w.payments[(o.seat + j) % 4] for j in range(4)]
        multi = any(
            all(t // 4 != c.tiles[0] // 4 for t in p.discards)
            for c in o.choices
            if c.kind == "ron"
            for k, p in enumerate(o.seats)
            if k not in (o.seat, w.source)
        )
    mask = sum(1 << k for k in set(w.yaku)) if w else 0
    return (
        index,
        begin,
        end,
        *utility,
        first,
        len(owned & red),
        visible_red,
        bool(w and w.payments),
        w.points // 100 if w else 0,
        sum(w.values) if w else 0,
        w.fu if w else 0,
        *((mask >> (j * 16)) & 65535 for j in range(4)),
        *pays,
        bool(w and w.ends),
        bool(w and w.ura_possible),
        multi,
        len(o.choices) > 1 and o.choices[1].kind == "ron",
    )


def _variants(o, lane, plan, after, before, offset):
    faces = PLAIN_FACE if o.game_type & 2 else FACE
    me = o.seats[o.seat]
    original = [(kind, t) for kind, _, _, t in me.melds]
    posts = dict(plan)
    reaches = {c.tiles[0] for c in o.choices if c.kind == "riichi"}
    ordinary = {}
    jobs = []
    selection = []
    seen = set()
    for a, c in enumerate(o.choices):
        discard = c.kind in ("riichi", "discard")
        kind = {"discard": 1, "riichi": 11, "pass": 2}.get(c.kind)
        if kind is None:
            kind = 3 + RESPONSES.index(c.kind)
        key = (
            c.kind,
            tuple(sorted(faces[t] for t in c.tiles)),
            discard and o.drawn and c.tiles[0] == o.hand[-1],
        )
        masked = key in seen
        seen.add(key)
        declared = (1 if kind == 11 else -1) if discard and c.tiles[0] in reaches else 0
        melds = original + ([(c.kind, c.tiles)] if 3 <= kind <= 7 else [])
        group = (lane, extra_routes.pack_melds(melds))
        variants = {}
        options = [c.tiles[0] if discard else -1]
        if not masked and a in posts:
            options = [d.tiles[0] for d in posts[a].choices]
        for tile in options:
            j = pre = -1
            if not masked and kind not in (8, 9, 10):
                j = after[group][tile // 4]
                pre = before[group] if tile >= 0 else j
            pos = offset + len(jobs)
            if kind == 1 and not masked:
                ordinary[tile] = pos
            variants[tile if a in posts and not masked else -1] = pos
            jobs.append(
                (
                    a,
                    kind,
                    declared,
                    masked,
                    len(c.tiles),
                    *c.tiles,
                    *([0] * (4 - len(c.tiles))),
                    j,
                    pre,
                    tile,
                    -1,
                )
            )
        selection.append(variants)
    for i, row in enumerate(jobs):
        if row[1] == 11 and not row[3]:
            jobs[i] = (*row[:-1], ordinary[row[-2]])
    return jobs, selection


class QuoteBank:
    def __init__(self, packet, required):
        contexts = []
        cuts = []
        self.mapping = {}
        self.covered = set()
        self.device = None
        if len(required):
            after, before = packet.structural
            for i in required:
                if not packet.views[i, 10]:
                    continue
                if i < packet.lanes:
                    o, lane = packet.observations[i], i
                    plan = packet.planned[i]
                else:
                    o, _, index = packet.posts[i - packet.lanes]
                    lane = packet.jobs_in[index][-2]
                    plan = ()
                try:
                    jobs, mapping = _variants(o, lane, plan, after, before, len(cuts))
                except KeyError:
                    # Incomplete externally constructed public snapshots
                    # must not be matched to a different hand or cut.
                    continue
                contexts.append(
                    _context(o, i, len(cuts), len(cuts) + len(jobs), packet.utility)
                )
                cuts.extend(jobs)
                self.mapping[id(o)] = mapping
                self.covered.add(i)
        self.contexts = np.asarray(contexts, np.int32).reshape(-1, 26)
        self.jobs = np.asarray(cuts, np.int32).reshape(-1, 13)

    def cpu(self, module, packet, hands, safety, tokens, extra):
        if not self.covered:
            return
        fn = module.wu_quotes
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2
        self.host = np.zeros((len(self.jobs), DETAIL), np.int16)
        args = (
            packet.views,
            packet.events,
            self.contexts,
            self.jobs,
            hands,
            safety,
            tokens,
            extra,
            self.host,
        )
        fn(*(x.ctypes.data for x in args), packet.stride, len(self.contexts))

    def cuda(self, launch, packet, hands, safety, tokens, extra):
        if not self.covered:
            return
        self.device = self.issue(
            launch, packet, hands, safety, tokens, extra, self.contexts, self.jobs
        )
        self.download()

    @staticmethod
    def issue(launch, packet, hands, safety, tokens, extra, contexts, jobs):
        import torch

        output = torch.zeros(
            (len(jobs), DETAIL), device=hands.device, dtype=torch.int16
        )
        launch(
            "wu_quotes",
            len(contexts),
            packet.view_device,
            packet.event_device,
            contexts
            if isinstance(contexts, torch.Tensor)
            else torch.from_numpy(contexts).to(hands.device, non_blocking=True),
            jobs
            if isinstance(jobs, torch.Tensor)
            else torch.from_numpy(jobs).to(hands.device, non_blocking=True),
            hands,
            safety,
            tokens,
            extra,
            output,
            packet.stride,
            len(contexts),
        )
        return output

    def download(self):
        import torch

        staging = torch.empty_like(self.device, device="cpu", pin_memory=True)
        staging.copy_(self.device, non_blocking=True)
        self.transfer = (
            staging,
            torch.cuda.current_stream(self.device.device).record_event(),
        )

    def finish(self):
        if self.device is not None:
            staging, done = self.transfer
            done.synchronize()
            self.host = staging.numpy()
            del self.transfer

    def select(self, o, common, followups):
        """Materialize the compact native records in the existing PPO schema."""
        variants = self.mapping[id(o)]
        ids = [m[followups.get(i, -1)] for i, m in enumerate(variants)]
        x = self.host[ids]
        f = x[:, :78].view(np.float32)
        choices = x[:, 78:89].astype(np.int64)
        active = choices[:, 0] != 0
        shape = common.shape.copy()
        if o.choices[0].kind == "discard":
            by_face = {
                c.tiles[0] // 4: i
                for i, c in enumerate(o.choices)
                if c.kind == "discard" and active[i]
            }
            for j, t in enumerate(o.hand):
                if t // 4 in by_face:
                    shape[j] = f[by_face[t // 4], 33:]
        waits = common.wait_codes.copy()
        waits[4:] = x[:, 650:684]
        standing = np.flatnonzero(x[:, 685])
        ref = (
            x[standing[-1], 514:650].reshape(34, 4).copy()
            if len(standing)
            else common.draw_faces
        )
        selected = x[active]
        sizes = selected[:, 684].astype(np.int64)
        lengths = np.maximum(sizes, 1)
        plans = np.empty((len(selected), 137), np.int16)
        plans[:, 0] = np.cumsum(lengths)
        plans[:, 1:] = selected[:, 378:514]
        parents = np.repeat(np.arange(len(selected)), lengths)
        outcomes = selected[parents, 146:378].copy()
        ippatsu = np.zeros((len(parents), 2), np.int16)
        priced = sizes[parents] > 0
        if priced.any():
            positions = np.arange(len(parents)) - np.repeat(
                np.cumsum(lengths) - lengths, lengths
            )
            quotes = selected[:, 686:].reshape(len(selected), 74, PRICE)[
                parents[priced], positions[priced]
            ]
            outcomes[priced, 2:4] = quotes[:, :2]
            outcomes[priced, 22:26] = quotes[:, 2:6]
            outcomes[priced, 26:81] = (
                quotes[:, 6 + YAKU_BITS // 16] >> (YAKU_BITS % 16)
            ) & 1
            ippatsu[priced] = quotes[:, 10:12]
        offer = KINDS.index(o.choices[1].kind) if o.choices[0].kind == "pass" else 3
        return replace(
            common,
            choices=choices,
            offer=offer,
            shape=shape,
            candidates=x[:, 89:146].copy(),
            outcomes=outcomes,
            rank_quotes=f[:, :33].copy(),
            wait_codes=waits,
            draw_faces=ref,
            choice_draws=plans,
            ippatsu_quotes=ippatsu,
        )
