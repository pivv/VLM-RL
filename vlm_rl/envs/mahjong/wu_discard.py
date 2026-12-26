"""WU ordinary discard assembly. Host and CUDA use the same native function.

Packets are public observation data, never engine snapshots. The native
decision is atomic. A non-ordinary lane takes the existing full encoder.
"""

import ctypes

import numpy as np

from . import latency

# Keep in sync with the static assertions in native/wu_discard.hpp.
VIEW = 106
EVENT = 10
ROW = 6820


def _packet(obs, cuts, before):
    from .hands import ORPHANS
    from .policy import KINDS
    from .scoring import Scoring

    hand = obs.hand
    actions = obs.choices
    if (
        before is None
        or not 1 <= len(actions) <= 14
        or not 1 <= len(hand) <= 14
        or len(obs.indicators) > 5
        or obs.remaining < 5
        or obs.seats[obs.seat].reached
        or any(c.kind != "discard" for c in actions)
    ):
        return None
    if any(len(c.tiles) != 1 or c.tiles[0] not in hand for c in actions):
        return None
    ids = [c.tiles[0] for c in actions]
    events = []
    # Synthetic lessons sometimes have a partial public timeline. The WU
    # hand shape and the structural shanten engine then use distinct counts.
    seen = set(hand) | set(obs.indicators)
    for move in obs.history:
        size = len(move.tiles)
        kind = KINDS.index(move.kind)
        if not 3 <= kind <= 9 or size != (1 if kind <= 4 else 3 if kind <= 6 else 4):
            return None
        seen.update(move.tiles)
        events.append(
            (
                kind,
                move.seat,
                move.source,
                move.drawn,
                move.called,
                size,
                *move.tiles,
                *([0] * (4 - size)),
            )
        )
    if any(not 0 <= t < 136 for t in seen):
        return None
    seats = obs.seats[obs.seat :] + obs.seats[: obs.seat]
    riichi, alive, sets, bonuses, rivers, declarations = [], [], [], [], [], []
    for i, seat in enumerate(seats):
        if not seen.issuperset(seat.discards):
            return None
        flag = next((j for j, x in enumerate(seat.reach_discards) if x), -1)
        frozen = seat.discards if flag < 0 else seat.discards[: flag + 1]
        face = -1 if flag < 0 else frozen[-1] // 4
        declarations.append(face)
        mask = 0
        for tile in frozen:
            mask |= 1 << (tile // 4)
        rivers.extend((mask & 131071, mask >> 17))
        riichi.append(
            len(seat.discards) - flag - 1 if seat.reached and flag >= 0 else 0
        )
        alive.append(
            not any(seat.called) and all(t // 4 in ORPHANS for t in seat.discards)
        )
        if not seat.melds:
            sets.append(0)
            bonuses.append(0)
            continue
        visible = {t for *_, tiles in seat.melds for t in tiles}
        if not seen.issuperset(visible):
            return None
        groups = {tiles[0] // 4 for k, _, _, tiles in seat.melds if k != "chi"}
        winds = (27 + (i + obs.seat - obs.dealer) % 4, 27 + obs.round_index // 4)
        sets.append(sum(f in groups for f in (*winds, 31, 32, 33)))
        bonus = [Scoring.compute_dora_tile_type(t) for t in obs.indicators]
        red = () if obs.game_type & 2 else (16, 52, 88)
        bonuses.append(sum(bonus.count(t // 4) + (t in red) for t in visible))
    return (
        obs.seat,
        obs.dealer,
        obs.round_index,
        obs.honba,
        obs.sticks,
        obs.remaining,
        obs.game_type,
        obs.furiten,
        obs.temp_furiten,
        obs.drawn,
        len(hand),
        len(ids),
        len(obs.indicators),
        len(events),
        before,
        *(obs.scores[(obs.seat + i) % 4] for i in range(4)),
        *(s.reached for s in seats),
        *(s.reached and s.double_riichi for s in seats),
        *(s.reached and s.ippatsu for s in seats),
        *riichi,
        *alive,
        *sets,
        *bonuses,
        *rivers,
        *declarations,
        *hand,
        *([0] * (14 - len(hand))),
        *obs.indicators,
        *([0] * (5 - len(obs.indicators))),
        *ids,
        *([0] * (14 - len(ids))),
        *(cuts[t // 4] for t in ids),
        *([0] * (14 - len(ids))),
    ), events


class Discards:
    def __init__(self, observations, cache, jobs, n):
        from . import call_preview, extra_routes

        self.lanes = len(observations)
        self.planned = [tuple(call_preview.requests(o)) for o in observations]
        self.posts = []
        # Reuse exactly the continuations already emitted for the parent.
        # The view after chi/pon still has to be re-encoded, with a new
        # public event, claimed discard and ippatsu cancellations.
        before = {(job[-2], job[1]): i for i, job in enumerate(jobs[n:], n)}
        projected = {
            i
            for i, plan in enumerate(self.planned)
            if any(j is not None and (j != 0 or len(o.choices) != 1) for j, o in plan)
        }
        by_meld = {}
        if projected:
            for i in range(n):
                job = jobs[i]
                if job[-2] in projected and job[-1] >= 0:
                    by_meld.setdefault((job[-2], job[1]), {})[job[-1]] = i
        for lane in projected:
            for j, post in self.planned[lane]:
                if j is None or (j == 0 and len(post.choices) == 1):
                    continue
                melds = extra_routes.pack_melds(
                    [(k, t) for k, _, _, t in post.seats[post.seat].melds]
                )
                key = lane, melds
                cuts = by_meld.get(key, {})
                if key in before and all(c.tiles[0] // 4 in cuts for c in post.choices):
                    self.posts.append((post, cuts, before[key]))
        self.size = self.lanes + len(self.posts)
        self.views = np.zeros((self.size, VIEW), np.int32)
        packets = {}
        for i, obs in enumerate(observations):
            if cuts := cache.discard_rows.get(id(obs)):
                melds = jobs[next(iter(cuts.values()))][1]
                packet = _packet(obs, cuts, before.get((i, melds)))
                if packet is not None:
                    self.views[i], packets[i] = packet
        for i, (post, cuts, index) in enumerate(self.posts, self.lanes):
            packet = _packet(post, cuts, index)
            if packet is not None:
                self.views[i], packets[i] = packet
        self.stride = max([1] + [len(x) for x in packets.values()])
        self.width = 19 + max(
            [0] + [sum(1 if e[0] == 9 else e[5] for e in x) for x in packets.values()]
        )
        self.events = np.zeros((self.size, self.stride, EVENT), np.int32)
        for i, rows in packets.items():
            if rows:
                self.events[i, : len(rows)] = rows
        self.device = None
        self.remap = None

    def cpu(self, module, hands, safety, tokens, extra):
        fn = module.wu_discard
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3
        self.raw = np.zeros((self.size, ROW + self.width * 12), np.int16)
        args = (
            self.views,
            self.events,
            hands,
            safety,
            tokens,
            extra,
            self.raw,
            self.raw.reshape(-1)[self.size * ROW :],
        )
        fn(*(a.ctypes.data for a in args), self.stride, self.width, self.size)

    def cuda(self, launch, hands, safety, tokens, extra):
        import torch

        device = hands.device
        self.device = torch.zeros(
            self.size * (ROW + self.width * 12), device=device, dtype=torch.int16
        )
        launch(
            "wu_discard",
            (self.size + 31) // 32,
            torch.from_numpy(self.views).to(device),
            torch.from_numpy(self.events).to(device),
            hands,
            safety,
            tokens,
            extra,
            self.device,
            self.device[self.size * ROW :],
            self.stride,
            self.width,
            self.size,
        )

    def archive(self):
        # The collector also needs a CPU archive for replay, checkpointing
        # and the rule engine. Don't hold a device allocation per trajectory.
        self.raw = self.device.cpu().numpy()
        return (
            self.raw[: self.size * ROW].reshape(self.size, ROW)[: self.lanes, 374] > 0
        )

    def compact(self, rows, n, outputs, valid):
        """Only exceptions need a host copy of the structural reductions."""
        import torch

        result, quotes, tokens, extra, safety = outputs
        keep = np.flatnonzero(~valid[rows[:, 113]])
        count = int(np.searchsorted(keep, n))
        self.remap = np.full(len(rows), -1, np.int64)
        self.remap[keep] = np.arange(len(keep))
        ids = torch.as_tensor(keep, device=result.device)
        # A single contiguous download. Safety stays indexed by table.
        from .wt_kernels import _output_bytes, _output_views

        sizes = count, len(keep), len(safety)
        buf = torch.empty(
            _output_bytes(*sizes), dtype=torch.uint8, device=result.device
        )
        views = _output_views(buf, *sizes)
        for src, dst in zip((result, quotes, tokens, extra), views[:4], strict=True):
            torch.index_select(src, 0, ids[: len(dst)], out=dst)
        views[4].copy_(safety)
        return buf, sizes

    @latency.timed("encode")
    def restore(self, observations):
        from .decision_risk import pao
        from .policy import Encoded

        rows = self.raw.reshape(-1)[: self.size * ROW].reshape(self.size, ROW)
        events = self.raw.reshape(-1)[self.size * ROW :].reshape(
            self.size, self.width, 12
        )
        valid = rows[:, 374] > 0
        self.valid = valid[: self.lanes]
        self.indices = {}
        timer = latency.current()
        if timer and timer.phase:
            timer.native["views"] += self.size
            timer.native["assembled"] += int(valid.sum())
        out = {}
        for i in np.flatnonzero(valid):
            obs = observations[i] if i < self.lanes else self.posts[i - self.lanes][0]
            x = rows[i]
            a = len(obs.choices)
            k, length = map(int, x[374:376])
            f = x[:374].view(np.float32)
            state = f[:89].copy()
            self.indices[id(state)] = i
            situation = np.zeros(98, np.float32)
            situation[:14] = f[173:]
            if any(len(s.melds) >= 2 for s in obs.seats):
                situation[14:] = pao(obs, state[54:88]).ravel()
            waits = np.zeros((4 + a, 34), np.int16)
            waits[:4] = x[1382:1518].reshape(4, 34)
            out[id(obs)] = Encoded(
                state,
                events[i, :length].astype(np.int64),
                x[376:530].reshape(14, 11)[:a].astype(np.int64),
                3,
                f[89:173].reshape(14, 6).copy(),
                None,
                x[530:1328].reshape(14, 57)[:a].copy(),
                x[1654:4902].reshape(14, 232)[:k].copy(),
                x[1328:1340].reshape(4, 3).astype(np.uint8),
                x[1340:1382].reshape(14, 3).astype(np.uint8),
                np.zeros((a, 33), np.float32),
                situation,
                waits,
                x[1518:1654].reshape(34, 4).copy(),
                x[4902:].reshape(14, 137)[:k].copy(),
                ippatsu_quotes=np.zeros((k, 2), np.int16),
            )
        return out

    def attach(self, batch, check):
        """Attach by identity, including the smaller, differently ordered preview batch."""
        import torch

        from .preview_reuse import Batch

        if self.device is None and not check:
            return batch
        raw = (
            self.device
            if self.device is not None
            else torch.from_numpy(self.raw.reshape(-1))
        )
        slots = {}
        for i, o in enumerate(batch):
            index = self.indices.get(id(o.state))
            if index is None or o.situation[14:].any():
                continue
            # A no-draw post-call state has no standing hand. Otherwise
            # the drawn tile must be among the eligible physical discards.
            v = self.views[index]
            if not v[9] or v[59 + v[10] - 1] in v[78 : 78 + v[11]]:
                slots[i] = index
        if not slots:
            return batch
        if not isinstance(batch, Batch):
            batch = Batch(batch, ())
        batch.packed_discard = Packed(raw, self.width, slots, batch, self.size)
        batch.verify_discard = check
        return batch


class Packed:
    """One-shot, batch-owned tensor views. Never part of a PPO observation."""

    def __init__(self, raw, width, slots, batch, packed_size):
        self.states = tuple(o.state for o in batch)
        self.raw = raw
        self.width = width
        self.size = len(batch)
        self.packed_size = packed_size
        self.lanes = list(slots)
        self.source = list(slots.values())

    def take(self, model, batch):
        import torch

        if (
            not self.lanes
            or self.raw.device != model.state.weight.device
            or len(batch) != self.size
            or any(o.state is not s for o, s in zip(batch, self.states, strict=True))
        ):
            return None
        timer = latency.current()
        if timer and timer.phase and self.raw.is_cuda:
            timer.native["direct"] += len(self.lanes)
        use = set(self.lanes)
        rest = [i for i in range(self.size) if i not in use]
        tail = model._inputs([batch[i] for i in rest]) if rest else None
        host = [batch[i] for i in self.lanes]
        a = max(len(o.choices) for o in host)
        k = max(len(o.outcomes) for o in host)
        h = max(len(o.tokens) for o in host)
        device = self.raw.device
        lanes = torch.as_tensor(self.lanes, device=device)
        same = self.source == self.lanes
        source = lanes if same else torch.as_tensor(self.source, device=device)

        def take(x):
            return x[: self.size] if same and not rest else x.index_select(0, source)

        x = take(self.raw[: self.packed_size * ROW].view(self.packed_size, ROW))
        public = take(
            self.raw[self.packed_size * ROW :].view(self.packed_size, self.width, 12)[
                :, :h
            ]
        ).long()
        f = x[:, :374].view(torch.float32)
        b = len(self.lanes)
        choices = x[:, 376:530].reshape(b, 14, 11)[:, :a].long()
        outcomes = x[:, 1654:4902].reshape(b, 14, 232)[:, :k].long()
        plans = x[:, 4902:].reshape(b, 14, 137)[:, :k, 1:].reshape(b, k, 34, 4)
        # Each assembled continuation has one outcome, but red and drawn
        # copies keep their original physical choice index. Zero means padding.
        slots = choices[:, :, 2].gather(1, (outcomes[:, :, 0] - 1).clamp_min(0))
        slots = slots.masked_fill(outcomes[:, :, 0] == 0, 0)
        drawn = public[:, :14, 7].argmax(1) + 1
        which = (slots == drawn[:, None]).long().argmax(1)
        ref = outcomes[torch.arange(b, device=device), which]
        face = torch.arange(34, device=device)
        current = torch.stack(
            (
                ref[:, 15, None].expand(-1, 34),
                (ref[:, 169 + face // 12] >> (face % 12)) & 1,
                ref.new_zeros((b, 34)),
            ),
            1,
        ).short()
        nodraw = ~public[:, :14, 7].bool().any(1)
        current.masked_fill_(nodraw[:, None, None], 0)
        current[:, 0].masked_fill_(nodraw[:, None], -1)
        out = (
            f[:, :89],
            public,
            choices,
            choices.new_full((b,), 3),
            f[:, 89:173].reshape(b, 14, 6),
            x[:, 1328:1340].reshape(b, 4, 3).byte(),
            x[:, 530:1328].reshape(b, 14, 57)[:, :a].long(),
            outcomes,
            x[:, 1340:1382].reshape(b, 14, 3).byte(),
            f.new_zeros((b, a, 33)),
            torch.nn.functional.pad(f[:, 173:], (0, 84)),
            x[:, 1518:1654].reshape(b, 34, 4),
            x.new_zeros((b, a)),
            current,
            x[:, 1382:1518].reshape(b, 4, 34),
            f.new_zeros((b, a, 13)),
            choices.new_zeros((b, 0)),
            plans,
            slots,
            choices.new_zeros((b, 2)),
            x.new_zeros((b, k, 2)),
        )
        if tail is None:
            return out
        other = torch.as_tensor(rest, device=device)

        def join(left, right):
            # Only dimension one can vary (events, options, outcomes, plans).
            if left.ndim == 1:
                result = left.new_empty(self.size)
                result.index_copy_(0, lanes, left)
                result.index_copy_(0, other, right)
            else:
                result = left.new_zeros(
                    (self.size, max(left.shape[1], right.shape[1]), *left.shape[2:])
                )
                if left.numel():
                    result[:, : left.shape[1]].index_copy_(0, lanes, left)
                if right.numel():
                    result[:, : right.shape[1]].index_copy_(0, other, right)
            return result

        return tuple(join(l, r) for l, r in zip(out, tail, strict=True))
