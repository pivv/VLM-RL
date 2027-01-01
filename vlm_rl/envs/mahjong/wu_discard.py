"""WU discard and response assembly. Host and CUDA use the same native function.

Packets are public observation data, never engine snapshots. The preview actor
selects one of the native continuations for each legal chi/pon or draw pass.
"""

import ctypes
from functools import lru_cache

import numpy as np

from . import latency

# Keep in sync with the static assertions in native/wu_discard.hpp.
VIEW = 113
REPLY = 385
EVENT = 10
ROW = 6988


@lru_cache(maxsize=16)
def _copy_stream(device):
    import torch

    return torch.cuda.Stream(device=device)


def _packet(obs, cuts, before):
    from .hands import ORPHANS
    from .policy import KINDS
    from .rules import rules_for
    from .scoring import Scoring

    hand = obs.hand
    actions = obs.choices
    if before is None or not 1 <= len(hand) <= 14 or len(obs.indicators) > 5:
        return None
    if (
        not cuts
        or obs.seats[obs.seat].reached
        or len(actions) > 14
        or any(c.kind != "discard" for c in actions)
    ):
        actions = ()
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
    pungs = [0] * 4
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
        pungs[i] = sum(1 << (f - 27) for f in groups if f >= 27)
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
        rules_for(obs.rules).double_yakuman,
        *pungs,
    ), events


def _replies(obs, lane, after, before, plan):
    """Map physical greedy cuts to structural work, retaining red/plain IDs."""
    from .extra_routes import pack_melds
    from .policy import FACE, PLAIN_FACE, RESPONSES

    me = obs.seats[obs.seat]
    if (
        obs.choices[0].kind != "pass"
        or me.reached
        or len(obs.choices) > 14
        or any(
            a.kind not in ("pass", "chi", "pon", "ankan", "chakan", "daiminkan")
            for a in obs.choices
        )
    ):
        return []
    melds = [(kind, tiles) for kind, _, _, tiles in me.melds]
    faces = PLAIN_FACE if obs.game_type & 2 else FACE
    followups = dict(plan)
    result = []
    seen = set()
    for a, c in enumerate(obs.choices):
        key = c.kind, tuple(sorted(faces[t] for t in c.tiles))
        if key in seen:
            # The policy masks indistinguishable copies but keeps their
            # original option metadata and physical action offsets.
            continue
        seen.add(key)
        kind = 2 if not a else 3 + RESPONSES.index(c.kind)
        packed = pack_melds(melds + ([(c.kind, c.tiles)] if a else []))
        jobs = after.get((lane, packed), {})
        if a in followups:
            tiles = [d.tiles[0] for d in followups[a].choices]
        else:
            tiles = [-1]
        if not tiles or (not a and len(obs.hand) % 3 == 2 and a not in followups):
            return []
        for tile in tiles:
            j = jobs.get(tile // 4)
            if j is None or (tile >= 0 and (lane, packed) not in before):
                return []
            result.append(
                (
                    a,
                    kind,
                    j,
                    before[lane, packed] if tile >= 0 else j,
                    tile,
                    len(c.tiles),
                    *c.tiles,
                    *([0] * (4 - len(c.tiles))),
                )
            )
    return result


class Discards:
    def __init__(self, observations, cache, jobs, n, utility=None, resident=None):
        from . import call_preview, extra_routes
        from .placement import BONUS

        self.observations = observations
        self.utility = utility or BONUS
        self.jobs_in = jobs
        self.lanes = len(observations)
        self.planned = (
            resident.planned
            if resident is not None
            else [tuple(call_preview.requests(o)) for o in observations]
        )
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
        first = {}
        responses = {
            i for i, o in enumerate(observations) if o.choices[0].kind == "pass"
        }
        if projected or responses:
            for i in range(n):
                job = jobs[i]
                if job[-2] in projected or job[-2] in responses:
                    first.setdefault(job[-2], i)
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
                    if resident is not None:
                        resident.posts.append((lane, j))
        for i, obs in enumerate(observations):
            if cuts := cache.discard_rows.get(id(obs)):
                by_meld[i, jobs[next(iter(cuts.values()))][1]] = cuts
        self.structural = by_meld, before
        self.size = self.lanes + len(self.posts)
        self.views = np.zeros((self.size, VIEW), np.int32)
        packets = {}
        work = []
        self.selection = {}
        for i, obs in enumerate(observations):
            cuts = cache.discard_rows.get(id(obs))
            index = first.get(i)
            if cuts:
                melds = jobs[next(iter(cuts.values()))][1]
                index = before.get((i, melds))
            if resident is None:
                packet = _packet(obs, cuts, index)
                if packet is None:
                    continue
                view, packets[i] = packet
            begin = len(work)
            if i in responses:
                options = _replies(obs, i, by_meld, before, self.planned[i])
                if options:
                    self.selection[id(obs)] = {
                        (r[0], r[4]): begin + j for j, r in enumerate(options)
                    }
                    work.extend(options)
            if resident is not None:
                resident.spec(self, i, obs, cuts, index, begin, len(work))
            else:
                self.views[i] = (*view, begin, len(work))
        self.jobs = np.asarray(work or [(0,) * 10], np.int32)
        for i, (post, cuts, index) in enumerate(self.posts, self.lanes):
            if resident is not None:
                resident.spec(self, i, post, cuts, index, 0, 0)
                continue
            packet = _packet(post, cuts, index)
            if packet is not None:
                view, packets[i] = packet
                self.views[i] = (*view, 0, 0)
        if resident is not None:
            resident.build(self)
        else:
            self.stride = max([1] + [len(x) for x in packets.values()])
            self.width = 19 + max(
                [0]
                + [sum(1 if e[0] == 9 else e[5] for e in x) for x in packets.values()]
            )
            self.events = np.zeros((self.size, self.stride, EVENT), np.int32)
            for i, rows in packets.items():
                if rows:
                    self.events[i, : len(rows)] = rows
        self.offset = self.size * (ROW + self.width * 12)
        self.total = self.offset + len(work) * REPLY
        self.device = None
        self.remap = None

    def price_bank(self, required):
        from .wu_quotes import QuoteBank

        return QuoteBank(self, required)

    def cpu(self, module, hands, safety, tokens, extra):
        fn = module.wu_discard
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3
        self.raw = np.zeros(self.total, np.int16)
        args = (
            self.views,
            self.events,
            hands,
            safety,
            tokens,
            extra,
            self.raw,
            self.raw[self.size * ROW :],
            self.jobs,
            self.raw[self.offset :],
        )
        fn(*(a.ctypes.data for a in args), self.stride, self.width, self.size)

        if getattr(self, "device_inputs", False):
            from .wu_inputs import Builder

            self.builder = Builder(self, safety, tokens, extra)
            return
        flags = self.raw[: self.size * ROW].reshape(self.size, ROW)[:, 374]
        self.pricing = self.price_bank(np.flatnonzero(flags == 0))
        self.pricing.cpu(module, self, hands, safety, tokens, extra)

    def cuda(self, launch, hands, safety, tokens, extra, result, history, draws):
        import torch

        device = hands.device
        self.device = torch.zeros(self.total, device=device, dtype=torch.int16)
        if not hasattr(self, "view_device"):
            self.view_device = torch.from_numpy(self.views).to(
                device, non_blocking=True
            )
            self.event_device = torch.from_numpy(self.events).to(
                device, non_blocking=True
            )
        launch(
            "wu_draw_forecast",
            len(tokens),
            self.view_device,
            self.event_device,
            hands,
            result,
            history,
            draws,
            tokens,
            self.stride,
            history.size(1),
            len(tokens),
        )
        launch(
            "wu_discard",
            (self.size + 31) // 32,
            self.view_device,
            self.event_device,
            hands,
            safety,
            tokens,
            extra,
            self.device,
            self.device[self.size * ROW :],
            self.jobs
            if isinstance(self.jobs, torch.Tensor)
            else torch.from_numpy(self.jobs).to(device, non_blocking=True),
            self.device[self.offset :],
            self.stride,
            self.width,
            self.size,
        )

    def stage_layout(self, flags):
        """Resident packets may stage handles alongside the validity mask."""

    def start_archive(self, *, deferred=False):
        """Bound host staging to this batch. Hand it off only after the copy event.

        Read only a per-lane validity bit first. The full raw transfer can
        then overlap selection/packing of the exception rows. Never wait on
        unrelated CUDA work in another worker or hold pinned memory in PPO.
        """
        import torch

        src = self.device
        stream = torch.cuda.current_stream(src.device)
        flags = src[: self.size * ROW].view(self.size, ROW)[:, 374].ne(0)
        mask = torch.empty_like(flags, device="cpu", pin_memory=True)
        mask.copy_(flags, non_blocking=True)
        self.stage_layout(flags)
        ready = stream.record_event()
        staging = torch.empty_like(src, device="cpu", pin_memory=True)
        copy_stream = _copy_stream(src.device)
        copy_stream.wait_event(ready)
        with torch.cuda.stream(copy_stream):
            staging.copy_(src, non_blocking=True)
            src.record_stream(copy_stream)
            self._transfer = (staging, copy_stream.record_event())
        if deferred:
            return lambda: self._read_handles(ready, mask)
        return self._read_handles(ready, mask)

    def _read_handles(self, ready, mask):
        with latency.stream_gap("handles"):
            ready.synchronize()
        valid = mask.numpy()
        self.pricing = self.price_bank(np.flatnonzero(~valid))
        return self.validated(valid)

    def validated(self, flags):
        valid = flags.copy()
        for i in self.pricing.covered:
            valid[i] = True
        for j in np.flatnonzero(~valid[self.lanes :]):
            valid[self.jobs_in[self.posts[j][2]][-2]] = False
        return valid[: self.lanes]

    def finish_archive(self):
        staging, done = self._transfer
        with latency.stream_gap("archive"):
            done.synchronize()
            self.pricing.finish()
        self.raw = staging.numpy()
        self._transfer = None

    def archive(self):
        # The collector also needs a CPU archive for replay, checkpointing
        # and the rule engine. Don't hold a device allocation per trajectory.
        self.raw = self.device.cpu().numpy()
        return self.validated(
            self.raw[: self.size * ROW].reshape(self.size, ROW)[:, 374] != 0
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
        from .policy import KINDS, Encoded

        rows = self.raw.reshape(-1)[: self.size * ROW].reshape(self.size, ROW)
        events = self.raw.reshape(-1)[self.size * ROW : self.offset].reshape(
            self.size, self.width, 12
        )
        valid = rows[:, 374] != 0
        self.valid = self.validated(valid)
        self.replies = self.raw.reshape(-1)[self.offset :].reshape(-1, REPLY)
        self.common = {}
        self.partial = {}
        self.indices = {}
        self.chosen = {}
        timer = latency.current()
        if timer and timer.phase:
            if self.device is not None and self.device.is_cuda:
                timer.native["archive_bytes"] += self.raw.nbytes
            timer.native["views"] += self.size
            timer.native["assembled"] += int(valid.sum()) + len(self.pricing.covered)
            timer.native["priced"] += len(self.pricing.covered)
            if self.pricing.device is not None:
                timer.native["archive_bytes"] += self.pricing.host.nbytes
            timer.native["replies"] += int((rows[:, 374] < 0).sum())
            timer.native["partial"] += int(((~valid) & (rows[:, 375] > 0)).sum()) - len(
                self.pricing.covered
            )
        out = {}
        for i in np.flatnonzero(rows[:, 375] > 0):
            obs = observations[i] if i < self.lanes else self.posts[i - self.lanes][0]
            x = rows[i]
            a = len(obs.choices)
            k, length = map(int, x[374:376])
            f = x[:374].view(np.float32)
            state = f[:89].copy()
            if k > 0 or (k < 0 and not obs.drawn and len(obs.hand) % 3 == 1):
                self.indices[id(state)] = i
            situation = np.zeros(98, np.float32)
            situation[:14] = f[173:]
            situation[14:] = x[6820:].view(np.float32)
            waits = np.zeros((4 + a, 34), np.int16)
            waits[:4] = x[1382:1518].reshape(4, 34)
            if k == 0 and self.views[i, 11] > 0 and i not in self.pricing.covered:
                # Only a subset of the cuts produces scoring quotes.
                lines = x[1654:4902].reshape(14, 232)
                plans = x[4902:6820].reshape(14, 137)
                self.partial[id(obs)] = {
                    int(r[0]) - 1: (r, p)
                    for r, p in zip(lines, plans, strict=True)
                    if r[0]
                }
            dest = out if k or i in self.pricing.covered else self.common
            response = k < 0
            k = max(0, k)
            dest[id(obs)] = Encoded(
                state,
                events[i, :length].astype(np.int64),
                x[376:530].reshape(14, 11)[:a].astype(np.int64),
                KINDS.index(obs.choices[1].kind) if response else 3,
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
                x[4902:6820].reshape(14, 137)[:k].copy(),
                ippatsu_quotes=np.zeros((k, 2), np.int16),
            )
        return out

    def continuation(self, obs, action, cuts):
        """Return a single unpriced option on a mixed tenpai decision."""
        key = id(obs)
        if key in self.partial:
            return self.partial[key].get(action)
        if key in self.selection:
            index = self.selection[key].get((action, cuts.get(action, -1)))
            if index is not None:
                data = self.replies[index]
                if data[0]:
                    return data[:232], data[232:369]
        return None

    def resolve(self, obs, row, cuts):
        """Select already-priced continuations without averaging illegal cuts."""
        from dataclasses import replace

        table = self.selection[id(obs)]
        active = np.flatnonzero(row.choices[:, 0])
        ids = [table[a, cuts.get(a, -1)] for a in active]
        if id(row.state) in self.indices:
            self.chosen[self.indices[id(row.state)]] = ids
        selected = self.replies[ids]
        plans = selected[:, 232:369]
        plans[:, 0] = np.arange(1, len(ids) + 1)
        quotes = row.rank_quotes.copy()
        quotes[active, -16:] = selected[:, 369:]
        if len(active) != len(obs.choices):
            from .policy import FACE, PLAIN_FACE

            faces = PLAIN_FACE if obs.game_type & 2 else FACE
            for i in np.flatnonzero(row.choices[:, 0] == 0):
                c = obs.choices[i]
                quotes[i, -16 : -16 + len(c.tiles)] = [faces[t] for t in c.tiles]
                quotes[i, -3:] = (
                    c.kind in ("chi", "pon"),
                    c.kind in ("ankan", "daiminkan", "chakan"),
                    any(obs._row[57 + 28 * j] & 16 for j in range(4))
                    if hasattr(obs, "_row")
                    else any(seat.ippatsu for seat in obs.seats),
                )
        # A pass on a self-turn offer can lead to a real tsumogiri.
        # Its standing hand is known only after selecting that continuation.
        reference = row.draw_faces
        if obs.drawn and cuts.get(0) == obs.hand[-1] and obs.choices[0].kind == "pass":
            reference = plans[0, 1:].reshape(34, 4).copy()
            # Standing draws carry structural fields, without the action's
            # future price bits or its declaration flag.
            reference &= (2047, 511, 127, 511 & ~32)
        return replace(
            row,
            draw_faces=reference,
            rank_quotes=quotes,
            outcomes=selected[:, :232].copy(),
            choice_draws=plans.copy(),
            ippatsu_quotes=np.zeros((len(ids), 2), np.int16),
        )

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
            if index is None:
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
        batch.packed_discard = Packed(
            raw, self.width, slots, batch, self.size, self.chosen
        )
        batch.verify_discard = check
        return batch


class Packed:
    """One-shot, batch-owned tensor views. Never part of a PPO observation."""

    def __init__(self, raw, width, slots, batch, packed_size, chosen):
        self.states = tuple(o.state for o in batch)
        self.raw = raw
        self.width = width
        self.size = len(batch)
        self.packed_size = packed_size
        self.lanes = list(slots)
        self.source = list(slots.values())
        self.responses = [
            (i, chosen[j]) for i, j in enumerate(self.source) if j in chosen
        ]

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
            self.raw[
                self.packed_size * ROW : self.packed_size * (ROW + self.width * 12)
            ].view(self.packed_size, self.width, 12)[:, :h]
        ).long()
        f = x[:, :374].view(torch.float32)
        b = len(self.lanes)
        choices = x[:, 376:530].reshape(b, 14, 11)[:, :a].long()
        outcomes = x[:, 1654:4902].reshape(b, 14, 232)[:, :k].long()
        plans = x[:, 4902:6820].reshape(b, 14, 137)[:, :k, 1:].reshape(b, k, 34, 4)
        offer = choices.new_full((b,), 3)
        quotes = f.new_zeros((b, a, 33))
        from .call_preview import RISK_WIDTH

        risks = f.new_zeros((b, a, RISK_WIDTH))
        special = choices.new_zeros((b, 0))
        if self.responses:
            # Upload only indices, risks and physical option metadata.
            # The 34 draws and 232 fields per continuation stay on device.
            from .wu_transfer import _transfer

            width = max(len(ids) for _, ids in self.responses)
            mapping = np.full((len(self.responses), k + 1), -1, np.int64)
            projected = np.zeros((len(self.responses), a, RISK_WIDTH + 16), np.float32)
            for j, (i, ids) in enumerate(self.responses):
                mapping[j, 0] = i
                mapping[j, 1 : len(ids) + 1] = ids
                count = len(host[i].choices)
                projected[j, :count, RISK_WIDTH:] = host[i].rank_quotes[:, -16:]
                if host[i].followup_risk is not None:
                    projected[j, :count, : host[i].followup_risk.shape[1]] = host[
                        i
                    ].followup_risk
            mapping, projected = _transfer((mapping, projected), device)
            loc = mapping[:, 0]
            ids = mapping[:, 1:]
            bank = self.raw[self.packed_size * (ROW + self.width * 12) :].view(
                -1, REPLY
            )
            selected = bank[ids.clamp_min(0)].masked_fill_((ids < 0)[..., None], 0)
            outcomes.index_copy_(0, loc, selected[:, :, :232].long())
            plans = plans.clone()
            plans.index_copy_(
                0, loc, selected[:, :, 233:369].reshape(len(loc), k, 34, 4)
            )
            quotes[:, :, -16:].index_copy_(0, loc, projected[:, :, RISK_WIDTH:])
            risks.index_copy_(0, loc, projected[:, :, :RISK_WIDTH])
            special = choices.new_zeros((b, width))
            special.index_copy_(0, loc, selected[:, :width, 0].long())
            offer.index_copy_(0, loc, choices.index_select(0, loc)[:, 1, 0] + 2)
        # Each assembled continuation has one outcome, but red and drawn
        # copies keep their original physical choice index. Zero means padding.
        slots = choices[:, :, 2].gather(1, (outcomes[:, :, 0] - 1).clamp_min(0))
        slots = slots.masked_fill(outcomes[:, :, 0] == 0, 0)
        if self.responses:
            from .table_context import HAND_CAPACITY

            parents = selected[:, :, 0].long()
            slots.index_copy_(
                0,
                loc,
                (1 + HAND_CAPACITY + torch.arange(k, device=device)) * (parents > 0),
            )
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
        nodraw = ~public[:, :14, 7].bool().any(1) & (offer == 3)
        current.masked_fill_(nodraw[:, None, None], 0)
        current[:, 0].masked_fill_(nodraw[:, None], -1)
        out = (
            f[:, :89],
            public,
            choices,
            offer,
            f[:, 89:173].reshape(b, 14, 6),
            x[:, 1328:1340].reshape(b, 4, 3).byte(),
            x[:, 530:1328].reshape(b, 14, 57)[:, :a].long(),
            outcomes,
            x[:, 1340:1382].reshape(b, 14, 3).byte(),
            quotes,
            torch.cat((f[:, 173:], x[:, 6820:].view(torch.float32)), 1),
            x[:, 1518:1654].reshape(b, 34, 4),
            x.new_zeros((b, a)),
            current,
            x[:, 1382:1518].reshape(b, 4, 34),
            risks,
            special,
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
