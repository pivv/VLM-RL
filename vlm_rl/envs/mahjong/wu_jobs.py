"""Device expansion of variable action sets, alternative hands and price jobs.

Only batch sizes and handles for the existing rollout/preview ABI come back.
The acting hand, visible counts, river, melds, legal follow-ups, job offsets
and quote contexts are projected directly from the stable table bank.
"""

import os
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from . import latency
from . import wu_resident as wr
from .env import Choice
from .placement import BONUS
from .wu_discard import EVENT, REPLY, ROW, VIEW, Discards
from .wu_quotes import QuoteBank


def stage(x):
    buf = torch.empty_like(x, device="cpu", pin_memory=True)
    buf.copy_(x, non_blocking=True)
    timer = latency.current()
    if timer and timer.phase:
        timer.native["layout_handle_download"] += x.numel() * x.element_size()
    return buf.numpy()


class Scheduled:
    """Count the next decision at step time, before the host sees any result.

    Sizes are indexed by physical lane. The device computes compact routes
    and group reductions together. Only six integers per policy travel on
    the already required schedule report. A redeal replaces just its rows.
    """

    @classmethod
    def build(cls, pool, slots, walls, group, groups, deal=None):
        if (
            os.getenv("WU_DEVICE_JOBS", "1") == "0"
            or os.getenv("WU_LAYOUT_AHEAD", "1" if slots.is_cuda else "0") == "0"
        ):
            return None
        return cls(pool, slots, walls, group, groups, deal)

    def __init__(self, pool, slots, walls, group, groups, deal):
        self.pool = pool
        self.group = group
        self.groups = groups
        self.fronts = {}
        self.order = None
        self.joined = []
        self.routes = torch.stack((slots, walls), 1).int()
        skip = group >= groups
        if deal is not None:
            skip = skip | deal
        self.routes[:, 0].masked_fill_(skip, -1)
        self.sizes = self.count(self.routes)

    def count(self, routes):
        sizes = wr.zeros(self.pool, len(routes), 6)
        wr.run(
            self.pool,
            "wu_count_jobs",
            len(routes),
            routes if self.pool.cuda else routes.numpy(),
            sizes,
        )
        return torch.as_tensor(sizes)

    def set_order(self, order, counts):
        # The scheduler already sorted by (policy, physical row). Reuse
        # that permutation for ready and lookahead groups on both paths.
        self.order = order
        self.counts = counts[: self.groups]

    def totals(self):
        by_group = (
            torch.arange(self.groups, device=self.group.device)[:, None]
            == self.group[None, :]
        )
        x = self.sizes.unsqueeze(0) * by_group[..., None]
        return torch.cat(
            (x[:, :, :4].sum(1, dtype=torch.int32), x[:, :, 4:].amax(1)), 1
        ).flatten()

    def attach(self, plan):
        self.joined = [f for f in self.fronts.values() if f.builder is not None]
        return torch.cat(
            (plan, *(f.builder.summary for f in self.joined), self.totals())
        )

    def receive(self, host):
        pos = len(host) - 6 * self.groups
        self.host = host[pos:].view(self.groups, 6)
        for f in reversed(self.joined):
            width = f.builder.summary.numel()
            f.input_sizes = host[pos - width : pos]
            pos -= width
        self.joined.clear()

    def redeal(self, ids, jobs):
        # jobs[:, 1] is the newly written bank, not the settled bank.
        replacement = jobs[:, 1:3].contiguous()
        self.routes.index_copy_(0, ids, replacement)
        self.sizes.index_copy_(0, ids, self.count(replacement))
        return self.totals()

    @latency.timed("front")
    def enqueue(self, groups, limit, *, labels=False, utilities=None):
        from .wu_front import Front, enabled

        if not enabled(self.pool):
            return
        for group in groups:
            front = self.fronts[group] = Front(
                self, group, limit, labels and group == 0
            )
            if utilities is not None and self.pool.cuda:
                from .wu_inputs import Builder

                front.builder = Builder.ahead(front, utilities[group])

    def take(self, group, ids):
        routes = self.routes.index_select(0, ids)
        return (routes if self.pool.cuda else routes.numpy()), (
            self.sizes.index_select(0, ids),
            self.host[group].tolist(),
        )


class Layout:
    @latency.timed("requests")
    def __init__(self, tables, device, routes=None, planned=None, *, branch_pool=None):
        self.tables = tables
        self.pool = pool = branch_pool if branch_pool is not None else tables[0].pool
        if (
            pool is None
            or pool.cuda != (device == "cuda")
            or (branch_pool is not None and (routes is None or planned is None))
            or (
                branch_pool is None
                and any(t.pool is not pool or t.phase != "play" for t in tables)
            )
        ):
            raise ValueError("invalid resident WU table batch")
        if pool.cuda and pool.states.device.index != torch.cuda.current_device():
            raise ValueError(
                "WU table and feature kernels must share the current CUDA device"
            )
        n = len(tables)
        manual = routes is None
        if manual:
            routes = wr.upload(
                pool,
                np.asarray(
                    [(t.slot, pool.walls.slot[t._state.game]) for t in tables], np.int32
                ),
            )
        if routes.shape != (n, 2) or not torch.as_tensor(routes).is_contiguous():
            raise ValueError("invalid WU table routes")
        timer = latency.current()
        tracing = bool(pool.cuda and timer and timer.phase)
        if tracing:
            timer.mark(pool.states)
        if planned is not None:
            x, values = planned
            if x.shape != (n, 6) or x.device != torch.as_tensor(routes).device:
                raise ValueError("invalid scheduled WU dimensions")
            if timer and timer.phase:
                timer.native["scheduled_layouts"] += n
        else:
            sizes = wr.zeros(pool, n, 6)
            wr.run(pool, "wu_count_jobs", n, routes, sizes)
            x = torch.as_tensor(sizes)
        offsets = torch.zeros((4, n + 1), device=x.device, dtype=torch.int32)
        torch.cumsum(x[:, :4].T, 1, dtype=torch.int32, out=offsets[:, 1:])
        if planned is None:
            totals = torch.cat((offsets[:, -1], x[:, 4:].amax(0)))
            if tracing:
                wait_start = perf_counter_ns()
                with latency.stream_gap("layout"):
                    values = totals.tolist()
                timer.native["layout_size_wait_ns"] += perf_counter_ns() - wait_start
                timer.native["layout_size_download"] += 24
            else:
                values = totals.tolist()
        self.n, base, posts, replies, stride, self.width = values
        self.stride = max(stride, 1)
        self.size = n + posts
        self.positions = offsets if pool.cuda else offsets.numpy()
        self.offsets = self.positions[0]
        self.meta = wr.zeros(pool, self.size, 25)
        self.view_specs = wr.zeros(pool, self.size, 21)
        self.form_specs = wr.zeros(pool, self.n + base, 3)
        self.work = wr.zeros(pool, max(1, replies), 10)
        self.replies = replies
        wr.run(
            pool,
            "wu_expand_jobs",
            n,
            routes,
            self.positions,
            self.view_specs,
            self.form_specs,
            self.work,
            self.meta,
        )
        if timer and timer.phase:
            timer.native["planned_lanes"] += n
            timer.native["planned_previews"] += posts
            timer.native["planned_replies"] += replies
            timer.native["resident_views"] += self.size
            timer.native["resident_forms"] += len(self.form_specs)
            if pool.cuda:
                timer.native["layout_upload"] += 8 * n if manual else 0
                timer.mark(pool.states, "resident_jobs")
        self.views = wr.zeros(pool, self.size, VIEW)
        self.events = wr.zeros(pool, self.size, self.stride, EVENT)
        self.history = wr.zeros(pool, n, 5 + self.stride, dtype=np.int64)
        visible = wr.zeros(pool, self.size, 34)
        self.rows = wr.zeros(pool, len(self.form_specs), 115)
        wr.run(
            pool,
            "wu_public",
            self.size,
            self.view_specs,
            self.views,
            self.events,
            self.history,
            visible,
            self.stride,
        )
        wr.run(
            pool,
            "wu_forms",
            len(self.rows),
            self.view_specs,
            self.form_specs,
            visible,
            self.rows,
        )
        if timer and timer.phase and pool.cuda:
            timer.mark(self.rows, "resident_projection")


class Packet(Discards):
    def __init__(self, layout, observations, utility, check):
        self.layout = layout
        self.observations = observations
        self.utility = utility or BONUS
        self.size = layout.size
        self.lanes = len(observations)
        self.stride = layout.stride
        self.width = layout.width
        self.offset = self.size * (ROW + self.width * 12)
        self.total = self.offset + layout.replies * REPLY
        self.jobs = layout.work
        self.device = self.remap = None
        self.check = check
        self.device_inputs = False
        if layout.pool.cuda:
            self.view_device, self.event_device = layout.views, layout.events
        else:
            self.views, self.events = layout.views, layout.events

    def stage_layout(self, flags):
        # Compact exceptional (scored) rows on device. The host copy of
        # handles uses the validity event that the rollout archive already needs.
        layout = self.layout
        lane = torch.arange(self.size, device=flags.device, dtype=torch.int32)
        self.price_ids = (lane + flags.int() * self.size).argsort().int()
        sizes = layout.meta[:, 24].index_select(0, self.price_ids)
        starts = torch.zeros((self.size + 1,), device=flags.device, dtype=torch.int32)
        torch.cumsum(sizes, 0, out=starts[1:], dtype=torch.int32)
        self.price_starts = starts
        self.host_starts = stage(starts)
        self.meta = stage(layout.meta)
        self.host_jobs = (
            stage(torch.stack((self.jobs[:, 0], self.jobs[:, 4]), 1))
            if layout.replies
            else ()
        )
        self.host_hands = (
            stage(layout.views[self.lanes :, 59:73].contiguous())
            if self.size > self.lanes
            else ()
        )

    def issue_prices(self, launch, safety, tokens, extra):
        # stage_layout sorts all exceptional views first. A direct view still
        # owns space for its job metadata but never executes a price calculation.
        # The length of the priced prefix only affects the eventual host copy.
        layout = self.layout
        pool = layout.pool
        # Table::choices[53], plus at most 14 reply cuts for each follow-up
        # and 14 more for its scoring view. A forced pass adds no extra cuts.
        capacity = 53 * self.lanes + 28 * (self.size - self.lanes)
        contexts = wr.zeros(pool, self.size, 26)
        jobs = wr.zeros(pool, capacity, 13)
        wr.run(
            pool,
            "wu_price_jobs",
            self.size,
            layout.view_specs,
            layout.meta,
            layout.form_specs,
            layout.positions,
            self.price_ids,
            self.price_starts,
            wr.upload(pool, np.asarray(self.utility, np.int32)),
            contexts,
            jobs,
            self.lanes,
        )
        direct = self.device[: self.size * ROW].view(self.size, ROW)[:, 374].ne(0)
        mask_direct(contexts, direct.index_select(0, self.price_ids))
        self.issued = (
            jobs,
            QuoteBank.issue(
                launch, self, layout.rows, safety, tokens, extra, contexts, jobs
            ),
        )
        timer = latency.current()
        if timer and timer.phase:
            timer.native["ahead_price_views"] += self.size

    def price_bank(self, required):
        # Reconstruct just the Python object identities needed for preview
        # reuse and the rollout archive. No rules or action screening here.
        from .call_preview import requests

        layout = self.layout
        self.planned = [[] for _ in self.observations]
        self.posts = []
        self.selection = {}
        self.post_lanes = []
        if layout.pool.cuda:
            self.views = np.zeros((self.size, VIEW), np.int32)
            work, hands = self.host_jobs, self.host_hands
        else:
            self.meta = layout.meta
            work = self.jobs[:, [0, 4]]
            hands = layout.views[self.lanes :, 59:73]
        checks = {}
        for i, m in enumerate(self.meta.tolist()):
            lane, j, n = m[:3]
            declaration, forced, drawn, size, last, begin, end, _ = m[17:]
            original = self.observations[lane]
            if layout.pool.cuda:
                v = self.views[i]
                v[9:12] = drawn, size, n
                if drawn:
                    v[59 + size - 1] = last
                    v[78 : 78 + n] = m[3 : 3 + n]
            if declaration:
                self.planned[lane].append((None, original))
            if forced or j >= 0:
                a = 0 if forced else j
                if self.check:
                    if lane not in checks:
                        checks[lane] = dict(requests(original))
                    post = checks[lane][a]
                else:
                    tiles = (forced - 1,) if forced else m[3 : 3 + n]
                    post = SimpleNamespace(
                        choices=tuple(Choice("discard", (tile,)) for tile in tiles),
                        drawn=bool(drawn),
                        hand=tuple(hands[i - self.lanes, :size].tolist())
                        if not forced
                        else (),
                        game_type=original.game_type,
                    )
                self.planned[lane].append((a, post))
                if j >= 0:
                    self.posts.append((post, None, None))
                    self.post_lanes.append(lane)
            if end > begin:
                self.selection[id(original)] = {
                    (int(work[k, 0]), int(work[k, 1])): k for k in range(begin, end)
                }
        return NativePrices(self, required)

    def validated(self, flags):
        valid = flags.copy()
        for i in self.pricing.covered:
            valid[i] = True
        for j in np.flatnonzero(~valid[self.lanes :]):
            valid[self.post_lanes[j]] = False
        return valid[: self.lanes]


def mask_direct(contexts, direct):
    # Context columns 1 and 2 are the half-open interval read by wu_quotes.
    contexts[:, 2].copy_(torch.where(direct, contexts[:, 1], contexts[:, 2]))


class NativePrices(QuoteBank):
    def __init__(self, packet, required):
        layout = packet.layout
        pool = layout.pool
        self.device = None
        self.mapping = {}
        self.covered = set(required.tolist())
        issued = getattr(packet, "issued", None)
        packet.issued = None
        if not len(required):
            return
        ids = required.astype(np.int32)
        if pool.cuda:
            starts = packet.host_starts[: len(ids) + 1]
            routes, offsets = packet.price_ids, packet.price_starts
        else:
            starts = np.zeros(len(ids) + 1, np.int32)
            starts[1:] = np.cumsum(packet.meta[ids, 24])
            routes, offsets = ids, starts
        if issued is not None:
            # Only copy the compact exception prefix. Release its padded
            # storage as soon as download and index staging are enqueued.
            count = int(starts[-1])
            self.jobs = issued[0][:count]
            self.device = issued[1][:count]
        else:
            self.contexts = wr.zeros(pool, len(ids), 26)
            self.jobs = wr.zeros(pool, int(starts[-1]), 13)
            wr.run(
                pool,
                "wu_price_jobs",
                len(ids),
                layout.view_specs,
                layout.meta,
                layout.form_specs,
                layout.positions,
                routes,
                offsets,
                wr.upload(pool, np.asarray(packet.utility, np.int32)),
                self.contexts,
                self.jobs,
                packet.lanes,
            )
        # Only action -> preview tile -> quote offsets are needed by the
        # archive. All prices and shape calculations use the native jobs.
        pairs = (
            torch.stack((self.jobs[:, 0], self.jobs[:, 11]), 1)
            if pool.cuda
            else self.jobs[:, [0, 11]]
        )
        timer = latency.current()
        if timer and timer.phase:
            timer.native["planned_prices"] += len(self.jobs)
        if pool.cuda:
            self.pending = packet, ids, starts, stage(pairs)
            if issued is not None:
                # finish() must observe the pair handles and the prices under
                # the same event. Record that event after staging both.
                self.download()
                del self.jobs
        else:
            self.bind(packet, ids, starts, pairs)

    def finish(self):
        super().finish()
        if self.covered:
            self.bind(*self.pending)
            del self.pending

    def bind(self, packet, ids, starts, pairs):
        for pos, i in enumerate(ids):
            o = (
                packet.observations[i]
                if i < packet.lanes
                else packet.posts[i - packet.lanes][0]
            )
            selection = [{} for _ in o.choices]
            planned = packet.planned[i] if i < packet.lanes else ()
            first, last = starts[pos : pos + 2]
            for row, (a, tile) in enumerate(pairs[first:last].tolist(), first):
                selection[a][
                    tile if planned and any(j == a for j, _ in planned) else -1
                ] = row
            self.mapping[id(o)] = selection
