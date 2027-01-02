"""Issue the next table projection before reading the previous schedule.

Only the valid prefix of each allocation participates in the CUDA launches.
If a pathological group exceeds the reserved space the whole group is masked
and reissued through the exact layout. No choice, continuation or table is cut.
"""

import os
from functools import lru_cache
from types import SimpleNamespace

import torch

from . import latency, wt_kernels, wu_resident
from .wu_discard import EVENT, REPLY, ROW, VIEW

# Indices in the device header used by wu_front and the masked WT kernels.
LANES, AFTER, TOTAL, VIEWS, REPLIES, STRIDE, WIDTH = range(7)


def enabled(engine):
    return os.getenv("WU_FIXED_INPUTS", "1" if engine.cuda else "0") != "0"


def capacity(n):
    # Independent of the live CUDA sizes. Extra space for multiple legal chi,
    # draw passes and 28-way riichi decisions even in single-table batches.
    return (n, 16 * n + 64, 19 * n + 72, 2 * n + 8, 12 * n + 96, 129, 212)


@lru_cache(maxsize=12)
def _bounds(device, bucket):
    # The active lane count shrinks throughout a match. Upload all capacities
    # once instead of staging a CPU tensor on every tick for each group.
    with torch.inference_mode(False):
        return torch.tensor(
            [capacity(i) for i in range(bucket + 1)], dtype=torch.int32, device=device
        )


class Front:
    def __init__(self, schedule, group, limit, labels):
        self.builder = self.input_sizes = None
        self.pool = pool = schedule.pool
        sizes = schedule.sizes
        device = sizes.device
        if not 0 < limit <= len(sizes):
            raise ValueError("WU capacity must be within the physical table bank")
        cap = self.cap = capacity(limit)
        eligible = schedule.group == group
        # Compact physical lanes in the same stable order as the old planner.
        # limit is the preceding live population, an upper bound even if every
        # seat changes policy at once.
        if getattr(schedule, "order", None) is None:
            ids = (~eligible).int().argsort(stable=True)[:limit]
        elif not group:
            ids = schedule.order[:limit]
        else:
            # Wrap unused padding to the beginning, never repeating a row.
            # The group starts at a device offset, not a host scalar.
            first = schedule.counts[:group].sum()
            positions = (torch.arange(limit, device=device) + first) % len(sizes)
            ids = schedule.order.index_select(0, positions)
        chosen = eligible.index_select(0, ids)
        routes = schedule.routes.index_select(0, ids)
        rows = sizes.index_select(0, ids).masked_fill(~chosen[:, None], 0)
        offsets = self.offsets = torch.zeros(
            (4, limit + 1), dtype=torch.int32, device=device
        )
        torch.cumsum(rows[:, :4].T, 1, dtype=torch.int32, out=offsets[:, 1:])
        after, before, posts, replies = offsets[:, -1].unbind()
        stride, width = rows[:, 4:].amax(0).unbind()
        count = (
            schedule.counts[group].int()
            if getattr(schedule, "order", None) is not None
            else eligible.sum(dtype=torch.int32)
        )
        live = torch.stack(
            (
                count,
                after,
                after + before,
                count + posts,
                replies,
                stride.clamp_min(1),
                width,
            )
        )
        bounds = _bounds(device, max(1024, 1 << (limit - 1).bit_length()))[limit]
        self.live = torch.where((live <= bounds).all(), live, 0)

        def zeros(*shape, dtype=torch.int32):
            return torch.zeros(shape, device=device, dtype=dtype)

        views = cap[VIEWS]
        self.specs = zeros(views, 21)
        self.forms = zeros(cap[TOTAL], 3)
        self.jobs = zeros(cap[REPLIES], 10)
        self.meta = zeros(views, 25)
        self.views = zeros(views, VIEW)
        self.events = zeros(views * cap[STRIDE], EVENT)
        self.history = zeros(limit * (cap[STRIDE] + 5), dtype=torch.int64)
        self.safety = zeros(limit, 5, 34, dtype=torch.uint8)
        self.rows = zeros(cap[TOTAL], 115)
        args = (
            routes,
            offsets,
            self.live,
            self.specs,
            self.forms,
            self.jobs,
            self.meta,
            self.views,
            self.events,
            self.history,
            self.safety,
            self.rows,
        )
        if pool.cuda:
            tables, launch = wt_kernels._launcher()
            launch("wu_front", limit, pool.states, *args, limit)
            self._features(tables, launch, labels)
        else:
            wu_resident.run(pool, "wu_front", limit, *(x.numpy() for x in args))

    def _features(self, tables, launch, labels):
        # Use the same integer WT and reply code as exact-sized inference.
        live = self.live
        lanes, n, total, views, replies, stride, width = self.cap
        hands = self.rows
        groups = hands.new_empty((n, 4, 10, 5), dtype=torch.int64)
        result = hands.new_empty((n, 22), dtype=torch.int64)
        draws = hands.new_zeros((n, 34, 105), dtype=torch.int64)
        extra = self.extra = hands.new_empty(
            (total, 35, wt_kernels.EDIT_WIDTH), dtype=torch.int8
        )
        tokens = self.tokens = hands.new_zeros(
            (n, wt_kernels.TOKEN_FIELDS), dtype=torch.int16
        )
        launch("wt_local", n * 40, hands, *tables, groups, live=live)
        launch("wt_finish", (n + 31) // 32, hands, groups, result, n, live=live)
        launch("wt_future", n, hands, result, draws, live=live)
        launch("wt_extra", (total + 31) // 32, hands, extra, total, live=live)
        launch(
            "wt_tokens",
            (n + 31) // 32,
            hands,
            self.safety,
            result,
            extra,
            draws,
            tokens,
            n,
            live=live,
        )
        launch(
            "wu_draw_forecast",
            n,
            self.views,
            self.events,
            hands,
            result,
            self.history,
            draws,
            tokens,
            stride,
            stride + 5,
            n,
            live=live,
        )
        size = views * (ROW + width * 12) + replies * REPLY
        raw = self.raw = hands.new_zeros(size, dtype=torch.int16)
        # Public rows and replies are packed at live offsets by wu_discard.
        launch(
            "wu_discard",
            (views + 31) // 32,
            self.views,
            self.events,
            hands,
            self.safety,
            tokens,
            extra,
            raw,
            raw,
            self.jobs,
            raw,
            stride,
            width,
            views,
            live=live,
        )
        self.labels = None
        if labels:
            self.labels = hands.new_full((lanes, 926), -1, dtype=torch.int16)
            self.ron_families = hands.new_zeros((lanes, 3, 14), dtype=torch.int16)
            launch(
                "wu_labels",
                (lanes + 31) // 32,
                self.pool.states,
                self.specs,
                self.forms,
                self.offsets,
                hands,
                result,
                draws,
                self.safety,
                self.labels,
                self.ron_families,
                lanes,
                live=live,
            )

    def bind(self, tables, values):
        """Expose already-computed storage to the existing variable-width archive."""
        lanes = len(tables)
        after, before, posts, replies, stride, width = values
        stride = max(1, stride)
        total = after + before
        views = lanes + posts
        limits = (lanes, after, total, views, replies, stride, width)
        timer = latency.current()
        if any(a > b for a, b in zip(limits, self.cap, strict=True)):
            if timer and timer.phase:
                timer.native["capacity_reissues"] += lanes
            return None
        if timer and timer.phase:
            timer.native.update(
                fixed_inputs=lanes,
                scheduled_layouts=lanes,
                planned_lanes=lanes,
                planned_previews=posts,
                planned_replies=replies,
                resident_views=views,
                resident_forms=total,
            )

        def data(x):
            return x if self.pool.cuda else x.numpy()

        pos = data(self.offsets[:, : lanes + 1].contiguous())
        return SimpleNamespace(
            tables=tables,
            pool=self.pool,
            n=after,
            size=views,
            stride=stride,
            width=width,
            positions=pos,
            offsets=pos[0],
            meta=data(self.meta[:views]),
            view_specs=data(self.specs[:views]),
            form_specs=data(self.forms[:total]),
            work=data(self.jobs[: max(replies, 1)]),
            replies=replies,
            views=data(self.views[:views]),
            events=data(self.events[: views * stride].view(views, stride, EVENT)),
            history=data(self.history[: lanes * (stride + 5)].view(lanes, stride + 5)),
            rows=data(self.rows[:total]),
        )

    def archive(self, packet, targets):
        layout = packet.layout
        if targets is not None:
            targets.device = self.labels[: packet.lanes]
            targets.ron_families = self.ron_families[: packet.lanes]
            timer = latency.current()
            if timer and timer.phase:
                timer.native["label_rows"] += packet.lanes
                timer.native["label_download"] += (
                    targets.device.numel() * targets.device.element_size()
                )
        packet.device = self.raw[: packet.total]
        safety, tokens, extra = (
            self.safety[: packet.lanes],
            self.tokens[: layout.n],
            self.extra[: len(layout.rows)],
        )

        if packet.device_inputs:
            from .wu_inputs import Builder

            if self.builder is None:
                packet.builder = Builder(packet, safety, tokens, extra)
            else:
                packet.builder = self.builder
                self.builder.bind(packet, self.input_sizes)
                self.builder = None
                if (timer := latency.current()) and timer.phase:
                    timer.native["scheduled_input_rows"] += packet.lanes
                    timer.native["ahead_price_views"] += packet.size
            return lambda: None
        handles = packet.start_archive(deferred=True)
        _, launch = wt_kernels._launcher()
        ahead = os.getenv("WU_AHEAD_PRICES", "1") != "0"
        if ahead:
            packet.issue_prices(launch, safety, tokens, extra)

        def finish():
            handles()
            if not ahead:
                packet.pricing.cuda(launch, packet, layout.rows, safety, tokens, extra)
            packet.finish_archive()

        return finish
