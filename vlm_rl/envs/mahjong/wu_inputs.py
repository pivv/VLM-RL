"""Device-only WU feature joining, including scored moves and forced replies.

Only the dimensions for two dense PyTorch batches cross the device boundary.
The host never enumerates a hand, a preview, or a win quote. The reference
backend calls the same two kernels as ordinary C++ for differential tests.
"""

import ctypes
import os
from functools import lru_cache
from time import perf_counter_ns

import torch

from . import decision_tokens, latency, preview_reuse, wt_kernels
from .wu_discard import ROW
from .wu_quotes import DETAIL


@lru_cache(maxsize=16)
def _utility(device, values):
    return torch.tensor(values, dtype=torch.int32).to(device, non_blocking=True)


def enabled(pool):
    return os.getenv("WU_DEVICE_INPUTS", "1" if pool.cuda else "0") != "0"


class Key:
    """Opaque per-decision identity for timeline, PRISM and the PPO bank."""

    __slots__ = ("decision", "sizes")

    def __init__(self, sizes, decision):
        self.decision = decision
        self.sizes = sizes

    @property
    def state(self):
        return self


def _launch(name, n, arrays, sizes):
    if arrays[0].is_cuda:
        _, launch = wt_kernels._launcher()
        launch(name, n, *arrays, *sizes)
    else:
        fn = getattr(wt_kernels._module(), name)
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p] * len(arrays) + [ctypes.c_int] * len(sizes)
        fn(*(v.data_ptr() for v in arrays), *sizes)


class Builder:
    def __init__(self, packet, safety, tokens, extra):
        layout = packet.layout
        raw = packet.device if layout.pool.cuda else torch.from_numpy(packet.raw)
        self.prepare(
            layout,
            packet.lanes,
            packet.size,
            packet.stride,
            raw,
            safety,
            tokens,
            extra,
            packet.utility,
        )
        self.bind(packet, None)

    @classmethod
    def ahead(cls, front, utility):
        """Start scoring and gather extents as part of the schedule report."""
        from .wu_front import LANES, STRIDE, VIEWS

        obj = cls.__new__(cls)
        obj.prepare(
            front,
            front.cap[LANES],
            front.cap[VIEWS],
            front.cap[STRIDE],
            front.raw,
            front.safety,
            front.tokens,
            front.extra,
            utility,
            live=front.live,
        )
        return obj

    def prepare(
        self,
        layout,
        capacity,
        size,
        stride,
        raw,
        safety,
        tokens,
        extra,
        utility,
        live=None,
    ):
        self.device = raw.device
        self.raw = raw
        fixed = live is not None
        self.utility = tuple(utility)

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        meta = tensor(layout.meta)
        self.positions = tensor(layout.offsets if fixed else layout.positions)
        starts = self.starts = meta.new_zeros(size + 1)
        torch.cumsum(meta[:, 24], 0, out=starts[1:], dtype=torch.int32)
        slots = 53 * capacity + 28 * (size - capacity)
        jobs = meta.new_empty((slots, 13))
        self.rows = raw[: size * ROW].view(size, ROW)
        details = raw.new_empty((slots, DETAIL))
        counts = meta.new_zeros((size, 8))
        specs, forms = (
            (layout.specs, layout.forms)
            if fixed
            else (layout.view_specs, layout.form_specs)
        )
        if not fixed:
            live = starts  # Unused pointer for the exact-size launch.
        args = (
            layout.pool.states,
            specs,
            meta,
            forms,
            self.positions,
            starts,
            _utility(self.device, self.utility),
            layout.views,
            layout.events,
            layout.rows,
            safety,
            tokens,
            extra,
            raw,
            jobs,
            details,
            counts,
            live,
        )
        _launch(
            "wu_input_prices",
            size,
            tuple(map(tensor, args)),
            (capacity, stride, size, int(fixed)),
        )
        self.preview = counts[:, 4].cumsum(0, dtype=torch.int32)
        self.parent = meta[:, 0]
        self.tables = (
            meta,
            tensor(layout.views),
            self.rows,
            jobs,
            details,
            starts,
            self.positions[2],
            counts,
            self.preview,
        )
        # All widths are computed without knowing the greedy actor result.
        # The maximum quote count for each candidate bounds every legal pick.
        dims = torch.cat((counts[:, :4], self.rows[:, 375:376].int()), 1)
        main = dims[:capacity].clone()
        main[:, 2:4] += counts[:capacity, 6:7]
        if fixed:
            main.masked_fill_(
                (torch.arange(capacity, device=self.device) >= live[0])[:, None], 0
            )
        prior = dims.masked_fill(counts[:, 4:5] == 0, 0)
        self.summary = torch.cat(
            (
                main.amax(0),
                prior.amax(0),
                counts[:, 4:7].sum(0, dtype=torch.int32),
                counts[:, 7].amax(0, keepdim=True),
            )
        )

    def bind(self, packet, host):
        if tuple(packet.utility) != self.utility:
            raise ValueError("WU policy utility changed between schedule and inference")
        self.lane_tables = packet.layout.tables
        self.lanes, self.width, self.size, self.offset = (
            packet.lanes,
            packet.width,
            packet.size,
            packet.offset,
        )
        self.ready = None
        if host is not None:
            self.sizes = host
        elif self.device.type == "cuda":
            from .wu_review import stage_report

            self.ready, self.sizes = stage_report(self.summary)
        else:
            self.sizes = self.summary

    def assemble(self, n, dims, links, picks=None):
        a, k, s, p, h = dims
        main = picks is not None
        count = self.lanes if main else self.size

        def buf(*shape, dtype=torch.int16):
            return torch.zeros((n, *shape), dtype=dtype, device=self.device)

        choices = buf(a, 11)
        candidates = buf(a, 57)
        outcomes = buf(k, 232)
        plans = buf(p, 34, 4)
        ends = buf(p)
        ipp = buf(k, 2)
        masks = buf(a)
        current = buf(3, 34)
        standing = buf(34, 4)
        risk = buf(a, decision_tokens.call_preview.RISK_WIDTH, dtype=torch.float32)
        rank = buf(a, 33, dtype=torch.float32)
        shape = buf(14, 6, dtype=torch.float32)
        flags = buf(3)
        ids = buf(dtype=torch.int32)
        _launch(
            "wu_input_fill",
            count,
            (
                *self.tables,
                picks if main else ids,
                choices,
                candidates,
                outcomes,
                plans,
                ends,
                ipp,
                masks,
                current,
                standing,
                risk,
                rank,
                shape,
                flags,
                ids,
                links,
            ),
            (a, k, p, self.lanes, count, int(main)),
        )
        public = self.raw[self.size * ROW : self.offset].view(self.size, self.width, 12)
        rivers = self.rows[: self.lanes, 1382:1518]
        if main:
            x = self.rows[:n]
            public = public[:n]
            rivers = rivers.clone(memory_format=torch.contiguous_format)
        else:
            x = self.rows.index_select(0, ids)
            public = public.index_select(0, ids)
            # The preview ends before the chosen discard. Chi/pon change
            # the hand, meld and ippatsu, but all previews still see the
            # parent's four rivers. Resolve compacted view IDs to lanes.
            rivers = rivers.index_select(0, self.parent.index_select(0, ids))
        f = x[:, :374].view(torch.float32)
        choices = choices.long()
        outcomes = outcomes.long()
        extras = decision_tokens.route(
            choices, outcomes, s, risk, plans, ends.long(), flags[:, 1:].long(), ipp
        )
        return (
            # Neither narrow view should keep the whole native scratch bank
            # alive. In particular, give the state projections the same dense
            # leading dimension as the ordinary batch and PPO gather.
            f[:, :89].clone(memory_format=torch.contiguous_format),
            public[:, :h].long(),
            choices,
            flags[:, 0].long(),
            shape,
            x[:, 1328:1340].view(n, 4, 3).byte(),
            candidates.long(),
            outcomes,
            x[:, 1340:1382].view(n, 14, 3).byte(),
            rank,
            torch.cat((f[:, 173:], x[:, 6820:].view(torch.float32)), 1),
            standing,
            masks,
            current,
            rivers.view(n, 4, 34),
            *extras,
        )

    @torch.no_grad()
    def encode(self, model, targets=None, *, stage=False, preview_stage=None):
        timer = latency.current()
        if self.ready is not None:
            start = perf_counter_ns()
            with latency.stream_gap("input_shape"):
                self.ready.synchronize()
            if timer and timer.phase:
                timer.native["input_shape_wait_ns"] += perf_counter_ns() - start
                timer.native["input_shape_bytes"] += self.sizes.nbytes
        sizes = self.sizes.tolist()
        n, shared, reach, error = sizes[10:]
        if error:
            raise ValueError("WU resident input extent or action mismatch")
        lanes = self.lanes
        if timer and timer.phase:
            # A rolling lane is assembled twice but its preview runs only once.
            if preview_stage == "draft":
                timer.native["draft_input_rows"] += lanes
            else:
                timer.native["device_inputs"] += lanes
                timer.native["device_input_batches"] += 1
            timer.native["preview_batches"] += int(n > 0 and preview_stage is None)
            if preview_stage != "ready":
                timer.native["linked_previews"] += n
                timer.native["preview_rows"] += n
                timer.native["preview_meld_rows"] += n - shared
                timer.native["preview_declarations"] += reach
        lookup = self.starts.new_zeros(lanes)
        links = preview_reuse.DeviceLinks(lookup, shared, reach) if shared else None
        if stage:
            # Only device tensors and routing state. No observation or action
            # needs to leave the device while another table joins this call.
            self.routing = (sizes, lookup, targets)
            self.preview_rows = n
            return self
        predictions = None
        measure = n and timer and timer.phase
        if n:
            if measure:
                start = timer.stamp(lookup)
            inputs = self.assemble(n, sizes[5:10], lookup)
            draft = preview_reuse.Batch([None] * n, links)
            draft.linked_inputs = inputs
            if measure:
                prepared = timer.stamp(lookup)
            picks = model.preview_tensor(draft).float().contiguous()
            if measure:
                chosen = timer.stamp(lookup)
            predictions = draft.predictions
            del draft, inputs
        else:
            picks = self.starts  # never read without preview lanes
        batch = self.main(sizes, lookup, targets, picks, links, predictions)
        if measure:
            # The same kernel builds the whole main batch and joins the
            # selected discard. Do not charge that kernel to preview alone.
            timer.preview_spans.append((start, prepared, chosen, timer.stamp(lookup)))
        return batch

    def preview_inputs(self):
        sizes, lookup, _ = self.routing
        return self.assemble(self.preview_rows, sizes[5:10], lookup)

    def resolve(self, picks=None):
        sizes, lookup, targets = self.routing
        del self.routing, self.preview_rows
        if (picks is None) != (sizes[10] == 0):
            raise RuntimeError("missing or unexpected joint preview")
        return self.main(
            sizes, lookup, targets, self.starts if picks is None else picks
        )

    def main(self, sizes, lookup, targets, picks, links=None, predictions=None):
        lanes = self.lanes
        if sizes[10] and (
            picks.ndim != 2 or picks.shape[1] != 17 or picks.shape[0] != sizes[10]
        ):
            raise ValueError("invalid WU continuation selection layout")
        tensors = self.assemble(lanes, sizes[:5], lookup, picks)
        if targets is not None:
            targets.device_inputs = True
            labels = (
                targets.device
                if targets.device is not None
                else torch.as_tensor(targets.host)
            )
            choices = tensors[2]
            labels[:, 820:].view(lanes, 53, 2)[:, : choices.size(1)].masked_fill_(
                choices[:, :, 0:1] == 0, -1
            )
        dims = (sizes[4], *sizes[:4])
        batch = preview_reuse.Batch(
            # Branch-only schedules already selected decision rows on device.
            [None] * lanes
            if getattr(self, "branch_only", False)
            else (Key(dims, len(t.choices) > 1) for t in self.lane_tables),
            links,
            predictions,
        )
        batch.linked_inputs = tensors
        return batch
