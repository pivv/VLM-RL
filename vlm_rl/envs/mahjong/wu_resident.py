"""Connect resident table rows to WT kernels without uploading hand/event arrays.

The default layout and offsets come from wu_jobs. The historical Python
layout is retained as a reference for migration checks.
"""

import ctypes

import numpy as np

from . import call_preview, extra_routes, latency, wt_kernels


def run(pool, name, count, *args):
    if pool.cuda:
        _, launch = wt_kernels._launcher()
        launch(name, (count + 31) // 32, pool.states, *args, count)
    else:
        fn = getattr(wt_kernels._module(), name)
        fn.restype = None
        fn.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_int if isinstance(x, int) else ctypes.c_void_p for x in args]
            + [ctypes.c_int]
        )
        fn(
            pool.states.ctypes.data,
            *(x if isinstance(x, int) else x.ctypes.data for x in args),
            count,
        )


def upload(pool, array):
    if not pool.cuda:
        return array
    import torch

    return torch.from_numpy(array).to(pool.states.device, non_blocking=True)


def zeros(pool, *shape, dtype=np.int32):
    if not pool.cuda:
        return np.zeros(shape, dtype=dtype)
    import torch

    return torch.zeros(
        shape,
        device=pool.states.device,
        dtype={np.int32: torch.int32, np.int64: torch.int64, np.int16: torch.int16}[
            dtype
        ],
    )


class Layout:
    @latency.timed("requests")
    def __init__(self, tables, observations, cache, device):
        self.tables = tables
        self.pool = tables[0].pool
        if (
            self.pool is None
            or self.pool.cuda != (device == "cuda")
            or any(
                t.pool is not self.pool or t.phase != "play" or t.observation is not o
                for t, o in zip(tables, observations, strict=True)
            )
        ):
            raise ValueError(
                "WU batch must reference the live observation of each resident table"
            )
        if self.pool.cuda:
            import torch

            if self.pool.states.device.index != torch.cuda.current_device():
                raise ValueError(
                    "WU table and feature kernels must share the current CUDA device"
                )
        self.planned = []
        self.posts = []
        self.specs = []
        self.width, self.stride = 19, 1
        self.offsets = []
        after, before = [], []
        for i, o in enumerate(observations):
            self.offsets.append(len(after))
            plan = tuple(call_preview.requests(o))
            self.planned.append(plan)
            player = o.seats[o.seat]
            existing = [(k, tiles) for k, _, _, tiles in player.melds]
            melds = extra_routes.pack_melds(existing)
            if o.choices[0].kind == "discard":
                cuts = {}
                cache.discard_rows[id(o)] = cuts
                before.append((0, melds, i, -1))
                for c in o.choices:
                    f = c.tiles[0] // 4
                    if f not in cuts:
                        cuts[f] = len(after)
                        after.append((0, melds, i, f))
                continue
            posts = dict(plan)
            seen = set()
            for j, c in enumerate(o.choices):
                if c.kind in ("ron", "tsumo", "yao9"):
                    continue
                packed = (
                    extra_routes.pack_melds([*existing, (c.kind, c.tiles)])
                    if j
                    else melds
                )
                if packed in seen:
                    continue
                seen.add(packed)
                if j in posts:
                    before.append((j, packed, i, -1))
                    for f in dict.fromkeys(d.tiles[0] // 4 for d in posts[j].choices):
                        after.append((j, packed, i, f))
                else:
                    after.append((j, packed, i, -1))
        self.offsets.append(len(after))
        self.n = len(after)
        self.jobs = after + before

    def spec(self, packet, index, o, cuts, before, begin, end):
        if index < len(self.tables):
            lane, action = index, -1
        else:
            lane, action = self.posts[index - len(self.tables)]
        n = (
            len(o.choices)
            if cuts
            and not o.seats[o.seat].reached
            and len(o.choices) <= 14
            and all(c.kind == "discard" for c in o.choices)
            else 0
        )
        jobs = [cuts[c.tiles[0] // 4] for c in o.choices] if n else []
        # Small CPU index used only by archive/quote dispatch and packed views.
        v = packet.views[index]
        v[9:12] = o.drawn, len(o.hand), n
        if o.drawn:
            v[59 + len(o.hand) - 1] = o.hand[-1]
            if n:
                v[78 : 78 + n] = [c.tiles[0] for c in o.choices]
        self.specs.append(
            (
                self.tables[lane].slot,
                self.pool.walls.slot[self.tables[lane]._state.game],
                action,
                before,
                begin,
                end,
                n,
                *jobs,
                *([0] * (14 - n)),
            )
        )
        self.stride = max(self.stride, len(o.history))
        self.width = max(
            self.width,
            19
            + len(o.history)
            + sum(
                len(t) - 1 for p in o.seats for k, _, _, t in p.melds if k != "chakan"
            ),
        )

    def build(self, packet):
        from .wu_discard import EVENT, VIEW

        pool = self.pool
        packet.stride = self.stride
        packet.width = self.width
        n = packet.size
        specs = np.asarray(self.specs, np.int32)
        forms = np.asarray([(lane, j, cut) for j, _, lane, cut in self.jobs], np.int32)
        views = zeros(pool, n, VIEW)
        events = zeros(pool, n, self.stride, EVENT)
        history = zeros(pool, packet.lanes, 5 + self.stride, dtype=np.int64)
        visible = zeros(pool, n, 34)
        hands = zeros(pool, len(forms), 115)
        timer = latency.current()
        if timer and timer.phase:
            timer.native["resident_views"] += n
            timer.native["resident_forms"] += len(forms)
            if pool.cuda:
                timer.native["layout_upload"] += specs.nbytes + forms.nbytes
        if pool.cuda and timer and timer.phase:
            timer.mark(pool.states)
        specs = upload(pool, specs)
        run(pool, "wu_public", n, specs, views, events, history, visible, self.stride)
        self.view_specs, self.form_specs = specs, upload(pool, forms)
        run(pool, "wu_forms", len(forms), specs, self.form_specs, visible, hands)
        if pool.cuda and timer and timer.phase:
            timer.mark(hands, "resident_projection")
        if pool.cuda:
            packet.view_device, packet.event_device = views, events
        else:
            packet.views, packet.events = views, events
        self.rows, self.history = hands, history


class Targets:
    """One training-only side buffer. No table reference travels with a replay row."""

    def __init__(self, check=False):
        self.device_inputs = False
        self.check = check
        self.host = None
        self.device = None

    def prepare(self, layout, safety, result, draws):
        pool = layout.pool
        n = len(layout.tables)
        labels = zeros(pool, n, 926, dtype=np.int16)
        self.ron_families = zeros(pool, n, 3, 14, dtype=np.int16)
        if pool.cuda:
            labels.fill_(-1)
        else:
            labels.fill(-1)
        timer = latency.current()
        if pool.cuda and timer and timer.phase:
            timer.mark(labels)
        run(
            pool,
            "wu_labels",
            n,
            layout.view_specs,
            layout.form_specs,
            layout.offsets
            if hasattr(layout, "positions")
            else upload(pool, np.asarray(layout.offsets, np.int32)),
            layout.rows,
            result,
            draws,
            safety,
            labels,
            self.ron_families,
        )
        if pool.cuda:
            self.device = labels
        else:
            self.host = labels
        if timer and timer.phase:
            if pool.cuda:
                timer.mark(labels, "resident_labels")
                timer.native["label_download"] += labels.numel() * labels.element_size()
            timer.native["label_rows"] += n

    def read(self):
        if self.host is None:
            self.host = self.device.cpu().numpy()
        return self.host

    def discard(self, i, t):
        row = self.read()[i, :820].reshape(4, 205).copy()
        if self.check:
            from . import opponents

            scalar = opponents.discard_targets(
                t.board,
                t.observation,
                points=True,
                public_players=True,
                calls=True,
                opponent_tiles=True,
                turn_forecasts=True,
                rank_changes=True,
            )
            np.testing.assert_array_equal(
                row, scalar, err_msg=f"discard targets lane {i}"
            )
        return row

    def opened(self, i, t, o):
        from . import open_yaku

        raw = self.read()[i, 820:].reshape(53, 2)[: len(t.choices)]
        row = None
        if (raw[:, 0] >= 0).any():
            row = raw.astype(np.int8)
            if not self.device_inputs:
                row[o.choices[:, 0] == 0] = -1
        if self.check:
            ob = t.observation
            np.testing.assert_array_equal(
                row, open_yaku.targets(t.board, ob, o), err_msg=f"open targets lane {i}"
            )
        return row


class Reservoir:
    """Per-match screening and weighted replacement on the table device."""

    def __init__(self, pool, tables, selectors, *, risk):
        items = [(t.slot // 2, selectors[k[0]]) for k, t in tables.items()]
        if sorted(i for i, _ in items) != list(range(len(pool.states) // 2)):
            raise ValueError("each match must own one resident table")
        self.pool = pool
        first = items[0][1]
        self.budget = first.budget
        self.flags = int(first.prism) + 2 * int(risk)
        self.special = None
        if self.budget < 1:
            raise ValueError("empty PRISM budget")
        rng = np.zeros((len(items), 766), np.uint32)
        for i, selector in items:
            if (
                selector.budget != first.budget
                or selector.prism != first.prism
                or selector.late_wins
                or selector.saved
                or selector.finals
            ):
                raise ValueError("expected fresh normal-game selectors")
            rng[i, 136:761] = selector.rng.getstate()[1]
        self.rng = upload(pool, rng.view(np.int32))
        self.priorities = upload(
            pool, np.zeros((len(items), self.budget + 1), np.float64)
        )

    def advance(self, specs, reviews, choices, risk, actions, logp, *, details=None):
        n = len(actions)
        if (
            choices.shape != (n, choices.shape[1], 11)
            or logp.shape != (n,)
            or (self.flags & 2 and risk is None)
        ):
            raise ValueError("incomplete PRISM inputs")
        decisions = zeros(self.pool, n, 8)
        run(
            self.pool,
            "wu_select_roots",
            n,
            specs,
            reviews,
            choices,
            risk if risk is not None else specs,
            actions,
            logp,
            self.rng,
            self.priorities,
            decisions,
            choices.shape[1],
            self.budget,
            self.flags,
        )
        fields = (reviews, decisions)
        if self.special is not None:
            fields += (
                self.special.step(
                    specs,
                    reviews,
                    decisions,
                    choices,
                    *details,
                    risk=risk,
                    actions=actions,
                ),
            )
        if self.pool.cuda:
            import torch

            return torch.cat(fields, 1)
        return np.concatenate(fields, 1)


class Dispatch:
    """One inference batch. Keep the source bank intact until Lane.commit."""

    def __init__(self, tables, targets=None, prism=False, defer=False, reservoir=None):
        self.reservoir = reservoir
        self.defer = defer
        self.timeline = None
        self.sidecar = None
        self.tables = list(tables)
        self.pool = self.tables[0].pool
        if len({t.slot for t in self.tables}) != len(self.tables):
            raise ValueError("WU lane stepped twice in one batch")
        self.targets = targets
        self.prism = prism
        self.preview = None
        self.specs = self.report = self.review = None

    def bind(self, layout):
        if layout.tables != self.tables:
            raise ValueError("WU inference order differs from the table batch")
        self.specs = layout.view_specs[: len(self.tables)]

    def submit(
        self,
        actions,
        inputs=None,
        risk=None,
        log_probs=None,
        policy_best=None,
        q_best=None,
    ):
        import torch

        # The explicit --features cpu diagnostic may run a CUDA model.
        # Its fallback advances the CPU pool with the collected actions.
        if self.specs is None or actions.is_cuda != self.pool.cuda:
            if self.reservoir is not None:
                raise RuntimeError("cannot skip a native PRISM reservoir update")
            return
        n = len(self.tables)
        if actions.shape != (n,) or actions.dtype != torch.int64:
            raise ValueError("invalid WU sample batch")
        pool = self.pool
        timer = latency.current()
        if pool.cuda:
            if (
                actions.device != pool.states.device
                or torch.cuda.current_device() != actions.device.index
            ):
                raise ValueError("WU actions are on a different device")
            slot = self.specs[:, 0]
            # Sampled choices never round-trip through Python before stepping.
            jobs = torch.stack((slot, slot ^ 1, self.specs[:, 1], actions.int()), 1)
            if timer and timer.phase:
                timer.mark(jobs)
            self.report = pool.launch(jobs)
            if timer and timer.phase:
                timer.mark(jobs, "resident_step")
                timer.native["sampled_steps"] += n
        if self.prism and inputs is not None:

            def array(t, dtype):
                t = t.to(dtype).contiguous()
                return t if pool.cuda else t.numpy()

            choices, shape, safety = inputs[2], inputs[4], inputs[8]
            if (
                choices.shape != (n, choices.shape[1], 11)
                or shape.shape != (n, 14, 6)
                or safety.shape != (n, 14, 3)
                or (risk is not None and risk.shape != (n, 14))
            ):
                raise ValueError("invalid WU review shape")
            labels = self.targets is not None
            truth = (
                (self.targets.device if pool.cuda else self.targets.host)
                if labels
                else self.specs
            )
            candidates, outcomes = inputs[6], inputs[7]
            if candidates.shape != (n, choices.shape[1], 57) or outcomes.shape != (
                n,
                outcomes.shape[1],
                232,
            ):
                raise ValueError("invalid WU route layout")
            decision_rows = array(choices, torch.int64)
            shape_rows = array(shape, torch.float32)
            safety_rows = array(safety, torch.uint8)
            hand_rows = array(candidates, torch.int64)
            outcome_rows = array(outcomes, torch.int64)
            risks = array(risk, torch.float32) if risk is not None else None
            self.review = zeros(pool, n, 32)
            run(
                pool,
                "wu_prism",
                n,
                self.specs,
                decision_rows,
                shape_rows,
                safety_rows,
                risks if risks is not None else self.specs,
                truth,
                array(actions, torch.int64),
                hand_rows,
                outcome_rows,
                self.review,
                choices.shape[1],
                outcomes.shape[1],
                int(risk is not None) + 2 * labels + 4,
            )
            if self.reservoir is not None:
                if self.reservoir.pool is not pool or log_probs is None:
                    raise ValueError(
                        "PRISM state and action batch must share the same pool"
                    )
                details = None
                if self.reservoir.special is not None:
                    best = (
                        None
                        if policy_best is None
                        else array(torch.stack((policy_best, q_best), 1), torch.int64)
                    )
                    prediction = getattr(self, "prediction_reviews", None)
                    details = (
                        outcome_rows,
                        shape_rows,
                        truth if labels else None,
                        best,
                        array(prediction, torch.float32)
                        if prediction is not None
                        else None,
                        getattr(self.targets, "ron_families", None),
                        safety_rows,
                        hand_rows,
                        array(inputs[10], torch.float32)
                        if self.reservoir.special.pao_rate
                        else None,
                    )
                self.review = self.reservoir.advance(
                    self.specs,
                    self.review,
                    decision_rows,
                    risks,
                    array(actions, torch.int64),
                    array(log_probs, torch.float64),
                    details=details,
                )
                if timer and timer.phase:
                    timer.native["reservoir_rows"] += n
            if getattr(self, "oracle_review", None) is not None:
                side = self.oracle_review
                self.review = (
                    torch.cat((self.review, side), 1)
                    if pool.cuda
                    else np.concatenate((self.review, side.numpy()), 1)
                )
            if getattr(self, "wide", False):
                from . import wu_contrasts

                ranked = wu_contrasts.hints(
                    choices,
                    shape,
                    safety,
                    outcomes,
                    actions,
                    getattr(self, "prism_logits", None),
                    getattr(self, "prism_q", None),
                    truth if labels else None,
                    inputs[1][:, :14, 1],
                    seven=getattr(self, "seven", False),
                    risk=risk,
                )
                self.review = (
                    torch.cat((self.review, ranked), 1)
                    if pool.cuda
                    else np.concatenate((self.review, ranked.numpy()), 1)
                )
            if timer and timer.phase:
                if pool.cuda:
                    timer.mark(self.review, "resident_review")
                timer.native["prism_rows"] += n

        if self.timeline is not None:
            if pool.cuda:
                self.timeline.record(self, actions, inputs, self.retain)
            else:
                self.pending = (actions, inputs, self.retain)
        if (
            self.defer
            and pool.cuda
            and (self.review is not None or self.targets is not None)
        ):
            from .wu_review import Sidecar

            self.sidecar = Sidecar(self.review, self.targets)
            self.review = None

    def fields(self):
        return (
            self.report,
            self.review,
            self.targets.device if self.targets is not None else None,
            self.preview.selection if self.preview is not None else None,
        )

    def receive(self, fields):
        if self.preview is not None:
            self.preview.restore(fields[-1], self)
            self.preview = None
        fields = fields[:3]
        self.report, self.review, labels = (
            t.numpy() if t is not None else None for t in fields
        )
        if labels is not None:
            self.targets.host = labels
            self.targets.device = None

    def finish(self, batch):
        actions = [r[0] for r in batch]
        if self.report is None:
            result = self.pool.prepare(self.tables, actions)
            if self.timeline is not None:
                self.timeline.record(self, *self.pending)
                self.pending = None
            if self.preview is not None:
                # CPU compatibility mode mirrors the deferred CUDA report.
                if self.preview.selection.is_cuda:
                    raise RuntimeError("missing WU continuation report")
                self.preview.restore(self.preview.selection, self)
                self.preview = None
            return result
        return self.pool.finish(self.tables, actions, self.report)
