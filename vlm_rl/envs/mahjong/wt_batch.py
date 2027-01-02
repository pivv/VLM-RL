"""Precompute visible continuations across WT tables, never across PPO updates.

The collector, counterfactual branches and evaluation share this entry point.
The default has no CUDA dependencies. Contexts are scoped to the caller, so a
nested validation encode cannot read back its own proposed answers.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from functools import lru_cache

import numpy as np

from . import latency

_active = ContextVar("wt_prepared_hands", default=None)
_backend = ContextVar("wt_backend", default=(None, False))


@contextmanager
def feature_backend(device=None, check=False):
    if device not in (None, "cpu", "cuda") or (check and not device):
        raise ValueError("select cpu or cuda for batched WT features")
    token = _backend.set((device, check))
    try:
        yield
    finally:
        _backend.reset(token)


@dataclass
class Prepared:
    assembled: dict = field(default_factory=dict)
    packed: object = None
    shape: dict = field(default_factory=dict)
    routes: dict = field(default_factory=dict)
    decoded_paths: dict = field(default_factory=dict)
    suits: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)
    discard_rows: dict = field(default_factory=dict)
    visible: dict = field(default_factory=dict)
    safety: dict = field(default_factory=dict)
    outcomes: np.ndarray | None = None
    widths: np.ndarray | None = None
    faces: np.ndarray | None = None
    changes: np.ndarray | None = None
    results: np.ndarray | None = None

    def paths(self, key):
        from .prospects import Route

        i = self.routes[key]
        if i not in self.decoded_paths:
            paths = tuple(
                Route((v >> 34) - 1, v & ((1 << 34) - 1))
                if v >> 34 < 99
                else Route(-1, 0)
                for v in self.results[i, 2:13].tolist()
            )
            self.decoded_paths[i] = paths
        return self.decoded_paths[i]


@lru_cache(maxsize=16)
def _valuable(seat, wind):
    return tuple(sorted({27 + seat, 27 + wind, 31, 32, 33}))


def _public_history(obs):
    # Keep event order. Even a non-discard move expires same-cycle safety.
    seats = obs.seats[obs.seat :] + obs.seats[: obs.seat]
    row = []
    for seat in seats:
        river = 0
        for tile in seat.discards:
            river |= 1 << (tile // 4)
        row.append(river)
    row.append(sum(1 << j for j, seat in enumerate(seats[1:]) if seat.reached))
    for event in obs.history:
        code = 512 | ((event.seat - obs.seat) % 4)  # zero is padding
        if event.kind in ("discard", "riichi"):
            code |= (event.tiles[0] // 4 + 1) << 2
            if event.kind == "riichi":
                code |= 256
        row.append(code)
    return row


def backend_settings():
    return _backend.get()


def prepared():
    return _active.get()


@latency.timed("requests")
def _requests(observations, cache):
    from . import extra_routes as er
    from . import prospects
    from . import yaku_distance as yd
    from .policy import FACE, PLAIN_FACE
    from .rules import rules_for

    def describe(current, winds, open_simple, double, visible, lane):
        public = {t for _, tiles in current for t in tiles}
        opened = any(k != "ankan" for k, _ in current)
        header = (
            er.pack_melds(current),
            *winds,
            yd._counts(public),
            not opened or open_simple,
            any(k == "chi" for k, _ in current),
            opened,
            double,
            visible,
            lane,
        )
        return public, header

    after, before = {}, {}
    public_rows = []
    for lane, obs in enumerate(observations):
        faces = PLAIN_FACE if obs.game_type & 2 else FACE
        me = obs.seats[obs.seat]
        winds = (obs.seat - obs.dealer) % 4, obs.round_index // 4
        melds = [(kind, tiles) for kind, _, _, tiles in me.melds]
        visible = yd._counts(prospects.visible_tiles(obs))
        cache.visible[id(obs)] = visible
        public_rows.append(_public_history(obs))
        double = rules_for(obs.rules).double_yakuman

        context = winds, not (obs.game_type & 4), double, visible, lane
        # The visible board and the pre-discard shape are identical across
        # all legal cuts, including red and ordinary copies of the same five.
        base = describe(melds, *context)
        held = yd._counts(obs.hand)
        cuts = {}
        seen = set()
        for choice in obs.choices:
            if choice.kind in ("ron", "tsumo", "yao9"):
                continue
            if choice.kind in ("discard", "riichi"):
                cut = choice.tiles[0] // 4
                if cut in cuts:
                    continue
                if not cuts:
                    before[held, *base[1], -1] = None
                    cache.discard_rows[id(obs)] = cuts
                hand = held[:cut] + (held[cut] - 1,) + held[cut + 1 :]
                cuts[cut] = after.setdefault((hand, *base[1], cut), len(after))
                continue
            identity = choice.kind, tuple(t // 4 for t in choice.tiles)
            if identity in seen:
                continue
            seen.add(identity)
            public, header = (
                describe(melds + [(choice.kind, choice.tiles)], *context)
                if choice.kind in yd.MELDS
                else base
            )
            if choice.kind in yd.MELDS or len(obs.hand) % 3 == 2:
                hand = yd._counts(t for t in obs.hand if t not in public)
                if sum(hand) % 3 == 2:
                    before[hand, *header, -1] = None
                else:
                    after.setdefault((hand, *header, -1), len(after))
            for cards in yd._continuations(obs, choice, faces):
                cut = next(
                    (t // 4 for t in obs.hand if t not in public and t not in cards), -1
                )
                after.setdefault((yd._counts(cards), *header, cut), len(after))
    return list(after), list(before), public_rows


def prefetch_inputs(model, dispatch):
    """Queue the next native observations before reading the last turn.

    Only stable GPU bank indices are used now. Python choices and events
    are resolved after the corresponding transition reports are consumed.
    """
    from . import wt_kernels, wu_jobs

    device, check = backend_settings()
    if check or not (
        model.whole_waits
        and model.public_players
        and model.match_format
        and not model.opponent_history
    ):
        return
    if dispatch.planned is None and not getattr(dispatch, "device_inputs", False):
        return
    front = getattr(dispatch, "front", None)
    dispatch.front = None
    layout = (
        front.bind(dispatch.tables, dispatch.planned[1]) if front is not None else None
    )
    fixed = layout is not None
    if not fixed:
        layout = wu_jobs.Layout(
            dispatch.tables,
            device,
            dispatch.routes,
            dispatch.planned,
            branch_pool=getattr(dispatch, "branch_pool", None),
        )
    dispatch.bind(layout)
    packet = wu_jobs.Packet(layout, dispatch.tables, model.rank_utility, False)
    packet.device_inputs = getattr(dispatch, "device_inputs", False)
    if fixed and layout.pool.cuda:
        finish = front.archive(packet, dispatch.targets)
    else:
        finish = wt_kernels.run(
            layout.rows,
            layout.n,
            device,
            layout.history,
            packet,
            layout=layout,
            targets_out=dispatch.targets,
            deferred=True,
        )
    dispatch.prepared_inputs = packet, finish
    timer = latency.current()
    if timer and timer.phase:
        timer.native["ahead_inputs"] += len(dispatch.tables)


@latency.timed("restore")
def _pack(after, before, public_rows):
    jobs = after + before
    rows = np.array(
        [
            (
                *h,
                *fixed,
                seat,
                wind,
                simple,
                chi,
                sum(h),
                len(m),
                *m,
                *([65535] * (4 - len(m))),
                double,
                *visible,
                lane,
                cut,
            )
            for h, m, seat, wind, fixed, simple, chi, _, double, visible, lane, cut in jobs
        ],
        dtype=np.int32,
    )
    history = np.zeros((len(public_rows), max(map(len, public_rows))), dtype=np.int64)
    for i, row in enumerate(public_rows):
        history[i, : len(row)] = row
    return jobs, rows, history


def _prepare(
    observations,
    device,
    wu=False,
    utility=None,
    tables=None,
    targets=None,
    dispatch=None,
):
    from . import wt_kernels

    cache = Prepared()
    from .wu_discard import Discards

    if wu and tables is not None:
        pending = getattr(dispatch, "prepared_inputs", None)
        if pending is not None:
            dispatch.prepared_inputs = None
            discard, finish = pending
            if tables != discard.layout.tables or observations != tables:
                raise RuntimeError("WU prefetch used on another table group")
            finish()
        else:
            if os.getenv("WU_DEVICE_JOBS", "1") != "0":
                from . import wu_jobs

                layout = wu_jobs.Layout(
                    tables,
                    device,
                    getattr(dispatch, "routes", None),
                    getattr(dispatch, "planned", None),
                )
                discard = wu_jobs.Packet(
                    layout, observations, utility, backend_settings()[1]
                )
            else:
                from .wu_resident import Layout

                layout = Layout(tables, observations, cache, device)
                discard = Discards(
                    observations, cache, layout.jobs, layout.n, utility, resident=layout
                )
            if dispatch is not None:
                dispatch.bind(layout)
            wt_kernels.run(
                layout.rows,
                layout.n,
                device,
                layout.history,
                discard,
                layout=layout,
                targets_out=targets,
            )
        cache.assembled = discard.restore(observations)
        cache.packed = discard
        if discard.valid.all():
            return cache
        # Only incomplete imported lessons may require the scalar encoder.
        timer = latency.current()
        if timer and timer.phase:
            timer.native["resident_retry"] += len(observations)
        if observations and observations[0] is tables[0]:
            observations[:] = [t.observation for t in tables]
        return _prepare(observations, device, wu, utility)
    after, before, public_rows = _requests(observations, cache)
    if not after:
        return cache
    jobs, rows, history = _pack(after, before, public_rows)
    discard = Discards(observations, cache, jobs, len(after), utility) if wu else None
    results, draws, (extra, tokens, safety) = wt_kernels.run(
        rows, len(after), device, history, *([discard] if wu else [])
    )
    if discard is not None:
        cache.assembled = discard.restore(observations)
        cache.packed = discard
        if discard.valid.all():
            return cache
    cache.safety = {id(o): safety[i] for i, o in enumerate(observations)}
    wt_kernels.report("피처 복원 및 울기 후속 타패 계산")
    cache.results = results
    cache.outcomes = tokens[:, :232]
    cache.widths = tokens[:, 232:276].reshape(-1, 11, 4)
    cache.faces = tokens[:, 276:412].reshape(-1, 34, 4)
    cache.changes = tokens[:, 412:634].reshape(-1, 3, 74)
    fallback_cuts = {}
    if discard is not None and discard.remap is not None:
        fallback_cuts = {
            i: cache.discard_rows[id(obs)]
            for i, obs in enumerate(observations)
            if not discard.valid[i] and id(obs) in cache.discard_rows
        }
    for i, (
        h,
        m,
        seat,
        wind,
        fixed,
        simple,
        chi,
        opened,
        double,
        visible,
        lane,
        cut,
    ) in enumerate(jobs):
        if discard is not None and discard.valid[lane]:
            continue
        original = i
        if discard is not None and discard.remap is not None:
            i = int(discard.remap[i])
            if i < 0:
                raise RuntimeError("missing WU exception lane")
            if cut >= 0 and lane in fallback_cuts:
                fallback_cuts[lane][cut] = i
        cache.extra[h, m, seat, wind] = extra[i]
        if original >= len(after):
            continue
        # The same structural hand can be reached with different rivers,
        # so never reuse furiten-sensitive outputs on the shape key alone.
        river = public_rows[lane][0]
        key = h, m, seat, wind, simple, visible, river
        cache.tokens[key, cut] = i
        cache.tokens[key, -1] = i  # mode 2 ignores the candidate discard
        valuable = _valuable(seat, wind)
        v = int(results[i, 1])
        cache.shape[h] = i
        cache.routes[h, fixed, valuable, chi, simple] = i
        cache.suits[h, fixed, valuable, opened] = cache.outcomes[i, 81:111]
        if v >> 34 == 1:
            cache.scores[h, m, seat, wind, simple, double] = draws[i]
        if v >> 34 == 2:
            chunks = cache.outcomes[i, 172:178].tolist()
            cache.calls[h, v & ((1 << 34) - 1)] = tuple(
                chunks[j] | chunks[j + 1] << 12 | chunks[j + 2] << 24 for j in (0, 3)
            )
    return cache


def discard_outcomes(obs, choices, draw_faces, choice_draws, ippatsu_quotes):
    """Gather the native WU discard rows. Physical choices keep distinct IDs.

    Quotes, declaration pairs and no-yaku open waits use the full scoring
    path. The aligned 34-face and width summaries are also used on that path.
    """
    from . import extra_routes
    from . import yaku_distance as yd
    from .hands import ORPHANS

    batch = prepared()
    me = obs.seats[obs.seat]
    if (
        batch is None
        or id(obs) not in batch.discard_rows
        or obs.remaining < 5
        or me.reached
        or any(c.kind != "discard" for c in obs.choices)
    ):
        return None
    ids = batch.discard_rows[id(obs)]
    actions = np.flatnonzero(choices[:, 0])
    tiles = [obs.choices[a].tiles[0] for a in actions]
    faces = [tile // 4 for tile in tiles]
    indices = [ids[f] for f in faces]
    rows = batch.outcomes[indices]
    shanten = rows[:, yd.SHANTEN]
    # Scalar fallback for incomplete native snapshots. Price near hands
    # from the physical options in yaku_distance, never a face-only cache.
    if np.any(shanten <= 1):
        return None
    parent = actions + 1
    rows[:, yd.PARENT] = parent
    packed = extra_routes.pack_melds([(kind, tiles) for kind, _, _, tiles in me.melds])
    edits = batch.extra[
        yd._counts(obs.hand), packed, (obs.seat - obs.dealer) % 4, obs.round_index // 4
    ]
    rows[:, yd.MORE_YAKU : yd.NAGASHI] = edits[faces, : len(extra_routes.FAMILIES)]
    if not any(me.called) and all(t // 4 in ORPHANS for t in me.discards):
        rows[:, yd.NAGASHI] = [f in ORPHANS for f in faces]
    if draw_faces is not None and obs.drawn and obs.hand[-1] in tiles:
        j = tiles.index(obs.hand[-1])
        draw_faces[:] = batch.faces[indices[j]]
        draw_faces[:, 3] &= ~32
        if shanten[j] == 1 and not rows[j, yd.CLOSED] and not rows[j, yd.YAKUHAI]:
            draw_faces[:, 2:4] = batch.changes[indices[j], 2, 6:].reshape(34, 2)
    plans = np.empty((len(indices), 137), np.int16)
    plans[:, 0] = np.arange(1, len(indices) + 1)
    plans[:, 1:] = batch.faces[indices].reshape(len(indices), -1)
    choice_draws.extend(plans)
    ippatsu_quotes.extend([(0, 0)] * len(indices))
    return rows


def compare(expected, actual, lane):
    for item in fields(expected):
        a, b = getattr(expected, item.name), getattr(actual, item.name)
        if isinstance(a, np.ndarray):
            if (
                isinstance(b, np.ndarray)
                and a.dtype == b.dtype
                and np.array_equal(a, b)
            ):
                continue
            where = ""
            if isinstance(b, np.ndarray) and a.shape == b.shape:
                idx = np.argwhere(a != b)
                if len(idx):
                    key = tuple(idx[0].tolist())
                    where = f" {key} expected {a[key]} got {b[key]}"
        elif a is b or (a is not None and a == b):
            continue
        else:
            where = f" expected {a} got {b}"
        raise ValueError(f"WT feature mismatch on lane {lane} field {item.name}{where}")


@latency.timed("encode")
def encode_batch(model, observations, *, tables=None, targets=None, dispatch=None):
    device, check = _backend.get()
    wu = getattr(model, "decision_tokens", False)
    if not device and not wu:
        return [model.encode(o) for o in observations]
    if not getattr(model, "draw_recovery", False):
        raise ValueError("WT feature kernel needs a draw recovery policy")
    fast = (
        wu
        and model.whole_waits
        and model.public_players
        and not model.opponent_history
        and model.match_format
    )
    # Native tables are stable until dispatch commits. Only materialize
    # scalar observations for the explicit reference check.
    resident = (
        fast
        and device
        and tables is not None
        and not check
        and os.getenv("WU_DEVICE_JOBS", "1") != "0"
        and dispatch is not None
    )
    if resident and getattr(dispatch, "device_inputs", False):
        if getattr(dispatch, "prepared_inputs", None) is None:
            dispatch.planned = getattr(dispatch, "planned", None)
            dispatch.routes = getattr(dispatch, "routes", None)
            prefetch_inputs(model, dispatch)
        packet, finish = dispatch.prepared_inputs
        dispatch.prepared_inputs = None
        if packet.layout.tables != list(tables) or not packet.device_inputs:
            raise RuntimeError("WU resident packet belongs to another batch")
        finish()
        return packet.builder.encode(
            model,
            targets,
            stage=getattr(dispatch, "joint", False),
            preview_stage=getattr(dispatch, "preview_stage", None),
        )
    observations = list(tables if resident else observations)
    cache = (
        _prepare(
            observations,
            device,
            fast,
            getattr(model, "rank_utility", None),
            tables,
            targets,
            dispatch,
        )
        if device
        else None
    )
    active = _active.set(cache)
    checks = []
    try:
        if wu:
            from .call_preview import resolve

            def encode(obs, cuts):
                row = cache.assembled.get(id(obs)) if cache else None
                if row is None:
                    row = model.encode(obs, followups=cuts)
                elif id(obs) in cache.packed.pricing.mapping:
                    row = cache.packed.pricing.select(obs, row, cuts)
                elif row.offer != 3:
                    row = cache.packed.resolve(obs, row, cuts)
                if check:
                    checks.append((obs, cuts.copy(), row))
                return row

            data = cache.packed if cache is not None else None

            native_link = (
                dispatch is not None
                and (check or getattr(dispatch, "link_previews", False))
                and hasattr(data, "layout")
                and hasattr(model, "preview_tensor")
                and (
                    check or device == "cuda" or os.getenv("WU_DEVICE_PREVIEWS") == "1"
                )
                and os.getenv("WU_DEVICE_PREVIEWS", "1") != "0"
                and data.valid.all()
                and model.state.weight.device.type == device
            )

            def pack(rows):
                if getattr(rows, "linked_inputs", None) is not None:
                    return rows
                if (
                    data is not None
                    and cache.assembled
                    and getattr(model, "compact_waits", False)
                ):
                    return data.attach(rows, check)
                return rows

            batch = pack(
                resolve(
                    model,
                    observations,
                    encode,
                    planned=data.planned if data else None,
                    device_plan=(data, dispatch, check) if native_link else None,
                    pack=pack,
                )
            )
        else:
            batch = [model.encode(o) for o in observations]
    finally:
        _active.reset(active)
    if checks:
        from .wt_kernels import report

        report("타패·울기 피처와 원본 계산 대조")
    if wu:
        for lane, (o, cuts, candidate) in enumerate(checks):
            compare(model.encode(o, followups=cuts), candidate, lane)
        return batch
    if check:
        for lane, (o, candidate) in enumerate(zip(observations, batch, strict=True)):
            compare(model.encode(o), candidate, lane)
    return batch


def preview_scores(obs, counts, packed):
    from .rules import rules_for

    if (batch := prepared()) is None:
        return None
    closed = all(m >> 13 == 0 for m in packed)
    return batch.scores[
        counts,
        packed,
        (obs.seat - obs.dealer) % 4,
        obs.round_index // 4,
        closed or not (obs.game_type & 4),
        rules_for(obs.rules).double_yakuman,
    ]


def score_with_bonuses(board, seat, packed):
    """Riichi and visible dora are independent of the winning decomposition."""
    bits = int(packed) & ((1 << 64) - 1)
    if not bits:
        raise ValueError("WT structural wait has no winning decomposition")
    han = bits >> 58
    fu = ((bits >> 52) & 63) * 5
    mask = bits & ((1 << 52) - 1)
    yakuman = mask >> 37
    if yakuman:
        han = (han - 32) * 13
    else:
        if board.players[seat].is_reached:
            mask |= 1 << 1
            han += 1
        if han:
            dora, _, red = board.compute_player_dora_num(seat)
            if dora:
                mask |= 1 << 52
                han += int(dora)
            if red:
                mask |= 1 << 54
                han += int(red)
    kinds = []
    while mask:
        bit = mask & -mask
        kinds.append(bit.bit_length() - 1)
        mask -= bit
    return han if yakuman else min(han, 13), fu, None, None, (han,), kinds
