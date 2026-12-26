"""Precompute visible continuations across WT tables, never across PPO updates.

The collector, counterfactual branches and evaluation share this entry point.
The default has no CUDA dependencies. Contexts are scoped to the caller, so a
nested validation encode cannot read back its own proposed answers.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields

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
    shape: dict = field(default_factory=dict)
    routes: dict = field(default_factory=dict)
    suits: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    switches: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)


def prepared():
    return _active.get()


@latency.timed("requests")
def _requests(observations):
    from . import extra_routes as er
    from . import yaku_distance as yd
    from .policy import FACE, PLAIN_FACE
    from .rules import rules_for

    after, before = {}, {}
    for obs in observations:
        faces = PLAIN_FACE if obs.game_type & 2 else FACE
        me = obs.seats[obs.seat]
        winds = (obs.seat - obs.dealer) % 4, obs.round_index // 4
        melds = [(kind, tiles) for kind, _, _, tiles in me.melds]
        seen = set()
        for choice in obs.choices:
            if choice.kind in ("ron", "tsumo", "yao9"):
                continue
            # Physical copies and riichi/dama have the same structural paths.
            identity = (
                ("discard" if choice.kind == "riichi" else choice.kind),
                tuple(t // 4 for t in choice.tiles),
            )
            if identity in seen:
                continue
            seen.add(identity)
            current = melds + (
                [(choice.kind, choice.tiles)] if choice.kind in yd.MELDS else []
            )
            packed = er.pack_melds(current)
            public = {t for _, tiles in current for t in tiles}
            fixed = yd._counts(public)
            chi = any(k == "chi" for k, _ in current)
            opened = any(k != "ankan" for k, _ in current)
            simple = not opened or not (obs.game_type & 4)
            header = (
                packed,
                *winds,
                fixed,
                simple,
                chi,
                opened,
                rules_for(obs.rules).double_yakuman,
            )
            if choice.kind in yd.MELDS or len(obs.hand) % 3 == 2:
                hand = yd._counts(t for t in obs.hand if t not in public)
                (before if sum(hand) % 3 == 2 else after)[hand, *header] = None
            for cards in yd._continuations(obs, choice, faces):
                after[yd._counts(cards), *header] = None
    return list(after), list(before)


@latency.timed("restore")
def _prepare(observations, device):
    from . import extra_routes as er
    from . import prospects, wt_kernels

    cache = Prepared()
    after, before = _requests(observations)
    if not after:
        return cache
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
            )
            for h, m, seat, wind, fixed, simple, chi, _, double in jobs
        ],
        dtype=np.int32,
    )
    results, draws, extra = wt_kernels.run(rows, len(after), device)
    wt_kernels.report("피처 복원 및 울기 후속 타패 계산")
    for i, (h, m, seat, wind, fixed, simple, chi, opened, double) in enumerate(jobs):
        cache.extra[h, m, seat, wind] = er.decode(h, m, extra[i])
        if i >= len(after):
            continue
        valuable = tuple(sorted({27 + seat, 27 + wind, 31, 32, 33}))
        vals = results[i].tolist()
        costs = [v >> 34 for v in vals]
        paths = tuple(
            prospects.Route(d - 1, v & ((1 << 34) - 1))
            if d < 99
            else prospects.Route(-1, 0)
            for v, d in zip(vals[:13], costs[:13], strict=True)
        )
        cache.shape[h] = paths[:2]
        cache.routes[h, fixed, valuable, chi, simple] = paths[2:]
        suit = []
        for g in range(3):
            ids = (7 + 2 * g, 8 + 2 * g, 13 + 3 * g, 14 + 3 * g, 15 + 3 * g)
            for j, han in zip(
                ids, (3 - opened, 6 - opened, 5, 8, 4 - opened), strict=True
            ):
                suit.extend((costs[j] - 1, han) if costs[j] < 99 else (0, 0))
        cache.suits[h, fixed, valuable, opened] = tuple(suit)
        if costs[1] <= 2:
            cache.switches[h] = draws[i, :, :34]
            cache.scores[h, m, seat, wind, simple, double] = draws[i]
            if costs[1] == 2:
                calls = draws[i, :, 34]
                cache.calls[h, paths[1].improving] = tuple(
                    sum(1 << int(f) for f in np.flatnonzero(calls == k)) for k in (1, 2)
                )
    return cache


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
def encode_batch(model, observations):
    device, check = _backend.get()
    wu = getattr(model, "decision_tokens", False)
    if not device and not wu:
        return [model.encode(o) for o in observations]
    if not getattr(model, "draw_recovery", False):
        raise ValueError("WT feature kernel needs a draw recovery policy")
    observations = list(observations)
    active = _active.set(_prepare(observations, device) if device else None)
    checks = []
    try:
        if wu:
            from .call_preview import resolve

            def encode(obs, cuts):
                row = model.encode(obs, followups=cuts)
                if check:
                    checks.append((obs, cuts, row))
                return row

            batch = resolve(model, observations, encode)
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
