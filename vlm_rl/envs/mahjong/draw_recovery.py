"""One more own draw, with all 34 faces. No simulated policy or hidden wall."""

import numpy as np

from . import extra_routes as er
from . import prospects
from .constants import YAKUS
from .shape import _available
from .wt_batch import prepared

SANANKOU = YAKUS.index("sanankou")

# Regular discard tokens already have all 11 basic widths. Only fill their
# row counterparts for calls and passes, which have no such discard token.
BASIC = 2 * len(prospects.GOALS)
ROUTES = BASIC + 2 * len(er.FAMILIES)
CHECKED, WIDER, WIDTH, CHECKED_OPEN, RON, TSUMO = range(ROUTES, ROUTES + 6)
FIELDS = ROUTES + 6


# A 34x4 int16 table in replay. Two bit sets, a width gain, and five flags.
FACE_FIELDS = len(prospects.GOALS) + len(er.FAMILIES) + 6


def _face_parts(codes):
    import torch

    def bits(col, n):
        # Keep the shifts at the storage width. A default int64 arange
        # widens every bit for every candidate and all 34 possible draws.
        shifts = torch.arange(n, device=codes.device, dtype=codes.dtype)
        return (codes[..., col, None] >> shifts) & 1

    return (
        bits(0, len(prospects.GOALS)),
        bits(1, len(er.FAMILIES)),
        (codes[..., 2:3] & 127) / 32,
        bits(3, 5),
    )


def unpack(codes, dtype):
    import torch

    return torch.cat(_face_parts(codes), -1).to(dtype)


def draw_features(plans, mass):
    """Expand the four packed fields into the DrawEncoder input in one pass."""
    import torch

    if (
        plans.is_cuda
        and len(prospects.GOALS) == 11
        and len(er.FAMILIES) == 9
        and RINSHAN == 64
    ):
        from . import wu_fast

        features = wu_fast.expand_draws(plans, mass)
        if features is not None:
            return features

    replacement = (plans[..., 3] & RINSHAN) != 0
    # Replacement draws reuse the same shorts for scores. Clear their four
    # source fields before expanding, instead of masking 26 float features.
    ordinary = plans.masked_fill(replacement[..., None], 0)
    wins = plans[..., 2].clamp_min(1)
    conditional = torch.stack(
        (
            replacement,
            plans[..., 2] > 0,
            plans[..., 0] / wins / 13,
            plans[..., 1] / wins / 80,
        ),
        -1,
    )
    return torch.cat(
        (
            *_face_parts(ordinary),
            (plans[..., 3:4] & 32) != 0,
            mass[..., None],
            conditional * replacement[..., None],
        ),
        -1,
    )


def progress(hand, packed, winds, left, useful, faces=None):
    """Independent structural goals. A single later discard may not suit them all."""
    m = er.routes(hand, packed, *winds)
    closer = (m[:34] >= 0) & (m[:34] < m[34]) & (m[34] > 0)
    if faces is not None:
        faces[:, 1] = (closer & (left[:, None] > 0)) @ (
            1 << np.arange(len(er.FAMILIES))
        )
    also = ((useful >> np.arange(34, dtype=np.int64)) & 1).astype(bool)
    return np.stack((left @ (closer & ~also[:, None]), left @ (closer & also[:, None])))


def normalized(packed, unseen):
    """Mass over unseen copies. Mean extra width conditional on an improvement."""
    import torch

    total = unseen[..., None].clamp_min(1)
    return torch.cat(
        (
            packed[..., :ROUTES] / total,
            packed[..., CHECKED : CHECKED + 1],
            packed[..., WIDER : WIDER + 1] / total,
            (packed[..., WIDTH] / packed[..., WIDER].clamp_min(1) / 32).unsqueeze(-1),
            packed[..., CHECKED_OPEN : CHECKED_OPEN + 1],
            packed[..., RON:] / total,
        ),
        -1,
    )


def price_features(plans, state):
    """Gross prices in 8,000 units and shares of unseen copies improving each.

    Use the public denominator even for the Critic. Its private stock already
    controls the prior in DrawEncoder. Suit ordering matches the plans here.
    """
    import torch

    x, y, z, flags = plans.unbind(-1)
    ron = ((x >> 11) & 31) | (((y >> 9) & 127) << 5) | ((z & 384) << 5)
    tsumo = ((z >> 9) & 127) | (((flags >> 9) & 127) << 7)
    codes = torch.stack((ron, tsumo), -1)
    codes = codes.masked_fill((flags & RINSHAN)[..., None] != 0, 0)
    sums = (codes & 2047).float()
    sums = torch.where(sums > 1920, (sums - 1920) * 160, sums)
    left = (4 - 4 * state[:, None, 54:88, None].float()).clamp(0, 4)
    values = sums / (80 * left.clamp_min(1))
    gains = (codes >> 11).sum(-2, keepdim=True, dtype=torch.float32)
    fraction = gains / left.sum(-2, keepdim=True).clamp_min(1)
    return values, fraction


def price_plan(plan, obs, hand, melds, thrown, seen, visible, shanten, useful):
    """Scalar fallback for incomplete imports and the native reference check."""
    import ctypes

    from . import wt_kernels
    from .constants import AKADORAS
    from .rules import rules_for
    from .scoring import Scoring
    from .yaku_distance import _counts

    if shanten > 1:
        return
    cards = set(hand)
    fixed = {t for _, tiles in melds for t in tiles}
    packed = er.pack_melds(melds)
    cut = next((t // 4 for t in thrown), -1)
    closed = all(k == "ankan" for k, _ in melds)
    h = np.array(
        (
            *_counts(cards),
            *_counts(fixed),
            (obs.seat - obs.dealer) % 4,
            obs.round_index // 4,
            closed or not (obs.game_type & 4),
            any(k == "chi" for k, _ in melds),
            len(cards),
            len(packed),
            *packed,
            *([65535] * (4 - len(packed))),
            rules_for(obs.rules).double_yakuman,
            *visible,
            0,
            cut,
        ),
        np.int32,
    )
    reds = set() if obs.game_type & 2 else set(AKADORAS)
    dora = np.bincount(
        [Scoring.compute_dora_tile_type(t) for t in obs.indicators], minlength=34
    )
    held = cards | fixed
    only = sum(1 << (t // 36) for t in reds & cards if h[t // 4] == 1)
    bonus = np.array(
        (
            *dora,
            sum(dora[t // 4] for t in held) + len(held & reds),
            sum(1 << (t // 36) for t in reds - seen),
            only,
        ),
        np.int32,
    )
    status = ((shanten + 1) << 34) | int(useful)
    river = sum(1 << f for f in {t // 4 for t in obs.seats[obs.seat].discards})
    fn = wt_kernels._module().wu_draw_single
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ctypes.c_uint64, ctypes.c_uint64, ptr]
    fn.restype = None
    fn(h.ctypes.data, bonus.ctypes.data, status, river, plan.ctypes.data)


class Recovery:
    """Short-lived caches shared by actions at one observed decision."""

    def __init__(self, obs, seen, visible):
        self.obs = obs
        self.visible = visible
        self.left = np.asarray([4 - n for n in visible], np.int16)
        self.live = sum(1 << i for i, n in enumerate(visible) if n < 4)
        self.pool = [
            tuple(t for t in range(4 * f, 4 * f + 4) if t not in seen)
            for f in range(34)
        ]
        self.winds = (obs.seat - obs.dealer) % 4, obs.round_index // 4
        self.river = {t // 4 for t in obs.seats[obs.seat].discards}
        self.legal = {}
        self.boards = {}

    def allows(self, packed, melds, hand, draw, cut, wait):
        # Regular yaku only. The identity of a red five changes value but
        # cannot create a yaku. Reuse identical results across discard orders.
        from .yaku_distance import _preview

        cards = list(hand)
        cards.remove(next(t for t in cards if t // 4 == cut))
        cards.append(self.pool[draw][0])
        tile = self.pool[wait][int(wait == draw)]
        key = packed, tuple(sorted(cards)), tile
        if key not in self.legal:
            if packed not in self.boards:
                self.boards[packed] = _preview(self.obs, melds, False)
            board = self.boards[packed]
            seat = self.obs.seat
            board.players[seat].hand = [*cards, tile]
            # Only open hands with normal wins enter this branch. No special
            # last-tile or kan win. Completing a triplet by ron can lose
            # sanankou. Recheck that case, and apply furiten separately below.
            value, *_, kinds = board.compute_best_agari(seat, tile, "tsumo")
            ron = value > 0
            if ron and SANANKOU in kinds:
                ron = board.compute_best_agari(seat, tile, "ron")[0] > 0
            self.legal[key] = (ron, value > 0)
        return self.legal[key]

    def describe(
        self,
        hand,
        counts,
        melds,
        thrown,
        shanten,
        useful,
        check_open,
        basic=None,
        faces=None,
    ):
        out = np.zeros(FIELDS, np.int16)
        packed = er.pack_melds(melds)
        if faces is not None:
            faces[:, 3] = 1
        batch = prepared()
        if batch is not None:
            simple = all(m >> 13 == 0 for m in packed) or not (self.obs.game_type & 4)
            key = (
                counts,
                packed,
                *self.winds,
                simple,
                self.visible,
                sum(1 << f for f in self.river),
            )
            cut = next((t // 4 for t in thrown), -1)
            index = batch.tokens[key, cut]
            if basic is not None:
                widths = batch.widths[index]
                active = widths[:, 0] > 0
                out[: BASIC // 2] = (widths[:, 2] - widths[:, 3]) * active
                out[BASIC // 2 : BASIC] = widths[:, 3] * active
            out[BASIC:ROUTES] = batch.outcomes[index, 200:218]
            mode = (1 if thrown else 2) if check_open else 0
            changes = batch.changes[index, mode]
            out[CHECKED:] = changes[:6]
            if faces is not None:
                start = 0 if basic is not None else 1
                faces[:, start:2] = batch.faces[index, :, start:2]
                if shanten <= 1:
                    faces[:, 2:] = changes[6:].reshape(34, 2)
            return out
        if basic is not None:
            for i, path in enumerate(prospects.routes(counts, **basic)):
                if path.shanten > 0:
                    mask = path.improving
                    if faces is not None:
                        remaining = mask & self.live
                        while remaining:
                            bit = remaining & -remaining
                            remaining -= bit
                            faces[bit.bit_length() - 1, 0] |= 1 << i
                    out[i] = _available(mask & ~useful, self.visible)[1]
                    out[i + len(prospects.GOALS)] = _available(
                        mask & useful, self.visible
                    )[1]
        out[BASIC:ROUTES] = progress(
            counts, packed, self.winds, self.left, useful, faces
        ).ravel()
        if shanten > 1:
            return out
        out[CHECKED] = 1
        out[CHECKED_OPEN] = check_open
        # For a ready hand measure switches, not winning draws. If none of
        # the current waits can win, even that structural wait can be kept.
        draws = self.live
        if shanten:
            draws &= useful
        elif not check_open:
            draws &= ~useful
        masks = er.switch_waits(counts, draws)
        river = sum(1 << f for f in self.river.union(t // 4 for t in thrown))
        base = (
            0
            if shanten
            else sum(int(n) for i, n in enumerate(self.left) if useful >> i & 1)
        )
        best = {}
        ron, tsumo = set(), set()
        for d, c in zip(*masks.nonzero()):
            d, c = int(d), int(c)
            wait_mask = int(masks[d, c])
            bits = wait_mask & self.live
            can_ron = (
                check_open and d not in ron and not (wait_mask & (river | (1 << c)))
            )
            width = 0
            while bits:
                bit = bits & -bits
                bits -= bit
                f = bit.bit_length() - 1
                copies = int(self.left[f]) - (d == f)
                if not copies:
                    continue
                width += copies
                if check_open and (can_ron or d not in tsumo):
                    paid, drawn = self.allows(packed, melds, hand, d, c, f)
                    if can_ron and paid:
                        ron.add(d)
                        can_ron = False
                    if drawn:
                        tsumo.add(d)
            if faces is not None and not shanten and width and wait_mask != useful:
                # Structural wait change, with a separate discard-furiten check.
                # Neither flag promises a yaku or an actual winning draw.
                faces[d, 3] |= 128
                if not (wait_mask & (river | (1 << c))):
                    faces[d, 3] |= 256
            best[d] = max(best.get(d, 0), width)
        if faces is not None:
            faces[:, 3] |= 2 | (4 if check_open else 0)
            for d in ron:
                faces[d, 3] |= 8
            for d in tsumo:
                faces[d, 3] |= 16
        for d, width in best.items():
            if width > base:
                if faces is not None:
                    faces[d, 2] = width - base
                out[WIDER] += self.left[d]
                out[WIDTH] += self.left[d] * (width - base)
        out[RON] = sum(int(self.left[d]) for d in ron)
        out[TSUMO] = sum(int(self.left[d]) for d in tsumo)
        return out


# WU-only tagged alternative layout. Columns 0..2 hold total han, points
# (hundreds), and number of unseen winning copies of the replacement face.
RINSHAN = 64


def replacement(useful, quotes):
    from . import yaku_distance as yd

    plan = np.zeros((34, 4), np.int16)
    plan[:, 3] = RINSHAN | 1 | (((useful >> np.arange(34)) & 1) * 32)
    for row in quotes:
        f = (row[yd.WAIT] - 1) % 34
        n = row[yd.UNSEEN]
        plan[f, :3] += (n * row[yd.HAN], n * row[yd.POINTS], n)
    return plan
