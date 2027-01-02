"""Structural waits by face and by the waiting player's own river.

Codes are 15 binary flags in one int16. The first four rows of an observation
are public river facts in relative order. Remaining rows describe only our
own legal options. Never put a concealed opponent label into this matrix.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import wu_fast
from . import yaku_distance as yd
from .constants import PAD_HAND
from .hands import waits
from .scoring import Scoring
from .shape import distance

FACES = 34
# First five match Scoring.compute_machi_types. Special hands are separate.
SHAPES = ("ryanmen", "shanpon", "penchan", "kanchan", "tanki", "chiitoitsu", "kokushi")
POSITIONS = (
    "river",
    "full_suji",
    "half_suji",
    "no_suji",
    "honor",
    "riichi_suji",
    "adjacent",
    "two_away",
)
S = len(SHAPES)
TANKI = SHAPES.index("tanki")
CHIITOITSU = SHAPES.index("chiitoitsu")
P = len(POSITIONS)
WIDTH = S + P
CURRENT_FIELDS = 3 + WIDTH  # valid reference, structural/live improvement, exact wait
CHANGE_FIELDS = 3  # same shanten with a reference, change in kinds, change in copies
_SCORING = Scoring()


@lru_cache(maxsize=32768)
def shape_code(counts, face):
    """Union over all legal decompositions, not just the highest-scoring one."""
    complete = np.asarray(counts, dtype=np.int32).copy()
    complete[face] += 1
    code = 0
    for division in _SCORING.acquire_agaris_from_keep_nums(complete):
        pairs = len(division[0])
        if pairs == 7:
            # Seven pairs always completes a pair on a singleton. Other
            # decompositions may simultaneously accept it as a sequence.
            code |= (1 << CHIITOITSU) | (1 << TANKI)
        elif pairs == 13:
            code |= 1 << SHAPES.index("kokushi")
        else:
            types, _ = _SCORING.compute_machi_types(0, 4 * face, division)
            for kind in types:
                code |= 1 << kind
    return code


@lru_cache(maxsize=16384)
def river_codes(river, declaration=-1):
    """Furiten evidence and suji can coexist. Suji never masks a ron."""
    result = []
    for face in range(FACES):
        code = int(face in river)
        if face >= 27:
            code |= 1 << 4
        else:
            rank = face % 9
            below = rank >= 3 and face - 3 in river
            above = rank <= 5 and face + 3 in river
            if (rank < 3 or below) and (rank > 5 or above):
                code |= 1 << 1
            elif below or above:
                code |= 1 << 2
            else:
                code |= 1 << 3
            if declaration // 9 == face // 9 and abs(declaration - face) == 3:
                code |= 1 << 5
            for gap in (1, 2):
                if (rank >= gap and face - gap in river) or (
                    rank + gap < 9 and face + gap in river
                ):
                    code |= 1 << (5 + gap)
        result.append(code << S)
    return tuple(result)


def encode(obs, outcomes, faces, *, freeze=False, followups=None):
    """Exact post-action waits only when the outcome needs no further choice."""
    codes = np.zeros((4 + len(obs.choices), FACES), dtype=np.int16)
    for offset in range(4):
        seat = obs.seats[(obs.seat + offset) % 4]
        river = frozenset(t // 4 for t in seat.discards)
        declaration = next(
            (
                t // 4
                for t, flag in zip(seat.discards, seat.reach_discards, strict=True)
                if flag
            ),
            -1,
        )
        # Freeze only the wait relation. All subsequent discards remain
        # visible for exact safety, hand counts and the public history.
        if freeze and declaration >= 0:
            stop = seat.reach_discards.index(True) + 1
            river = frozenset(t // 4 for t in seat.discards[:stop])
        codes[offset] = river_codes(river, declaration)
        if offset == 0:
            mine, declared = river, declaration
    # Multiple ron/tsumo price quotes can belong to the same action.
    ready = (outcomes[:, yd.IMMEDIATE : yd.WAIT_END] & 1).any(1)
    seen = set()
    for row in outcomes[ready]:
        i = int(row[yd.PARENT]) - 1
        if i in seen:
            continue
        seen.add(i)
        action = obs.choices[i]
        cut = followups.get(i) if followups else None
        hand = (
            [t for t in obs.hand if t not in action.tiles and t != cut]
            if cut is not None
            else next(yd._continuations(obs, action, faces))
        )
        counts = yd._counts(hand)
        position = codes[0]
        if action.kind in ("discard", "riichi") and not (freeze and declared >= 0):
            face = action.tiles[0] // 4
            position = river_codes(
                mine | {face}, face if action.kind == "riichi" else declared
            )
        if cut is not None and not (freeze and declared >= 0):
            position = river_codes(mine | {cut // 4}, declared)
        for f in np.flatnonzero(row[yd.IMMEDIATE : yd.WAIT_END] & 1):
            codes[4 + i, f] = shape_code(counts, int(f)) | int(position[f])
    return codes


def unpack(codes, dtype):
    bits = torch.arange(WIDTH, device=codes.device)
    # Earlier replay files stored seven pairs alone. Keep their layout.
    codes = codes | (((codes >> CHIITOITSU) & 1) << TANKI)
    return ((codes[..., None].long() >> bits) & 1).to(dtype)


@lru_cache(maxsize=32768)
def standing_hand(counts):
    """Structural facts about a single concealed hand, independent of the river."""
    shanten, mask = distance(counts)
    useful = tuple((mask >> i) & 1 for i in range(FACES))
    shapes = [0] * FACES
    if shanten == 0:
        for face in waits(counts):
            shapes[face] = shape_code(counts, face)
    return shanten, useful, tuple(shapes)


def current_codes(obs):
    """One pre-draw hand per decision. Never union incompatible discards.

    The input counts exclude incoming call/ron markers. After chi/pon we
    have a mandatory discard and no drawn tile, hence no standing reference.
    """
    counts = (obs.state[20:54] * 4).round().astype(int)
    hand = obs.tokens[:PAD_HAND]
    for face in hand[hand[:, 7] == 1, 1]:
        counts[(int(face) - 1) % FACES] -= 1
    result = np.zeros((3, FACES), dtype=np.int16)
    if counts.sum() % 3 != 1:
        result[0] = -1
        return result
    s, useful, shapes = standing_hand(tuple(counts.tolist()))
    result[0] = s
    result[1] = useful
    result[2] = shapes
    result[2] |= np.where(result[2] != 0, obs.wait_codes[0], 0)
    return result


def current_batch(batch, tokens, choices, host_rows, rows):
    values = standing_inputs(batch, tokens, choices, host_rows)
    return standing_table(
        rows, *(torch.as_tensor(a, device=rows.device) for a in values)
    )


def standing_inputs(batch, tokens, choices, host_rows):
    """Reuse the exact standing shape when a discard returns to it.

    Only discarding the actual draw, or passing a reaction without a
    subsequent cut, is equivalent to the pre-draw hand. Use the original
    decomposition for tenpai, unresolved decisions and legacy records.
    """
    n = len(batch)
    lanes = np.arange(n)
    drawn = tokens[:, :PAD_HAND, 7] == 1
    kinds = choices[:, :, 0]
    equivalent = np.where(
        drawn.any(1, keepdims=True),
        (kinds == 1) & (choices[:, :, 2] == drawn.argmax(1)[:, None] + 1),
        kinds == 2,
    )
    parents = host_rows[:, :, yd.PARENT]
    match = (parents == equivalent.argmax(1)[:, None] + 1) & equivalent.any(
        1, keepdims=True
    )
    match &= host_rows[:, :, yd.FOLLOWUP] == 0
    match &= host_rows[:, :, yd.KNOWN] == 1
    match &= host_rows[:, :, yd.SHANTEN] > 0
    use = match.any(1)
    # Determine the small fallback set on the host, with no device sync.
    fallback = np.zeros((n, 3, FACES), np.int16)
    for i in np.flatnonzero(~use):
        fallback[i] = current_codes(batch[i])
    return fallback, lanes * host_rows.shape[1] + match.argmax(1), use


def standing_table(rows, result, indices, use):
    n = rows.shape[0]
    ref = rows.flatten(0, 1).index_select(0, indices)
    faces = torch.arange(FACES, device=rows.device)
    return torch.where(
        use[:, None, None],
        torch.stack(
            (
                ref[:, yd.SHANTEN, None].expand(-1, FACES),
                (ref[:, yd.EXTENDED_END + faces // 12] >> (faces % 12)) & 1,
                ref.new_zeros((n, FACES)),
            ),
            1,
        ).short(),
        result,
    )


@torch.no_grad()
def current_and_change(reference, state, rows):
    """Same visible pool on both sides. A drawn tile is already visible."""
    shanten, useful, shapes = reference.unbind(1)
    known = shanten >= 0
    copies = (4 - 4 * state[:, 54:88]).round() * useful
    live = copies > 0
    fields = torch.cat(
        (torch.stack((known, useful.bool(), live), -1), unpack(shapes, state.dtype)), -1
    )
    before = torch.stack((live.sum(-1), copies.sum(-1)), -1)
    after = rows[..., yd.IMPROVING : yd.IMPROVING + 2]
    same = (
        known[:, :1]
        & (rows[..., yd.KNOWN] > 0)
        & (rows[..., yd.SHANTEN] == shanten[:, :1])
    )
    change = (after - before[:, None]) / wu_fast.constant(state, (10, 32))
    return fields, torch.cat((same[..., None], change * same[..., None]), -1)


@torch.no_grad()
def compact_prospects(logits, readiness, codes, active):
    """Each flag means 'at least one wait of this kind' at first tenpai."""
    future = logits.sigmoid()
    future[..., TANKI] = torch.maximum(future[..., TANKI], future[..., CHIITOITSU])
    value = torch.where(
        (codes != 0)[..., None],
        unpack(codes, logits.dtype),
        future * readiness[..., None],
    )
    return value.masked_fill(~active[..., None], 0)


def shape_probabilities(logits):
    """Multi-label probabilities with impossible face/shape pairs removed."""
    face = torch.arange(FACES, device=logits.device)
    rank = face % 9
    suited = face < 27
    result = logits.sigmoid()
    # Inclusive labels imply P(tanki) >= P(chiitoitsu). Adding these two
    # probabilities would double-count the intersection.
    result = result.clone()
    result[..., TANKI] = torch.maximum(
        logits[..., TANKI], logits[..., CHIITOITSU]
    ).sigmoid()
    result[..., 0] *= suited
    result[..., 2] *= suited & ((rank == 2) | (rank == 6))
    result[..., 3] *= suited & (rank > 0) & (rank < 8)
    result[..., 6] *= ~suited | (rank == 0) | (rank == 8)
    return result


class SeatPrediction(NamedTuple):
    # Self is public-only, the three rivals also see evidence from our hand.
    shape_logits: torch.Tensor  # [B,4,34,S] given a structural wait on the face
    position_logits: torch.Tensor  # [B,4,P] any such wait, given tenpai
    joint: torch.Tensor  # [B,4,34,S+P] detached marginal evidence
    positions: torch.Tensor  # [B,4,P] detached presence probabilities
    river_codes: torch.Tensor
    local_ready_wait: torch.Tensor | None = None
    local_counts: torch.Tensor | None = None
    whole_logits: torch.Tensor | None = None
    later_calls: torch.Tensor | None = None
    ron_prices: torch.Tensor | None = None
    ron_codes: torch.Tensor | None = None
    response_logits: torch.Tensor | None = None
    matchups: torch.Tensor | None = None
    matchup_logits: torch.Tensor | None = None
    call_ids: torch.Tensor | None = None
    interaction: torch.Tensor | None = None
    dora: torch.Tensor | None = None

    def tiles(self, ids):
        by_face = self.joint.transpose(1, 2).flatten(2)
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        return by_face[batch, (ids - 1) % FACES].masked_fill((ids == 0)[..., None], 0)


class SeatHead(nn.Module):
    """Use the existing per-seat face queries. No extra attention pass."""

    def __init__(self, dim, *, whole=False):
        super().__init__()
        self.shape = nn.Linear(dim + P, S)
        self.position = nn.Linear(dim + P, P)
        self.count_weight = None
        self.whole = nn.Linear(dim, S) if whole else None
        self.later = nn.Linear(dim, 1) if whole else None

    def forward(self, queries, ready_wait, codes, *, summary=None):
        flags = unpack(codes, queries.dtype)[..., S:]
        shapes = self.shape(torch.cat((queries, flags), -1))
        ready = ready_wait[..., :1].sigmoid()
        waits = ready_wait[..., 1:].sigmoid()
        # A multi-sided wait can hit the same category more than once.
        mass = (waits[..., None] * flags).sum(-2)
        if summary is None:
            summary = queries.mean(-2)
        position = self.position(torch.cat((summary, mass.log1p()), -1))
        if self.count_weight is not None:
            # Number of distinct faces satisfying each river relation. A
            # frequency feature, never a safety mask or a hidden wait label.
            position = position + flags.sum(-2).log1p() * self.count_weight
        with torch.no_grad():
            joint = (ready * waits)[..., None] * torch.cat(
                (shape_probabilities(shapes), flags), -1
            )
            present = ready * position.sigmoid() * flags.any(-2)
        result = SeatPrediction(shapes, position, joint, present, codes)
        if self.whole is not None:
            result = result._replace(
                whole_logits=self.whole(summary),
                later_calls=self.later(queries[:, 1:]).squeeze(-1),
            )
        return result


def seat_targets(prediction, targets, count_start):
    """Decode existing privileged counts only here. Replay keeps its old labels."""
    rows = np.asarray(targets)[:, [3, 0, 1, 2]]
    bits = np.zeros(rows.shape[:2] + (FACES,), dtype=np.int16)
    for b, seat in np.argwhere(rows[..., 0] == 1):
        row = rows[b, seat]
        counts = tuple(row[count_start : count_start + FACES].tolist())
        for f in np.flatnonzero(row[1 : 1 + FACES] == 1):
            bits[b, seat, f] = shape_code(counts, int(f))
    logits = prediction.shape_logits
    target = torch.as_tensor(bits, device=logits.device)
    mask = target != 0
    if prediction.whole_logits is not None:
        # Hidden stages are supervision only. Do not keep adding examples
        # of the same wait as post-tenpai tsumogiri accumulate.
        from .turn_forecast import HORIZON, STAGES

        stage = rows[..., count_start + FACES + HORIZON]
        onset = np.isin(
            stage, [STAGES.index(s) for s in ("first", "regained", "changed", "riichi")]
        )
        mask = mask & torch.as_tensor(onset, device=logits.device)[..., None]
    truth = unpack(
        (target | prediction.river_codes).masked_fill(~mask, 0), logits.dtype
    )
    return truth, mask


def wait_onset(stage):
    """First or regained tenpai, changed waits, or riichi declaration."""
    return (stage == 1) | (stage == 7) | (stage == 3) | (stage == 4)


def seat_losses(prediction, targets, count_start, weights=None, *, linked=None):
    logits = prediction.shape_logits
    if linked is None:
        truth, mask = seat_targets(prediction, targets, count_start)
    else:
        codes = linked[:, 824:960].reshape(-1, 4, 34)
        mask = codes != 0
        if prediction.whole_logits is not None:
            stage = linked[:, :820].reshape(-1, 4, 205)[:, :, 100].roll(1, dims=1)
            mask = mask & wait_onset(stage)[..., None]
        truth = unpack(
            (codes | prediction.river_codes).masked_fill(~mask, 0), logits.dtype
        )
    w = (
        logits.new_ones((len(logits), 1))
        if weights is None
        else logits.new_tensor(weights)[:, None]
    )

    def loss(raw, y, keep):
        per = F.binary_cross_entropy_with_logits(raw, y, reduction="none").mean(-1)
        weight = keep * w.view(len(w), *([1] * (keep.ndim - 1)))
        return (per * weight).sum() / weight.sum().clamp_min(1e-8)

    parts = {
        "wait_shape": loss(logits, truth[..., :S], mask),
        "wait_position": loss(
            prediction.position_logits, truth[..., S:].amax(-2), mask.any(-1)
        ),
    }

    if prediction.whole_logits is not None:
        parts["wait_whole"] = loss(
            prediction.whole_logits, truth[..., :S].amax(-2), mask.any(-1)
        )
    return parts


def prospects(raw, waits, codes, active):
    """Use exact facts for immediate waits, conditional forecasts for future ones."""
    with torch.no_grad():
        exact = unpack(codes, raw.dtype)
        # A future river can add neighbors, but an honor never has a suji.
        # For a suited tile only one of full, half and no suji can hold.
        face = torch.arange(FACES, device=raw.device)
        suited = face < 27
        middle = suited & (face % 9 >= 3) & (face % 9 <= 5)
        position = raw[..., S:].sigmoid()
        position[..., 1:4] *= suited[:, None]
        position[..., 2] *= middle
        position[..., 1:4] /= position[..., 1:4].sum(-1, keepdim=True).clamp_min(1e-8)
        position[..., 4] = ~suited
        position[..., 5:] *= suited[:, None]
        conditional = torch.cat((shape_probabilities(raw[..., :S]), position), -1)
        future = conditional * waits[..., None]
        result = torch.where(codes.any(-1)[..., None, None], exact, future)
        return result.masked_fill(~active[..., None, None], 0)
