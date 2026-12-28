"""Public predictions for WU discards and sets, in observer-relative order."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import discard_calls, wu_fast
from .constants import PAD_HAND, YAKUS
from .response_decoder import GROUP, OFFSET

# First five bits select hand_forecast.SINGLE_GOALS. The last four distinguish
# the small and big forms of each honor family (see native/wu_link.hpp).
MELD_GOALS = (0, 1, 2, 5, 6)
HONORS = ("shousangen", "daisangen", "shousuushi", "daisuushi")
PATTERNS = ("sanshoku_doujun", "sanshoku_doukou", "ittsu")
FAMILIES = HONORS + PATTERNS
RIVER_FIELDS = 4 * 3  # valid, publicly safe, marginal threatening wait
MELD_FIELDS = len(MELD_GOALS) + len(FAMILIES)
LATER_FIELDS = 3 * 2  # per rival, possible and P(called | we discard this face later)
FACES, SEATS, SLOTS = 34, 4, 4
LABELS = slice(1200, 1204)


def _pattern(names, win, board):
    if not names.intersection(("ittsu", "sanshoku doujun", "sanshoku doukou")):
        return 0
    if board is None:
        return 31
    player = board.players[win["seat"]]
    counts = [0] * FACES
    for tile in (*win["concealed"], win["tiles"][0]):
        counts[tile // 4] += 1
    for sets in (
        player.chis,
        player.pons,
        player.ankans,
        player.daiminkans,
        player.chakans,
    ):
        for group in sets:
            for tile in group:
                counts[tile // 4] += 1
    if "ittsu" in names:
        return next((17 + i for i in range(3) if all(counts[9 * i : 9 * i + 9])), 31)
    if "sanshoku doujun" in names:
        return next(
            (
                1 + i
                for i in range(7)
                if all(counts[s + i + j] for s in (0, 9, 18) for j in range(3))
            ),
            31,
        )
    return next((8 + i for i in range(9) if min(counts[i:27:9]) >= 3), 31)


def settled(win, goals, board=None):
    """A zero belongs to a winner with none of these yaku. -1 means unknown."""
    if win is None:
        return -1
    names = {YAKUS[k] for k, _ in win["yaku"]}
    bits = [goals[i] for i in MELD_GOALS] + [name in names for name in HONORS]
    return sum(int(flag) << i for i, flag in enumerate(bits)) | (
        _pattern(names, win, board) << 9
    )


def configure(policy, training):
    """Apply only on collectors and learners. Not checkpoint data or arena inputs."""
    if training is not None:
        # Keep a stable address across CUDA graph replays of new snapshots.
        policy.event_seed.fill_(int(training[-1]))
    policy.event_training = training


@torch.no_grad()
def scales(policy, state, events):
    """Same choice in rollout, PRISM and shuffled PPO, independent of padding.

    Each block of four wall draws uses only public information common to the
    paired branches and a salt from this frozen collection. One rival, one
    group. A replayed row never samples new randomness or reads a hidden tile.
    """
    if policy.event_training is None:
        return None, None, None, None
    mask, noise, shuffle, _ = policy.event_training
    round_id = (state[:, 16] * 12).round().long()
    block = (state[:, 19] * 70).round().long() // 4
    key = ((events[:, 0, 1].long() * 16 + round_id) * 32 + block) ^ (
        policy.event_seed * 2654435761
    )
    key = key & 0xFFFFFFFF
    for _ in range(2):
        key = (((key >> 16) ^ key) * 0x45D9F3B) & 0xFFFFFFFF
    key = (key >> 16) ^ key
    draw = key & 65535
    shift = torch.where(key & (1 << 16) != 0, 2.0, 0.5)
    factor = torch.where(
        draw < round(mask * 65536),
        0.0,
        torch.where(draw < round((mask + noise) * 65536), shift, 1.0),
    )
    rival = 1 + (key >> 20) % 3
    seat = torch.arange(SEATS, device=state.device)
    selected = seat == rival[:, None]
    factor = torch.where(selected, factor[:, None], 1.0)[..., None]
    swap = None
    if shuffle:
        attempt = (draw >= round((mask + noise) * 65536)) & (
            draw < round((mask + noise + shuffle) * 65536)
        )
        swap = (selected & attempt[:, None])[..., None]
    # Reserve a quarter of the calibration trials for calls. A zero call
    # vector would look like certainty of passing, so don't mask it.
    calls = (((key >> 18) & 3) == 0)[:, None, None] & (factor > 0)
    call_scale = factor.masked_fill(~calls, 1.0) if noise else None
    factor = factor.masked_fill(calls, 1.0)
    if policy.opponents.meld_yaku is None:
        return factor, None, swap, call_scale
    if policy.opponents.river_risk is None:
        return None, factor, None, call_scale
    river = ((key >> 17) & 1).bool()[:, None, None]
    return (
        factor.masked_fill(~river, 1.0),
        factor.masked_fill(river, 1.0),
        swap,
        call_scale,
    )


def adjust(prob, factor):
    """Change odds without changing impossible outcomes. Zero means absent."""
    if factor is None:
        return prob
    return prob * factor / (1 + prob * (factor - 1)).clamp_min(1e-7)


@torch.no_grad()
def actor_ready(logits, state, factor):
    """Mild calibration errors only. A missing reading mustn't imply noten."""
    clean = logits.detach().sigmoid()
    if factor is None:
        return clean
    scale = factor[:, 1:]
    # Preserve declarations, masks and near-certain predictions. Keep the
    # altered present and future time probabilities on the same simplex.
    eligible = (
        (state[:, 5:8, None] == 0) & (scale > 0) & (clean > 0.05) & (clean < 0.95)
    )
    delta = (adjust(clean, scale) - clean).clamp(-0.05, 0.05)
    return torch.where(eligible, clean + delta, clean)


@torch.no_grad()
def actor_calls(prob, scale):
    """Trade up to 5pp between one rival and no call on each discard.

    Keep the other two players unchanged, including their share of the
    joint categorical distribution. Preserve the chi/pon/kan proportions.
    """
    if scale is None:
        return prob
    by_seat = prob.float().unflatten(-1, (3, 3))
    mass = by_seat.sum(-1)
    none = (1 - mass.sum(-1, keepdim=True)).clamp_min(0)
    odds = scale[:, 1:, 0][:, None]
    # Reweight P(call | this seat calls or nobody calls). Expressing it
    # as a delta makes inactive rows bitwise identical, including zeros.
    delta = none * (odds - 1) / (mass * odds + none).clamp_min(1e-7)
    cap = 0.05 / mass.clamp_min(1e-7)
    ratio = 1 + delta.clamp(-cap, cap)
    return (by_seat * ratio[..., None]).flatten(-2).to(prob.dtype)


@torch.no_grad()
def later_call_fields(ids, predictions, later_logits, scale=None):
    """Read existing 34-face forecasts only for tiles in our concealed hand.

    A face can be offered several times. These three conditional marginals
    do not share the immediate call head's one-winner softmax. Its hard
    exclusions (riichi, exhausted copies, seat order, empty wall) do persist.
    """
    face = (ids[:, :PAD_HAND] - 1) % FACES
    logits = predictions[..., -discard_calls.SIZE :]
    allowed = logits.unflatten(-1, (PAD_HAND, -1)).isfinite().any(-1)
    allowed = allowed & (ids[:, None, :PAD_HAND] != 0)
    prob = later_logits.gather(2, face[:, None].expand(-1, 3, -1)).float().sigmoid()
    if scale is not None:
        prob = prob + (adjust(prob, scale[:, 1:]) - prob).clamp(-0.05, 0.05)
    evidence = torch.cat((allowed, prob.masked_fill(~allowed, 0)), 1).transpose(1, 2)
    return F.pad(evidence, (0, 0, 0, ids.size(1) - PAD_HAND))


@torch.no_grad()
def hand_evidence(raw, ready, call_scale):
    """Rebuild the Actor's per-discard evidence without touching Critic inputs."""
    base, calls = raw.split((15, 9), -1)
    if ready is not None:
        now, wait, ron, amount, loss = base.split(3, -1)
        new = ready.transpose(1, 2).expand_as(now)
        ratio = torch.where(now == new, 1.0, new / now.clamp_min(1e-7))
        base = torch.cat((new, wait * ratio, ron * ratio, amount, loss * ratio), -1)
    return base, actor_calls(calls, call_scale)


def neighbors(events, reader):
    """Seat-major 34-face keys for -2, -1, +1, +2. Missing keys use a sentinel."""
    role, code, seat = events[..., 0], events[..., 1], events[..., 5]
    throw = (role == reader.discard) | (role == reader.riichi)
    indices = wu_fast.columns(reader.indices, 0, 1, 3, 4)
    face = indices[(code - 1) % FACES]
    valid = throw[..., None] & (code[..., None] > 0) & (face < FACES)
    return (face + seat[..., None] * FACES).masked_fill(~valid, SEATS * FACES)


def _read(values, keys):
    flat = F.pad(values.flatten(1), (0, 1))
    return flat.gather(1, keys.flatten(1)).view_as(keys)


class RiverRisk(nn.Linear):
    """Each public discard contributes four corrections to the existing wait BCE."""

    def __init__(self, width):
        super().__init__(width, 4, bias=False)
        nn.init.zeros_(self.weight)

    def forward(self, encoded, events, reader):
        keys = neighbors(events, reader).flatten(1)
        evidence = F.linear(encoded, self.weight).float().flatten(1)
        # One prediction and one label per seat/face, even for overlapping windows.
        pooled = evidence.new_zeros(len(events), SEATS * FACES + 1)
        count = torch.zeros_like(pooled).scatter_add_(
            1, keys, torch.ones_like(evidence)
        )
        pooled.scatter_add_(1, keys, evidence)
        return (pooled[:, :-1] / count[:, :-1].clamp_min_(1)).view(-1, SEATS, FACES)


@torch.no_grad()
def shuffle_waits(risk, safe, seen, swap):
    # The same replacement for a face everywhere it appears. Pair ranks within
    # the same suit. Exclude honors, exhausted faces and public safety facts.
    indices = tuple(
        s + i for s in (0, 9, 18) for i in (1, 0, 3, 2, 4, 6, 5, 8, 7)
    ) + tuple(range(27, 34))
    other = wu_fast.columns(risk, *indices)
    valid = (~safe) & (seen[:, None] < 1)
    eligible = valid & wu_fast.columns(valid, *indices) & swap
    comparable = torch.maximum(risk, other) <= 2 * torch.minimum(risk, other)
    return torch.where(eligible & comparable, other, risk)


@torch.no_grad()
def river_fields(
    events, reader, public, rivals, safe, factor=None, swap=None, seen=None, ready=None
):
    keys = neighbors(events, reader)
    valid = keys < SEATS * FACES
    known = _read(safe, keys)
    # Our own river gets the shared public estimate, never the private hand.
    p = torch.cat((public[:, :1], rivals[..., : FACES + 1]), 1).sigmoid()
    # Evaluate readiness with the same layout as actor_ready, including in
    # clean evaluation. A sigmoid over the full 35 columns can round differently.
    if ready is None:
        ready = rivals[..., :1].sigmoid()
    now = torch.cat((p[:, :1, :1], ready), 1)
    risk = now * adjust(p[..., 1:], factor)
    if swap is not None:
        risk = shuffle_waits(risk, safe, seen, swap)
    risk = _read(risk, keys).masked_fill(known, 0)
    return torch.cat((valid, known, risk), -1)


def groups(events):
    # GROUP also marks the claimed discard. Only OFFSET marks actual set members.
    return events[..., GROUP].masked_fill(events[..., OFFSET] == 0, 0)


class MeldPrediction(NamedTuple):
    logits: torch.Tensor  # [batch, seat, set, ordinary goal], given a win
    allowed: torch.Tensor
    honors: torch.Tensor  # [batch, seat, dragon/wind, none/small/big]
    related: torch.Tensor  # [batch, seat, set, dragon/wind]

    pattern: (
        torch.Tensor
    )  # none, seven run starts, nine pung ranks, three straight suits
    routes: torch.Tensor  # eligible class per set and pattern family (0 = unrelated)

    def targets(self, codes):
        bits = torch.arange(9, device=codes.device)
        flags = (codes.long()[..., None] >> bits) & 1
        ordinary = flags[..., : len(MELD_GOALS)].unsqueeze(-2).expand_as(self.logits)
        valid = self.allowed & (codes >= 0)[..., None, None]
        small, big = flags[..., len(MELD_GOALS) :].unflatten(-1, (2, 2)).unbind(-1)
        family = (small + 2 * big).masked_fill(codes[..., None] < 0, -1)
        pattern = codes.long() >> 9
        return (
            ordinary.float().masked_fill(~valid, -1),
            family,
            pattern.masked_fill(pattern == 31, -1),
        )

    @torch.no_grad()
    def inputs(self, factor=None):
        ordinary = self.logits.sigmoid().masked_fill(~self.allowed, 0)
        h, p = self.honors, self.pattern
        if factor is not None:
            # Tilt all non-null outcomes together to keep each categorical
            # distribution normalized, including "none".
            shift = factor.clamp_min(1e-6).log()
            h = torch.cat((h[..., :1], h[..., 1:] + shift.unsqueeze(2)), -1)
            p = torch.cat((p[..., :1], p[..., 1:] + shift), -1)
            ordinary = adjust(ordinary, factor.unsqueeze(2))
        h, p = h.softmax(-1)[..., 1:], p.softmax(-1)
        if factor is not None:
            # A third fixed dragon set or a fourth wind set is public fact.
            forced = self.honors[..., :1] == -1e4
            h = h.masked_fill((factor == 0).unsqueeze(2) & ~forced, 0)
            p = p.masked_fill(factor == 0, 0)
        summary = torch.cat(
            (
                h.flatten(-2),
                p[..., 1:8].sum(-1, keepdim=True),
                p[..., 8:17].sum(-1, keepdim=True),
                p[..., 17:].sum(-1, keepdim=True),
            ),
            -1,
        )
        honor = h.unsqueeze(2) * self.related[..., None]
        patterns = p.gather(-1, self.routes.flatten(2)).view_as(self.routes)
        patterns = patterns.masked_fill(self.routes == 0, 0)
        members = torch.cat((ordinary, honor.flatten(-2), patterns), -1)
        return MeldInputs(summary, members)


class MeldInputs(NamedTuple):
    seats: torch.Tensor
    members: torch.Tensor

    def fields(self, events):
        p = self.members.flatten(1, 2)
        index = groups(events)[..., None].expand(-1, -1, MELD_FIELDS)
        return F.pad(p, (0, 0, 1, 0)).gather(1, index)


class MeldYaku(nn.Module):
    """One ordinary prediction per set, one honor-family outcome per player."""

    def __init__(self, width):
        super().__init__()
        self.member = nn.Linear(width, len(MELD_GOALS))
        self.family = nn.Linear(width, 6 + 20)

    def forward(
        self, encoded, public, events, state, possible, public_seen, *, reader=None
    ):
        slot = groups(events)
        # A pon and its added tile occupy one slot. Projection commutes with
        # averaging, so only five channels need to be pooled for each set.
        values = self.member(encoded).float()
        pooled = values.new_zeros(len(events), 1 + SEATS * SLOTS, len(MELD_GOALS))
        pooled.scatter_add_(1, slot[..., None].expand_as(values), values)
        face = (events[..., 1] - 1) % FACES
        wind = (state[:, 16:17] * 12).round().long() // 4
        seat_wind = (events[..., 5] - state[:, 8:12].argmax(1, keepdim=True)) % 4
        dragon = face >= 31
        winds = (face >= 27) & ~dragon
        value = dragon | (face == 27 + wind % 4) | (face == 27 + seat_wind)
        outside = (face >= 27) | (face % 9 == 0) | (face % 9 == 8)
        flags = torch.stack(
            (
                torch.ones_like(value),
                value,
                outside,
                dragon,
                winds,
                face,
                events[..., OFFSET] != 3,
            ),
            -1,
        )
        counts = slot.new_zeros((*pooled.shape[:2], flags.size(-1)))
        counts.scatter_add_(1, slot[..., None].expand_as(flags), flags.long())
        counts = counts[:, 1:].unflatten(1, (SEATS, SLOTS))
        size = counts[..., :1]
        logits = pooled[:, 1:].unflatten(1, (SEATS, SLOTS)) / size.clamp_min(1)
        allowed = wu_fast.columns(possible[..., 1:], *MELD_GOALS)
        allowed = allowed[:, :, None] & (size > 0)
        allowed[..., 0] &= ~counts[..., 2].any(-1, keepdim=True)
        allowed[..., 1] &= counts[..., 1] > 0

        # A winning hand has four sets. Only fixed groups constrain feasibility.
        # A second dragon pon supplies evidence, not another copy of the loss.
        related = counts[..., 3:5] > 0
        fixed = related.sum(2)
        others = (size > 0).sum(2) - fixed
        needed = wu_fast.constant(fixed, (3, 4))
        small = (fixed < needed) & (others <= 5 - needed)
        big = others <= 4 - needed
        # Count only unavailable copies outside this seat's own fixed groups.
        # One missing pair is allowed for the small form. Every other missing
        # honor requires three copies. Public counts never include the hand.
        honors = torch.arange(27, 34, device=slot.device)
        base_face = counts[..., 5] // size[..., 0].clamp_min(1)
        held = (base_face[..., None] == honors).any(2)
        blocked = public_seen[:, None, 27:].masked_fill(held, 0)
        if reader is not None:
            # During responses the newest discard can still complete a set
            # or a pair. Do not hard-mask that win before claims resolve.
            role = events[..., 0]
            latest = (events[..., 6] == 1) & (
                (role == reader.discard) | (role == reader.riichi)
            )
            offered = face.masked_fill(~latest, -1).amax(1)
            owner = events[..., 5].masked_fill(~latest, -1).amax(1)
            other = owner[:, None] != torch.arange(SEATS, device=slot.device)
            blocked = blocked - 0.25 * (
                other[..., None] & (offered[:, None, None] == honors)
            )

        def by_family(x):
            return torch.stack((x[..., 4:].sum(-1), x[..., :4].sum(-1)), -1)

        missing = by_family(blocked >= 0.5)
        small &= (missing <= 1) & (by_family(blocked >= 0.75) == 0)
        big &= missing == 0
        possible = torch.stack((fixed < needed, small, big), -1)
        honors, pattern = self.family(public).float().split((6, 20), -1)
        # Finite sentinel also keeps CE finite for ignored rows with a
        # placeholder class of "none" when a big form is already committed.
        honors = honors.unflatten(-1, (2, 3)).masked_fill(~possible, -1e4)

        # A run's mean face is its centre. Triplets and kans have a single face.
        chi = counts[..., 6] > 0
        base = base_face - chi.long()
        rank = base % 9
        suited = (base < 27) & (size[..., 0] > 0)
        routes = torch.stack(
            (
                (1 + rank) * chi,
                (8 + rank) * (~chi & suited),
                (17 + base // 9) * (chi & (rank % 3 == 0)),
            ),
            -1,
        )
        # Three required sets allow at most one unrelated fixed set.
        # Duplicate runs of one suit can contribute to a route only once.
        earlier = torch.arange(SLOTS, device=slot.device)
        duplicate = (
            (base[..., None] == base.unsqueeze(-2))
            & (chi[..., None] == chi.unsqueeze(-2))
            & (earlier[:, None] > earlier)
            & (size[..., 0] > 0).unsqueeze(-2)
        ).any(-1)
        ids = routes.masked_fill(duplicate[..., None], 0).flatten(2)
        hits = slot.new_zeros(pattern.shape).scatter_add_(2, ids, torch.ones_like(ids))
        impossible = (size > 0).sum(2) > hits + 1
        impossible[..., 0] = False
        return MeldPrediction(
            logits,
            allowed,
            honors,
            related,
            pattern.masked_fill(impossible, -1e4),
            routes,
        )
