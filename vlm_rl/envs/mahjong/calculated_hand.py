"""WS. Public calculations for each option, without a private sequence model."""

import torch
from torch import nn

from . import draw_recovery, extra_routes, overtake, placement, wu_fast
from . import hand_forecast as hf
from . import wait_profiles as wp
from . import yaku_distance as yd
from .constants import PAD_HAND, YAKUS
from .hand_observer import route_options, yaku_distances

# Same 15 fields as the held-out discard probe. No weights from the probe.
SCALES = (4, 1, 1, 3, 1, 17, 68, 8, 32, 8, 32, 1, 4, 1, 8)
# Fixed discard, quote available, weighted han and points, legal wait overlap
# with each rival's discard distribution, per-rival ron and two pao exposures.
QUOTE_END = len(SCALES) + 4
EXPOSURE = slice(QUOTE_END + 3, QUOTE_END + 3 + 9)
FACTS = EXPOSURE.stop + wp.WIDTH + overtake.FIELDS
INPUTS = FACTS + 1  # calibrated probability, on discards only
ORACLE_FIELDS = QUOTE_END + FACTS - EXPOSURE.stop


def _fixed_draw(choices, rows, scale, held=None):
    """Aggregate legal tsumo quotes by action, keeping red and ordinary fives separate."""
    legal = (rows[..., yd.MODE] == yd.TSUMO) & (rows[..., yd.KNOWN] > 0)
    copies = rows[..., yd.UNSEEN].float()
    if held is not None:
        copies = (copies - held.gather(1, rows[..., yd.WAIT].long())).clamp_min(0)
    total = copies.new_zeros(len(rows), choices.size(1) + 1)
    total.scatter_add_(1, rows[..., yd.PARENT].long(), copies * legal)
    return (total[:, 1:] * scale).clamp_max(1)


@torch.no_grad()
def oracle_draw_chances(state, choices, rows, stock, hands):
    """Remove the other concealed hands from both quote mass and draw pool."""
    codes = hands.flatten(1).long()
    held = state.new_zeros(len(hands), 69)
    held.scatter_add_(1, codes, (codes != 0).to(held.dtype))
    remaining = 4 * stock[..., 3].float().sum(1, keepdim=True)
    scale = (state[:, 19:20] > 0) / remaining.clamp_min(1)
    return _fixed_draw(choices, rows, scale, held)


@torch.no_grad()
def draw_chances(state, choices, rows, ready, local, *, own=None):
    """One exchangeable unseen draw, not the probability of winning the round.

    The decision reader has resolved each chi/pon to one continuation.
    Opponents use structural waits before ron safety (furiten can tsumo).
    Their yaku and the time remaining until their draw are not inferred here.
    """
    unseen = 4 * (1 - state[:, 54:88].float()).clamp_min(0)
    scale = (state[:, 19:20] > 0) / unseen.sum(1, keepdim=True).clamp_min(1)
    if own is None:
        own = _fixed_draw(choices, rows, scale)
    if local is None:
        return own, own.new_zeros(len(rows), 3)
    tenpai = torch.where(state[:, 5:8] > 0, 1.0, ready.float())
    waits = local[..., 1:35].float().sigmoid()
    return own, tenpai * (waits * unseen[:, None]).sum(-1) * scale


# Each arm has a legal-cut flag, four fields per win mode and yaku shares.
# Structural routes and the next-draw recovery table describe the ordinary cut.
ARM_FIELDS = 1 + 2 * 4 + len(YAKUS)
ROUTE_FIELDS = len(hf.GOALS) + len(extra_routes.FAMILIES)
MATCHUP_FIELDS = 2 * ARM_FIELDS + ROUTE_FIELDS + 1 + 5


def _draw_changes(plans, slots, unseen, scale):
    """Fraction of unseen copies allowing each change, in physical hand order."""
    flags = plans[..., 3]
    checked = ((flags & 3) == 3) & ((flags & draw_recovery.RINSHAN) == 0)
    mass = checked * unseen[:, None]
    gain = plans[..., 2].clamp_min(0)
    wider = (mass * (gain > 0)).sum(-1)
    changes = torch.stack(
        (
            checked.any(-1) & (scale > 0),
            (mass * ((flags & 128) != 0)).sum(-1) * scale,
            (mass * ((flags & 256) != 0)).sum(-1) * scale,
            wider * scale,
            (mass * gain).sum(-1) / wider.clamp_min(1) / 32 * (scale > 0),
        ),
        -1,
    )
    # Special slots include a copy of the chosen decline. It must never
    # double the mass of the underlying ordinary cut.
    dest = slots.long().masked_fill(slots > PAD_HAND, 0)
    out = changes.new_zeros(len(slots), PAD_HAND + 1, changes.size(-1))
    out.scatter_add_(1, dest[..., None].expand_as(changes), changes)
    return out[:, 1:]


@torch.no_grad()
def matchup_forecast(state, choices, rows, plans, slots):
    """Private, pre-choice evidence shared by all three matchup hands.

    Use physical face order before suit remapping. Only exchangeable unseen
    copies and legal quotes enter, never a hidden hand or a selected action.
    """
    unseen = 4 * (1 - state[:, 54:88].float()).clamp_min(0)
    left = unseen.sum(1, keepdim=True).clamp_min(1)
    scale = (state[:, 19:20] > 0) / left
    parent = rows[..., yd.PARENT].long()
    mode = rows[..., yd.MODE]
    copies = rows[..., yd.UNSEEN].float() * (rows[..., yd.KNOWN] > 0)
    ron = copies * (mode == yd.RON)
    tsumo = copies * (mode == yd.TSUMO)
    score = wu_fast.columns(rows, yd.HAN, yd.POINTS).float()
    facts = torch.cat(
        (
            ron[..., None],
            ron[..., None] * score,
            tsumo[..., None],
            tsumo[..., None] * score,
            (ron + tsumo)[..., None] * rows[..., yd.TYPES : yd.WIDTH],
            rows[..., yd.FURITEN, None],
        ),
        -1,
    )
    totals = facts.new_zeros(len(rows), choices.size(1) + 1, facts.size(-1))
    totals.scatter_add_(1, parent[..., None].expand_as(facts), facts)
    ron, tsumo, yaku, furiten = totals[:, 1:].split((3, 3, len(YAKUS), 1), -1)
    own = (tsumo[..., 0] * scale).clamp_max(1)

    def quotes(values, fraction):
        mass, han, points = values.unbind(-1)
        divisor = mass.clamp_min(1)
        return torch.stack(
            (mass > 0, fraction, han / divisor / 13, points / divisor / 80), -1
        )

    arm = torch.cat(
        (
            (choices[..., :1] == 1),
            quotes(ron, ron[..., 0] / left),
            quotes(tsumo, own),
            yaku / (ron[..., :1] + tsumo[..., :1]).clamp_min(1),
        ),
        -1,
    )
    # The same physical tile may have both ordinary and declaration quotes.
    # Absent / masked actions are sent to slot zero, including passes and calls.
    cut = choices[..., 0] == 1
    reach = choices[..., 1] == 1
    dest = (choices[..., 2].long() + PAD_HAND * reach).masked_fill(~cut, 0)
    held = arm.new_zeros(len(rows), 2 * PAD_HAND + 1, ARM_FIELDS)
    held.scatter_add_(1, dest[..., None].expand_as(arm), arm)
    plain, declared = held[:, 1:].split(PAD_HAND, 1)

    distance = yaku_distances(rows, choices.size(1))
    proximity = (distance < 99) / (1 + distance.float())
    route = torch.cat((proximity, furiten > 0), -1)
    structural = arm.new_zeros(len(rows), PAD_HAND + 1, route.size(-1))
    index = dest.masked_fill(reach, 0)
    structural.scatter_add_(1, index[..., None].expand_as(route), route)
    changes = _draw_changes(plans, slots, unseen, scale)
    return torch.cat((plain, declared, structural[:, 1:], changes), -1), own


@torch.no_grad()
def calculate(
    state,
    choices,
    info,
    rows,
    codes,
    players,
    exposure,
    targets,
    facts,
    row_evidence,
    *,
    resolved=False,
):
    """Reduce repeated quotes to a single record for each actual discard.

    Multiple possible post-call discards stay in the action outcome reader.
    Zero mass is explicitly unknown, never a zero-point win.
    """
    if resolved:
        # WU selected one cut per option before collection. Tell the fixed-
        # wait reducers it is resolved, retaining the face in the raw reader.
        rows = rows.clone()
        rows[..., yd.FOLLOWUP] = 0
    n = choices.size(1)
    parent = rows[..., yd.PARENT, None]
    known, possible, _, ron = hf.evidence(rows, n)
    active = known.squeeze(-1) & (choices[..., 0] != 0)
    cut = active & (choices[..., 0] == 1)

    def reduce(values):
        total = values.new_zeros(len(rows), n + 1, values.size(-1))
        total.scatter_add_(1, parent.expand_as(values), values)
        return total[:, 1:]

    fixed = (rows[..., yd.FOLLOWUP] == 0) & (rows[..., yd.KNOWN] != 0)
    shape = torch.cat(
        (
            wu_fast.columns(
                rows, yd.SHANTEN, yd.CLOSED, yd.REACHED, yd.YAKUHAI, yd.FURITEN
            ),
            rows[..., yd.IMPROVING : yd.IMMEDIATE],
        ),
        -1,
    ).float()
    mode = rows[..., yd.MODE]
    # Equal weight per *legal* win method and live copy, conditional on a
    # fixed wait. This does not estimate the probability of receiving a ron.
    weight = (
        rows[..., yd.UNSEEN].float() * fixed * ((mode == yd.RON) | (mode == yd.TSUMO))
    )
    totals = reduce(
        torch.cat(
            (
                shape * fixed[..., None],
                fixed[..., None],
                weight[..., None],
                wu_fast.columns(rows, yd.HAN, yd.POINTS) * weight[..., None],
            ),
            -1,
        )
    )
    shape, repeats, mass, sums = totals.split((11, 1, 1, 2), -1)
    board = torch.stack((state[:, 19], state[:, 4:8].sum(1), state[:, 8]), -1)
    x = torch.cat(
        (
            shape / repeats.clamp_min(1),
            board[:, None].expand(-1, n, -1),
            info[..., -1:],
        ),
        -1,
    )
    x = (x / wu_fast.constant(x, SCALES)).masked_fill(~cut[..., None], 0)
    han, points = (sums / mass.clamp_min(1)).unbind(-1)
    points = points * 100
    quote = torch.stack((cut, mass.squeeze(-1) > 0, han / 13, points / 8000), -1)
    overlap = ron.float() @ players.discards[..., : hf.FACES].float().transpose(1, 2)
    flips = overtake.candidate_features(
        rows, targets, None, active, choices, facts, row_evidence=row_evidence
    )
    profile = wp.unpack(codes, state.dtype).masked_fill(~active[..., None], 0)
    fields = torch.cat((x, quote, overlap, exposure.flatten(2), profile, flips), -1)
    return fields, active, cut, possible, han, points


def oracle_fields(values):
    """Shape, quotes, waits and score thresholds, without learned probabilities."""
    return torch.cat((values[..., :QUOTE_END], values[..., EXPOSURE.stop : FACTS]), -1)


class CalculatedInput(nn.Module):
    """Each tower projects the same frozen inputs using its own weights."""

    def __init__(self, width, *, oracle=False):
        super().__init__()
        self.oracle = oracle
        inputs = ORACLE_FIELDS if oracle else INPUTS + placement.FEATURES + 3
        self.project = nn.Linear(inputs, width, bias=False)
        self.reach = None if oracle else nn.Linear(width, width, bias=False)
        nn.init.xavier_uniform_(self.project.weight, gain=0.2)

    def forward(self, values, ranks, opened, choices, inventory, *, draw=None):
        if self.oracle:
            inputs = oracle_fields(values)
        else:
            call = (choices[..., 0] >= 3) & (choices[..., 0] <= 5)
            ranks = torch.cat((ranks[..., :3] / 4, ranks[..., 3:]), -1)
            inputs = torch.cat((values, ranks, opened * call[..., None]), -1)
        delta = self.project(inputs.detach())
        if self.reach is None:
            if draw is not None:
                delta = delta + self.draw(draw[..., None])
            # WU keeps pass and riichi on their own decision rows.
            cut = (choices[..., 0] == 1) & (choices[..., 1] != 1)
            slots = (choices[..., 2:3] - 1).clamp_min(0)
            tiles = delta.new_zeros(len(delta), inventory.size(1), delta.size(-1))
            tiles.scatter_add_(1, slots.expand_as(delta), delta * cut[..., None])
            # A selected dama discard also has a separate decline token.
            # Keep its facts here as well as on the underlying hand tile.
            return tiles, delta
        return route_options(delta, choices, inventory, self.reach)
