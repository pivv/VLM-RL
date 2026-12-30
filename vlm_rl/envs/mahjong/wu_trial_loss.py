"""Paired, hand-end supervision for WU's private action-class forecasts only."""

import numpy as np
import torch
from torch.nn import functional as F

from . import wu_fast, wu_link
from .constants import PAD_HAND
from .opponents import Responses


def bank(comparisons, device):
    """Share the placement bank's root IDs, including zero for non-PRISM rows."""
    if not any(pair.response_trials for pair in comparisons):
        return None
    repeats = max(len(pair.rank_trials) for pair in comparisons)
    width = max(2 + len(pair.additional) for pair in comparisons)
    packed = np.full(
        (1 + len(comparisons), width, repeats, wu_link.TRIAL_FIELDS), -1, np.int16
    )
    for i, pair in enumerate(comparisons, 1):
        if not pair.response_trials:
            continue
        arms = 2 + len(pair.additional)
        trials = np.frombuffer(pair.response_trials, np.int16).reshape(
            len(pair.rank_trials), arms, wu_link.TRIAL_FIELDS
        )
        dest = packed[i, :arms, : len(trials)]
        dest[:] = trials.transpose(1, 0, 2)
        # Q disagreements and retrospective prediction failures are explicitly
        # selected with hidden labels. Do not fit their marginal frequencies.
        dest[..., 3] = int(
            not pair.kind.startswith(
                (
                    "vrpo_",
                    "prediction_",
                    "control_",
                    "defense_mix_",
                    "defense_ron",
                    "defense_q",
                )
            )
        )
    return torch.from_numpy(packed).to(device, non_blocking=True)


def select(profiles, inputs, roots, trials):
    """Map cuts with the same public rules as the Actor. Keep physical call IDs."""

    def take(x):
        return x.index_select(0, roots)

    modes = Responses.discard_modes(
        take(inputs[2]),
        take(inputs[7]),
        take(inputs[8]),
        take(inputs[0]),
        take(inputs[1])[:, :PAD_HAND, 7],
    )
    ids = take(profiles.call_ids)
    # A pass can lead to a different call on only some trial walls. Its
    # physical action ID, unlike its observed label, is invariant.
    arm = trials[..., 16].amax(2).long()
    option = trials[..., 17].amax(2).long()
    mode = modes.gather(1, (option - 1).clamp_min(0))
    # Match the same holding, pushing and folding classes as the live timeline.
    cut = torch.where(mode == 3, 0, torch.where(mode > 0, mode + 5, -1))
    index, valid = Responses.personal_index(
        ids[:, None], torch.where(arm == 8, cut, arm), option
    )
    scores = take(profiles.matchup_logits).transpose(1, 2)
    scores = scores[torch.arange(len(roots), device=ids.device)[:, None], index].float()
    return scores, index.masked_fill(~valid, -1)


def _mean(cost, mask, groups):
    """Average seats/walls, then physical cuts within class, classes, then roots.

    Each head has its own denominator. A masked head contributes a connected
    zero, including on a DDP rank with no matching decisions in this batch.
    """
    mass = mask.sum((2, 3))
    active = mass > 0
    per_arm = (cost * mask).sum((2, 3)) / mass.clamp_min(1)
    # For each arm and head, how many other valid cuts share its forecast?
    same = groups[:, :, None] == groups[:, None, :]
    copies = (same[..., None] & active[:, None]).sum(2)
    weights = active.float() / copies.clamp_min(1)
    count = weights.sum(1)
    per_root = (per_arm * weights).sum(1) / count.clamp_min(1)
    return per_root.sum(0) / (count > 0).sum(0).clamp_min(1)


def losses(scores, groups, trials, previous_push, weight, observed_group):
    """Conditional labels follow the live stream. Compare only matched walls.

    The actual action is already supervised by self-play. A PRISM root's
    first action anchors the differences even if neither action was played.
    """
    w = trials.size(2)
    t = trials
    z = scores.unsqueeze(2).expand(-1, -1, w, -1, -1)
    own = z[..., 11:13].mean(-2, keepdim=True).expand(-1, -1, -1, 3, -1)

    # Count self draws once rather than replicating them across all rivals.
    def once(y):
        return F.pad(y, (0, 2), value=-1)

    hit, ron = t[..., 4:7], t[..., 7:10]
    reversal = t[..., 18:21]
    stance = t[..., 13:16]
    switch = (
        (stance == 2)
        .short()
        .masked_fill((stance < 0) | (stance > 2) | ~previous_push[:, None, None, :], -1)
    )
    events = torch.stack(
        (
            hit,
            ron,
            reversal.masked_fill(ron != 1, -1),
            reversal.masked_fill(hit != 1, -1),
            once(t[..., 24:25]),
            t[..., 26:29],
            t[..., 44:47],
            t[..., 32:35],
            t[..., 35:38],
            switch,
        ),
        -1,
    )
    logits = torch.stack(
        (
            z[..., 0],
            z[..., 1],
            z[..., 8],
            z[..., 9],
            own[..., 0],
            z[..., 13],
            z[..., 14],
            z[..., 16],
            z[..., 20],
            z[..., 22],
        ),
        -1,
    )
    amounts = torch.stack(
        (
            t[..., 10:13],
            t[..., 21:24],
            once(t[..., 25:26]),
            t[..., 29:32],
            t[..., 38:41],
        ),
        -1,
    )
    prices = torch.stack(
        (z[..., 2], z[..., 10], own[..., 1], z[..., 15], z[..., 21]), -1
    )
    valid = (groups >= 0)[:, :, None] & (t[..., 16] >= 0)
    other = valid & (groups[:, :, None] != groups[:, :1, None])
    unseen = groups != observed_group[:, None]
    absolute = (valid & unseen[:, :, None] & (t[..., 3] == 1))[..., None, None]
    paired = (other & valid[:, :1])[..., None, None]
    costs = [
        F.binary_cross_entropy_with_logits(
            logits, events.clamp_min(0).float(), reduction="none"
        ),
        (F.softplus(prices) - amounts.float() / 80).square(),
    ]
    masks = [events >= 0, amounts >= 0]
    # Differences of unconditional event probabilities only. A conditional
    # price or reversal on just one side is never a zero on the other side.
    residuals = [logits.sigmoid() - events.float()]
    observed = [events >= 0]
    for raw, y in ((z[..., 3:8], stance), (z[..., 17:20], t[..., :3])):
        target = y.long().clamp_min(0)
        costs.append(-raw.log_softmax(-1).gather(-1, target[..., None]))
        masks.append((y >= 0)[..., None])
        residuals.append(
            raw.softmax(-1)
            - (torch.arange(raw.size(-1), device=z.device) == target[..., None]).float()
        )
        observed.append((y >= 0)[..., None].expand_as(raw))
    base = _mean(torch.cat(costs, -1), torch.cat(masks, -1) & absolute, groups)
    scale = wu_fast.constant(
        base, (0.1,) * 4 + (0.05,) * 6 + (0.1,) + (0.05,) * 4 + (0.1, 0.05)
    )
    err = torch.cat(residuals, -1)
    known = torch.cat(observed, -1)
    diff = _mean((err - err[:, :1]).square(), known & known[:, :1] & paired, groups)
    dscale = wu_fast.constant(
        diff,
        (0.1, 0.1, 0.0, 0.0, 0.05, 0.0, 0.05, 0.0, 0.05, 0.05)
        + (0.1 / 5,) * 5
        + (0.05 / 3,) * 3,
    )
    return {
        "prism_response": weight * 0.8 * (base * scale).sum(),
        "prism_response_gap": weight * 0.2 * (diff * dscale).sum(),
    }


def auxiliary(profiles, inputs, linked, indices, trials, weight, roots=None):
    if roots is None:
        roots = indices.nonzero().flatten()
    rows = trials.index_select(0, indices.index_select(0, roots))
    scores, groups = select(profiles, inputs, roots, rows)
    # A live, labelled switch proves a prior push. Otherwise the previous
    # intention is unknown; never infer it from the simulated continuation.
    live = linked.index_select(0, roots)
    previous_push = live[:, 1248:1251] >= 0
    index, valid = Responses.personal_index(
        profiles.call_ids.index_select(0, roots), live[:, 1223].long(), live[:, 1224]
    )
    return losses(
        scores, groups, rows, previous_push, weight, index.masked_fill(~valid, -1)
    )
