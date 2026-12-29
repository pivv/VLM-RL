"""Single-win score scenarios per relative rival. No future seat or tile is read."""

import torch

from . import score_forecast as sf
from . import wu_fast
from . import yaku_distance as yd

# Each rival has three different requirements, depending on who pays.
DIRECT, THIRD, TSUMO = range(3)
SCENARIOS = 3 * 3


def requirements(targets):
    """Ordinary hand points required, excluding deposits and honba already credited."""
    return (targets[..., 1:4] * 8000).round(), targets[..., 0] > 0


@torch.no_grad()
def projected(scores, targets):
    """P(gross reaches threshold | win), assuming one common gross distribution.

    The distribution has no payer axis. Each column is a scenario, not the
    probability of winning against that player. Zero for rivals already behind.
    """
    need, chasing = requirements(targets)
    bins = wu_fast.constant(scores.points, sf.POINTS, dtype=torch.float32)
    eligible = (bins >= need[..., None]) & chasing[..., None, None]
    return (
        scores.points.float().softmax(-1)
        @ eligible.flatten(1, 2).float().transpose(1, 2)
    ).unflatten(-1, (3, 3))


@torch.no_grad()
def waits(rows, targets):
    """Per-row rank flips. Preserve different waits, red fives and call continuations."""
    need, chasing = requirements(targets)
    mode = rows[..., yd.MODE]
    ron, tsumo = mode == yd.RON, mode == yd.TSUMO
    valid = torch.stack((ron, ron, tsumo), -1) & (rows[..., yd.UNSEEN, None] > 0)
    enough = rows[..., yd.POINTS, None, None].float() * 100 >= need[:, None]
    return enough & chasing[:, None, :, None] & valid[..., None, :], valid


@torch.no_grad()
def fractions(rows, targets, n_actions, *, row_evidence=None):
    """Fraction of unseen winning copies reaching each target for a fixed wait.

    An unresolved follow-up discard is a separate decision, never averaged
    with another continuation here. Its per-wait flags remain in the reader.
    """
    ok, valid = waits(rows, targets) if row_evidence is None else row_evidence
    weight = rows[..., yd.UNSEEN].float() * (rows[..., yd.FOLLOWUP] == 0)
    fixed = (
        (rows[..., yd.KNOWN] > 0)
        & (rows[..., yd.SHANTEN] == 0)
        & (rows[..., yd.FOLLOWUP] == 0)
    )
    x = torch.cat(
        (torch.cat((ok.flatten(2), valid), -1) * weight[..., None], fixed[..., None]),
        -1,
    )
    total = x.new_zeros(len(x), n_actions + 1, x.size(-1))
    total.scatter_add_(1, rows[..., yd.PARENT, None].expand_as(x), x)
    hits, copies, ready = total[:, 1:].split((SCENARIOS, 3, 1), -1)
    return (
        hits.unflatten(-1, (3, 3)) / copies[:, :, None].clamp_min(1),
        copies > 0,
        ready > 0,
    )


# Disjoint sources: hypothetical fixed-wait fractions, unknown future score
# tails, and the actual offered win with a known source.
FIELDS = SCENARIOS + 3 + 3


@torch.no_grad()
def candidate_features(
    rows, targets, scores, active, choices, facts, *, row_evidence=None
):
    """Use quotes where available. No averaging over unresolved discards.

    Values are conditional on a scoring route, not on a future payer's
    behavior. For a win already offered use its actual public payment vector,
    which can differ from the ordinary ladder under liability.
    """
    access, known, ready = fractions(
        rows, targets, choices.size(1), row_evidence=row_evidence
    )
    # Zero is meaningful in tenpai, e.g. furiten or an open hand with no yaku.
    # Never back-fill a blocked route with a score from a hypothetical win.
    # With no private predictor only a fixed wait supplies a score distribution.
    estimate = (
        access
        if scores is None
        else torch.where(ready[..., None], access, projected(scores, targets))
    )
    estimate = estimate.masked_fill(~active[..., None, None], 0)
    # option_facts columns 4:8 are signed transfers in units of 8,000 points.
    delta = (facts[..., 4:8] * 80).round()
    gap = (targets[:, None, :, 0] * 80).round()
    won = (choices[..., 0] == 8) | (choices[..., 0] == 9)
    flips = won[..., None] & (gap > 0) & (delta[..., :1] - delta[..., 1:] >= gap)
    return torch.cat((estimate.flatten(-2), ready, known[..., ::2], flips), -1)
