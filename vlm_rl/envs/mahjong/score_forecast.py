"""Conditional value of a winning hand, excluding sticks and honba."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import wu_fast
from .response_decoder import CARDINALITY

FU = (20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170)
# Interpolate in points so averaging the distribution recovers the target.
POINTS = (
    1000,
    1500,
    2000,
    2600,
    3900,
    5200,
    8000,
    12000,
    16000,
    24000,
    32000,
    48000,
    64000,
    96000,
    144000,
    192000,
    288000,
)
# Disjoint groups of contributions in settled yaku IDs. A mixture such as
# honitsu + yakuhai is never added again as a separate composite yaku.
GROUPS = (
    (0,),
    (1, 21),
    (2,),
    (7,),
    (8,),
    tuple(range(10, 21)),
    (22,),
    (28,),
    (34,),
    (35,),
    (52,),
    (53,),
    (54,),
)
LIMITS = (1, 2, 1, 1, 1, 6, 2, 2, 3, 6, 13, 13, 3, 13)  # last group = remaining yaku
MISSING = (-1,) * (3 + len(LIMITS))


def target(win):
    if win is None:
        return MISSING
    han = 13 if win["yakuman"] else min(13, win["han"])
    fu = win.get("fu")
    amounts = dict(win["yaku"])
    groups = [sum(amounts.get(k, 0) for k in group) for group in GROUPS]
    groups.append(sum(amounts.values()) - sum(groups))
    return (han, FU.index(fu) if fu else -1, win["hand_points"], *groups)


def visible_fu(events, kinds, *, include_self=False):
    """Guaranteed raw set fu from public history. Added kans upgrade a pon."""
    action = events[..., 0]
    tile = (events[..., 1] - 1) % 34
    first = events[..., CARDINALITY] > 0
    terminal = (tile >= 27) | (tile % 9 == 0) | (tile % 9 == 8)
    amount = sum(
        (action == kinds.index(k)).long() * v
        for k, v in (("pon", 2), ("daiminkan", 8), ("chakan", 6), ("ankan", 16))
    )
    amount = amount * first * (1 + terminal.long())

    def seats(x):
        return action.new_zeros(len(events), 4).scatter_add_(
            1, events[..., 5], x.long()
        )[:, 0 if include_self else 1 :]

    opened = (
        seats((action >= kinds.index("chi")) & (action <= kinds.index("daiminkan"))) > 0
    )
    return seats(amount), opened


def after_action(visible, choices, faces):
    """Update the actor's exposed set fu without peeking at the next draw."""
    fixed, opened = visible
    action = choices[..., 0]
    tile = (faces.long() - 1) % 34
    terminal = (tile >= 27) | (tile % 9 == 0) | (tile % 9 == 8)
    # Pon, open kan, closed kan, added kan. Pon fu is already present on kakan.
    amount = sum((action == i).long() * v for i, v in enumerate((2, 8, 16, 6), 4))
    newly_open = ((action >= 3) & (action <= 5)) | (action == 7)
    return fixed[:, :1] + amount * (1 + terminal.long()), opened[:, :1] | newly_open


def _point_targets(value, bins):
    anchors = wu_fast.constant(value, bins, dtype=torch.float32)
    hi = torch.searchsorted(anchors, value.contiguous()).clamp_(1, len(bins) - 1)
    indices = torch.stack((hi - 1, hi), -1)
    lo, upper = anchors[indices].unbind(-1)
    frac = ((value - lo) / (upper - lo)).clamp(0, 1)
    return indices, torch.stack((1 - frac, frac), -1)


def point_distribution(value, bins=POINTS):
    indices, weights = _point_targets(value, bins)
    return weights.new_zeros((*value.shape, len(bins))).scatter_(-1, indices, weights)


def point_loss(logits, value, bins=POINTS):
    """Keep the full softmax denominator but only read the two target bins."""
    indices, weights = _point_targets(value, bins)
    return -(weights * logits.log_softmax(-1).gather(-1, indices)).sum(-1)


class Scores(NamedTuple):
    han: torch.Tensor
    fu: torch.Tensor
    points: torch.Tensor
    contribution: torch.Tensor
    fixed: torch.Tensor

    @torch.no_grad()
    def features(self):
        # The actor and critic each learn their own projection.
        return torch.cat(
            (
                self.han.softmax(-1),
                self.fu.softmax(-1),
                self.points.softmax(-1),
                self.fixed[..., None] / 100,
                self.weighted_han()[..., None] / 13,
            ),
            -1,
        )

    @torch.no_grad()
    def expected_points(self):
        return (
            self.points.softmax(-1)
            * wu_fast.constant(self.points, POINTS, dtype=torch.float32)
        ).sum(-1)

    @torch.no_grad()
    def expected_han(self):
        return (self.han.softmax(-1) * wu_fast.constant(self.han, range(1, 14))).sum(-1)

    def weighted_han(self):
        return (
            (self.contribution.sigmoid() * wu_fast.constant(self.han, LIMITS))
            .sum(-1)
            .clamp(1, 13)
        )


FEATURES = 13 + len(FU) + len(POINTS) + 2


class ScoreHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.read = nn.Linear(width + 4, FEATURES - 2 + len(LIMITS))
        with torch.no_grad():
            # A flat prior would place most mass on very high limit hands.
            h, f, p, c = self.read.bias.split((13, len(FU), len(POINTS), len(LIMITS)))
            h.copy_(-torch.arange(13) / 2)
            f.copy_(-(torch.tensor(FU) - 30).abs() / 10)
            p.copy_(-torch.tensor(POINTS) / 6000)
            c.fill_(-4)

    def forward(self, seats, visible, dealer, riichi):
        fixed, opened = visible
        x = torch.cat(
            (seats, torch.stack((fixed / 100, opened, dealer, riichi), -1)), -1
        )
        h, f, p, c = self.read(x).split((13, len(FU), len(POINTS), len(LIMITS)), -1)
        lower = torch.maximum(20 + fixed, 30 * opened.long())
        f = f.masked_fill(wu_fast.constant(f, FU) < lower[..., None], -1e4)
        return Scores(h, f, p, c, fixed)


def losses(pred, labels):
    # No negative score/fu examples on draws, and no fu labels on yakuman.
    values = pred.han.new_tensor([t.opponent_scores or (MISSING,) * 3 for t in labels])
    return distribution_losses(pred, values, "opponent")


def distribution_losses(pred, values, who):
    han, fu, amount = values[..., :3].unbind(-1)
    valid = han > 0

    def mean(x, mask=valid):
        return x.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    def category(logits, index):
        return F.cross_entropy(
            logits.movedim(-1, 1), index.long().clamp_min(0), reduction="none"
        )

    mix = values[..., 3:].clamp_min(0) / wu_fast.constant(values, LIMITS)
    return {
        f"forecast_{who}_han": mean(category(pred.han, han - 1)),
        f"forecast_{who}_fu": mean(category(pred.fu, fu), valid & (fu >= 0)),
        f"forecast_{who}_points": mean(point_loss(pred.points, amount)),
        f"forecast_{who}_contribution": mean(
            F.binary_cross_entropy_with_logits(
                pred.contribution, mix.clamp_max(1), reduction="none"
            ).mean(-1)
        ),
    }
