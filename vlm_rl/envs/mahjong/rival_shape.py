"""Current opponent shape, separate from readiness after future discards."""

import torch
from torch.nn import functional as F

from .constants import PAD_HAND

# Conditional on noten, shanten = 1 / 2 / 3+. Conditional on the
# corresponding readiness state, predict copies (not distinct faces).
IMPROVE = (4, 8, 16, 32)
WAIT = (0, 2, 4, 7)
BINS = (3, len(IMPROVE) + 1, len(WAIT) + 1)
WIDTH = sum(BINS)
# The existing seat already has P(tenpai). Drop one dependent coordinate
# from each distribution, since its total mass is P(tenpai) or P(noten).
FEATURES = WIDTH - len(BINS)


def distributions(scores):
    return tuple(x.float().softmax(-1) for x in scores.split(BINS, -1))


def evidence(scores, ready):
    distance, improve, wait = distributions(scores.detach())
    quiet = 1 - ready
    return torch.cat(
        (quiet * distance[..., :-1], quiet * improve[..., :-1], ready * wait[..., :-1]),
        -1,
    )


@torch.no_grad()
def targets(state, packet):
    """Training only, using the pre-action packet in physical suit order."""
    from . import oracle_forecast as oracle
    from . import vrpo

    rivals = packet[:, 1:]
    valid = (rivals[..., oracle.FLAGS] & 1) != 0
    # Key-checked last actual discard. Missing cache entries are unknown.
    distance = rivals[..., oracle.DIST].long() - 1
    flags = rivals[..., oracle.MAP : oracle.QUOTES]
    waiting = (flags & 1) != 0
    ready = waiting.any(-1)
    noten = valid & ~ready & (distance > 0)
    # The native planner omits the 34-face plan if less than a full turn
    # remains. Keep shanten then, but do not label a missing plan as 0 copies.
    # A present mask with exhausted copies still has a valid zero target.
    improves = (flags & 2) != 0
    useful = torch.where(ready[..., None], waiting, improves)
    # Subtract visible copies and all four hands once. The remaining pool
    # includes the unseen dead wall. No wall order or later draw is read.
    stock = vrpo.inventory(state, rivals[..., :PAD_HAND])
    copies = (useful * (4 * stock[:, None, :, 3])).sum(-1).round().long()

    def bucket(limits, mask):
        return sum((copies > k).long() for k in limits).masked_fill(~mask, -1)

    return (
        (distance - 1).clamp_max(2).masked_fill(~noten, -1),
        bucket(IMPROVE, noten & improves.any(-1)),
        bucket(WAIT, valid & ready),
    )


def losses(scores, labels):
    # One quarter of a normal auxiliary task for distance and one quarter
    # for width. The two width classifiers have disjoint populations.
    parts = []
    for logits, truth in zip(scores.float().split(BINS, -1), labels, strict=True):
        parts.append(
            F.cross_entropy(
                logits.flatten(0, 1), truth.flatten(), ignore_index=-1, reduction="sum"
            )
        )
    distance, improve, wait = labels
    return {
        "rival_shanten": 0.25 * parts[0] / (distance >= 0).sum().clamp_min(1),
        "rival_copies": 0.25
        * (parts[1] + parts[2])
        / ((improve >= 0) | (wait >= 0)).sum().clamp_min(1),
    }
