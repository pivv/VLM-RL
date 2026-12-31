"""Predict the single chi, pon or open kan that actually follows a discard."""

import torch
from torch import nn
from torch.nn import functional as F

from .constants import PAD_HAND
from .open_yaku import CALLS

SIZE = PAD_HAND * len(CALLS)


def begin(labels, seat, position):
    """Only the executed discard has a response. All other positions stay unknown."""
    selected = labels[:3, -SIZE:].reshape(3, PAD_HAND, len(CALLS))[:, position]
    selected[:] = 0
    return seat, selected


def observe(pending, seat, kind):
    """Keep the discard through passes. The first accepted action resolves it."""
    if pending is None or kind == "pass":
        return pending
    if kind in CALLS:
        source, selected = pending
        relative = (seat - source) % 4
        if relative == 0 or (kind == "chi" and relative != 1):
            raise ValueError("unexpected caller for the last discard")
        selected[relative - 1, CALLS.index(kind)] = 1
    return None


def joint_scores(flat):
    """[B, 3, 14*3] -> [B, 14, 1 + 3*3]. Class zero includes ron or no call."""
    x = flat.reshape(len(flat), 3, PAD_HAND, len(CALLS))
    return F.pad(x.transpose(1, 2).flatten(2), (1, 0))


def probabilities(flat):
    """Probabilities per tile, then relative seat, then chi / pon / daiminkan."""
    return joint_scores(flat).softmax(-1)[..., 1:]


def loss(flat, labels):
    target = joint_scores(labels)
    known = target[..., 1] >= 0
    index = target.argmax(-1).masked_fill(~known, -1)
    ce = F.cross_entropy(
        joint_scores(flat).transpose(1, 2), index, reduction="none", ignore_index=-1
    )
    return ce[:, None], index[:, None]


class DiscardCalls(nn.Module):
    """Use the same relative opponent and tile pair for all three responses."""

    def __init__(self, width):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, len(CALLS))
        )
        self.project = nn.Linear(3 * len(CALLS), width, bias=False)
        # Start with the same behavior as the riichi model for a paired run.
        nn.init.zeros_(self.project.weight)

    def forward(self, pair, state, faces, kans, *, reader=None):
        face = (faces - 1) % 34
        seen = state[:, 54:88].gather(1, face) * 4
        # Public impossibilities only. No true opponent hand or pending offers.
        available = (faces != 0) & (state[:, 19:20] > 0)
        active = (state[:, 5:8] == 0)[:, :, None] & available[:, None]
        chi = active & (face[:, None] < 27)
        chi[:, 1:] = False
        if reader is not None:
            # Every chi needs two still available faces in the same suit.
            left2, left, _, right, right2 = (reader.window(state[:, 54:88]) > 0).unbind(
                -1
            )
            plausible = (left & (left2 | right)) | (right & right2)
            chi[:, 0] &= plausible.gather(1, face)
        pon = active & (seen[:, None] <= 2)
        kan = active & (seen[:, None] <= 1) & (kans[:, None, None] < 4)
        valid = torch.stack((chi, pon, kan), -1)
        logits = self.predict(pair).masked_fill(~valid, -torch.inf).flatten(2)
        return logits, self.project(
            probabilities(logits).detach()
        ) if self.project is not None else None
