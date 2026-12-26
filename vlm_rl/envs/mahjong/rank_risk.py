"""Rank changes at a single settlement. Privileged facts are labels only."""

import torch
from torch import nn

from . import placement
from .constants import PAD_HAND

# Winner passes us, and any net loss of position (including to a third seat).
CHANGES = 2
RON_WIDTH = PAD_HAND * CHANGES


def changes(before, after, seat, winner, initial):
    old = placement.index(before, seat, initial)
    new = placement.index(after, seat, initial)
    crossed = (
        placement.index(before, winner, initial) > old
        and placement.index(after, winner, initial) < new
    )
    return int(crossed), int(new > old)


def tsumo_targets(before, after, seat, winner, initial):
    """Relative seats. A ron or draw supplies no conditional tsumo labels."""
    return tuple(
        (1, *changes(before, after, seat, other, initial))
        if winner == other
        else (0, -1, -1)
        for other in ((seat + i) % 4 for i in (1, 2, 3))
    )


def context(state, thresholds):
    # Each opponent's own threshold and the margin to the other two seats
    # are both relevant when the winner was already ahead.
    scores = state[:, None, :4].expand(-1, 3, -1)
    return torch.cat((scores, thresholds), -1)


class Projection(nn.Module):
    """Independent projections of identical detached estimates on both towers."""

    def __init__(self, width):
        super().__init__()
        self.hand = nn.Linear(3 * 2 * CHANGES, width, bias=False)
        self.seats = nn.Linear(1 + 2 * CHANGES, width, bias=False)
        nn.init.zeros_(self.hand.weight)
        nn.init.zeros_(self.seats.weight)


def evidence(logits, probability):
    """Last dimension holds the two conditional logits. Preserve the joint risk."""
    conditional = logits.detach().sigmoid()
    return torch.cat((conditional, conditional * probability.detach()), -1)
