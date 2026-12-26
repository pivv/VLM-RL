"""Three future discards per seat. No simulated walls or privileged model inputs."""

import torch
from torch.nn import functional as F

HORIZON = 3
WIDTH = 2 * HORIZON
ENDED = 2  # This seat made no such discard before settlement.
STAGES = (
    "noten",
    "first",
    "held",
    "changed",
    "riichi",
    "after_riichi",
    "lost",
    "regained",
)


class Timeline:
    """Training only. One instance per table and hand, in absolute seat order."""

    def __init__(self):
        self.history = [[] for _ in range(4)]
        self.last = [None] * 4
        self.ever_ready = [False] * 4
        self.stage = [0] * 4
        self.offsets = {}

    def start(self, board):
        for seat, player in enumerate(board.players):
            waits = frozenset(player.waiting_type)
            self.last[seat] = waits
            self.ever_ready[seat] = bool(waits)
            self.stage[seat] = STAGES.index("first" if waits else "noten")

    def record(self, key, seat, discard):
        # The selected discard itself is horizon zero. On a call, the required
        # next discard still involves a policy decision and counts as one.
        offsets = [len(h) for h in self.history]
        offsets[seat] += int(discard)
        self.offsets[key] = offsets, tuple(self.stage)

    def advance(self, seat, waits, *, declared, reached):
        waits = frozenset(waits)
        old = self.last[seat]
        history = self.history[seat]
        if not waits:
            stage = "lost" if old else "noten"
        elif declared:
            stage = "riichi"
        elif reached:
            stage = "after_riichi"
        elif not old:
            stage = "regained" if self.ever_ready[seat] else "first"
        else:
            stage = "held" if old == waits else "changed"
        self.stage[seat] = STAGES.index(stage)
        self.last[seat] = waits
        history.append(int(bool(waits)))
        self.ever_ready[seat] |= bool(waits)

    def future(self, key, seat):
        offset = self.offsets[key][0][seat]
        values = self.history[seat][offset : offset + HORIZON]
        return tuple(values) + (ENDED,) * (HORIZON - len(values))


def probabilities(logits):
    """[..., horizon, 2] = P(still playing at h), P(ready | h was reached).

    A conditional continuation hazard per discard enforces nonincreasing
    survival. Readiness itself may fall or rise independently each turn.
    """
    survival, ready = logits.unflatten(-1, (HORIZON, 2)).sigmoid().unbind(-1)
    return torch.stack((survival.cumprod(-1), ready), -1)


def losses(logits, labels, weights=None):
    """Skip missed horizons for readiness and count settlement only once."""
    play, ready = logits.unflatten(-1, (HORIZON, 2)).unbind(-1)
    reached = (labels >= 0) & (labels != ENDED)
    at_risk = (labels >= 0) & F.pad(reached[..., :-1], (1, 0), value=True)

    def bce(z, positive, mask):
        mass = mask.to(z.dtype)
        if weights is not None:
            mass = mass * z.new_tensor(weights).reshape(-1, *([1] * (z.ndim - 1)))
        cost = F.binary_cross_entropy_with_logits(
            z, positive.to(z.dtype), reduction="none"
        )
        return (cost * mass).sum() / mass.sum().clamp_min(1e-8)

    return bce(play, reached, at_risk), bce(ready, labels == 1, reached)


def hand_summary(shape, choices, unseen):
    """Best shanten and widest tying draw set among legal discards."""
    from .action_tokens import hit_within

    is_discard = choices[..., 0] == 1
    slots = (choices[..., 2] - 1).clamp(0, shape.size(1) - 1)
    rows = shape.gather(1, slots[..., None].expand(-1, -1, shape.size(-1)))
    best = is_discard & (rows[..., 1] == 0)
    live = rows[..., 4].masked_fill(~best, 0).amax(1, keepdim=True)
    ready = rows[..., 2].masked_fill(~best, 0).amax(1, keepdim=True)
    distance = rows[..., 0].masked_fill(~best, 0).amax(1, keepdim=True)
    # At response nodes no lone discard frontier exists. Keep this fact explicit.
    return torch.cat(
        (
            best.any(1, keepdim=True),
            distance,
            ready,
            live,
            hit_within((live * 32).round(), unseen).squeeze(1),
        ),
        -1,
    )
