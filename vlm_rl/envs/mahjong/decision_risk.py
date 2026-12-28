"""Public, conditional quotes for discard decisions. No hidden tiles or rewards."""

import numpy as np

from .constants import PAD_HAND
from .rules import rules_for
from .scoring import Scoring


def pao(obs, seen):
    """Full payment and third-party ron share, in 8000 point units.

    Quote the exposed yakuman family alone, including honba. This is
    conditional on the decisive call AND subsequent win, never a value label.
    """
    out = np.zeros((PAD_HAND, 3, 2), np.float32)
    if not obs.remaining:
        return out
    for offset in range(1, 4):
        target = (obs.seat + offset) % 4
        seat = obs.seats[target]
        if seat.reached or len(seat.melds) < 2:
            continue
        shown = {
            tiles[0] // 4
            for kind, _, _, tiles in seat.melds
            if kind in ("pon", "ankan", "daiminkan", "chakan")
        }
        for family in ({31, 32, 33}, {27, 28, 29, 30}):
            missing = family - shown
            if len(missing) != 1:
                continue
            face = missing.pop()
            if seen[face] > 0.5:  # not enough unseen copies even to pon
                continue
            for i, tile in enumerate(obs.hand):
                if tile // 4 != face:
                    continue
                prices = Scoring()
                prices.oya, prices.combo, prices.reach_stick = (
                    obs.dealer,
                    obs.honba,
                    obs.sticks,
                )
                base = 160 if face < 31 and rules_for(obs.rules).double_yakuman else 80
                third = next(s for s in range(4) if s not in (target, obs.seat))
                out[i, offset - 1] = [
                    -prices._payments(target, source, base, True, obs.seat)[obs.seat]
                    / 80
                    for source in (target, third)
                ]
    return out


# Per direction for sequences ending at, spanning, or starting at the discard.
# These flags do not rule out pair waits or other uses of the tile.
def walls(window):
    import torch

    from . import wu_fast

    left = wu_fast.columns(window, 0, 1, 3)
    right = wu_fast.columns(window, 1, 3, 4)
    support = torch.minimum(left, right)
    return torch.cat((support == 0, support == 0.25), -1).to(window.dtype)


FIELDS = 6 + 3 * 5
KNOWN_FIELDS = 6 + 3 * 3


def known_tiles(x):
    """Keep visible walls and pao quotes, excluding call-weighted costs."""
    import torch

    quotes = x[..., 6:].unflatten(-1, (3, 5))[..., :3]
    return torch.cat((x[..., :6], quotes.flatten(2)), -1)


def tiles(window, ids, quotes, call_probs):
    import torch
    from torch.nn import functional as F

    batch = torch.arange(len(ids), device=ids.device)[:, None]
    wall = walls(window)[batch, (ids[:, :PAD_HAND] - 1) % 34]
    # Conditional cost times probability of a decisive call is an exposure,
    # NOT expected settlement. Winning and the eventual payer are unknown.
    pon_kan = call_probs.unflatten(-1, (3, 3))[..., 1:].sum(-1, keepdim=True)
    risk = torch.cat((quotes[..., :1] > 0, quotes, quotes * pon_kan), -1).flatten(2)
    x = torch.cat((wall, risk), -1).masked_fill((ids[:, :PAD_HAND] == 0)[..., None], 0)
    return F.pad(x, (0, 0, 0, ids.size(1) - PAD_HAND)).detach()
