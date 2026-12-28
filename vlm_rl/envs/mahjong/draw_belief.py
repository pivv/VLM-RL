"""Three hypothetical draws using only observations and concealed-count estimates."""

from itertools import product
from math import comb, log

import torch
from torch import nn

from .calls import chi_forbidden
from .safety import RESERVES
from .shape import distance
from .wt_batch import prepared

PACKED = 9  # Three 34-face sets, each stored as three 12-bit chunks.
FEATURES = 5 + RESERVES  # 3 draws, 2 call opportunities, 4 pairs of reserves.
FIELDS = PACKED + RESERVES


def call_masks(hand, useful):
    """Pon from anyone, or chi from kamicha, leaving a ready shape after kuikae.

    Check only useful faces at one shanten. A structural wait may lack yaku or
    live copies. No wall lookahead and no assumption that we will take the call.
    """

    batch = prepared()
    if batch is not None:
        return batch.calls[hand, useful]

    def ready(group, forbidden):
        rest = list(hand)
        for i in group:
            rest[i] -= 1
            if rest[i] < 0:
                return False
        for i, n in enumerate(rest):
            if not n or i in forbidden:
                continue
            rest[i] -= 1
            if distance(rest)[0] == 0:
                return True
            rest[i] += 1
        return False

    pon = chi_only = 0
    for f in range(34):
        if not useful & (1 << f):
            continue
        if hand[f] >= 2 and ready((f, f), (f,)):
            pon |= 1 << f
        elif f < 27:
            for start in range(f - 2, f + 1):
                if start // 9 != (start + 2) // 9:
                    continue
                if ready(
                    [i for i in range(start, start + 3) if i != f],
                    chi_forbidden(f, f - start),
                ):
                    chi_only |= 1 << f
                    break
    return pon, chi_only


def pack(useful, pon=0, chi_only=0):
    return tuple(
        (int(bits) >> shift) & 4095
        for bits in (useful, pon, chi_only)
        for shift in (0, 12, 24)
    )


class DrawBelief(nn.Module):
    """Approximate the unseen pool outside of the other three concealed hands.

    Each face has at most four copies. Enumerate its 35 possible allocations to
    the three seats. Divide out each reader's random-hand prior before combining
    its evidence with the joint hypergeometric prior. This enforces physical
    limits per face, but not correlations between different faces or opponents'
    evidence. The unknown pool includes unrevealed dead-wall positions.
    """

    def __init__(self):
        super().__init__()
        allocation = torch.tensor(
            [x for x in product(range(5), repeat=3) if sum(x) <= 4]
        )
        choose = torch.tensor(
            [
                [log(comb(n, k)) if k <= n else -torch.inf for k in range(5)]
                for n in range(137)
            ]
        )
        for name, value in (
            ("allocation", allocation),
            ("choose", choose),
            ("held_total", allocation.sum(-1)),
            ("faces", torch.arange(34)),
        ):
            self.register_buffer(name, value, persistent=False)

    @staticmethod
    def _moments(probability, w):
        # Take factorial moments directly over the 35 allocations. A float
        # scatter into five bins can add the same masses in different orders
        # on CUDA. Even small differences can cross a BF16 rounding boundary.
        # Invalid allocations already have zero posterior probability.
        copies = w.float()
        first = probability * copies
        second = first * (copies - 1)
        third = second * (copies - 2)
        return torch.stack((first.sum(-1), second.sum(-1), third.sum(-1)), -1)

    @torch.no_grad()
    def weights(self, left, melds, logits, prior):
        """Relative sampling weights after 0, 1 or 2 misses on the same face."""
        hands = 13 - 3 * melds
        total = left.sum(-1, keepdim=True)
        outside = total - hands.sum(-1, keepdim=True)
        random = prior[total[:, :, None], melds[:, :, None], left[:, None, :]]
        residual = (logits.float() - random).nan_to_num().clamp(-8, 8)
        w = left[..., None] - self.held_total
        log_mass = self.choose[outside[:, :, None], w.clamp_min(0)].masked_fill(
            w < 0, -torch.inf
        )
        for i in range(3):
            held = self.allocation[:, i]
            log_mass += (
                self.choose[hands[:, i, None], held][:, None, :]
                + residual[:, i, :, held]
            )
        m = self._moments(log_mass.softmax(-1), w)
        # Size-bias the posterior after observing a copy. Scale to unseen-pool
        # units so a neutral reader yields u, u-1, u-2 for a face with u left.
        seen = torch.arange(3, device=left.device)
        scale = (total - seen) / (outside - seen).clamp_min(1)
        return (
            m
            / nn.functional.pad(m[..., :-1], (1, 0), value=1).clamp_min(1e-12)
            * scale[:, None, :]
        )

    @staticmethod
    def hit(weights, useful):
        """P(hit a frozen set by draw h), with renormalization after each miss.

        Keep other faces' weights fixed after drawing a particular face.
        Sum over two misses once per batch entry, shared across all candidates.
        """
        first, second, third = weights.unbind(-1)
        total = first.sum(-1, keepdim=True).clamp_min(1e-8)
        mass = (first[:, None] * useful).sum(-1)
        miss = 1 - useful.float()
        p1 = mass / total
        change = second - first
        after_one = (total + change).clamp_min(1e-8)
        path = first / total / after_one
        p2 = p1 + mass * (path[:, None] * miss).sum(-1)
        pair = path[:, :, None] * (first[:, None] + torch.diag_embed(change))
        after_two = (
            after_one[:, :, None]
            + change[:, None]
            + torch.diag_embed(third - second - change)
        )
        p3 = p2 + mass * ((miss @ (pair / after_two.clamp_min(1e-8))) * miss).sum(-1)
        return torch.stack((p1, p2, p3), -1).clamp(0, 1)

    @staticmethod
    def offer(pon, chi_only, distribution):
        # A seat can only discard one tile on its next turn. Include chi
        # exactly once, from relative seat three. Across seats use independence.
        mass = pon.float() @ distribution.transpose(1, 2)
        chi = (chi_only * distribution[:, None, 2]).sum(-1)
        return 1 - (1 - mass[..., 0]) * (1 - mass[..., 1]) * (
            1 - mass[..., 2] - chi
        ).clamp_min(0)

    @torch.no_grad()
    def oracle(self, left, packed, facts):
        """Frozen improving set, with actual copies outside all four hands."""
        from .action_tokens import hit_within

        useful = (packed[..., self.faces // 12] >> (self.faces % 12)) & 1
        live = (useful * left[:, None]).sum(-1)
        hit = hit_within(live, left.sum(-1, keepdim=True))
        # Remove both offer estimates. Keep reserves and subsequent
        # deterministic recovery, score and wait features.
        return torch.cat((hit, facts[..., 5:]), -1)

    @torch.no_grad()
    def forward(self, state, events, counts, reader, packed, discards):
        left = (4 - 4 * state[:, 54:88]).round().long()
        weights = self.weights(
            left, reader.meld_counts(events)[:, 1:], counts[:, 1:], reader.prior
        )
        masks = packed[..., :PACKED].unflatten(-1, (3, 3))
        useful, pon, chi_only = (
            (masks[..., self.faces // 12] >> (self.faces % 12)) & 1
        ).unbind(-2)
        uniform = (left / left.sum(-1, keepdim=True).clamp_min(1))[:, None].expand(
            -1, 3, -1
        )
        offers = torch.stack(
            [self.offer(pon, chi_only, p) for p in (uniform, discards[..., :34])], -1
        )
        return torch.cat(
            (self.hit(weights, useful), offers, packed[..., -RESERVES:] / 14), -1
        )
