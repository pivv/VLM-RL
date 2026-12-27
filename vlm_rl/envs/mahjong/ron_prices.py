"""Conditional immediate ron payments. All prices here are points, not han."""

import torch
from torch import nn

from .score_forecast import point_distribution

ANCHORS = (1000, 2000, 2900, 3900, 5200, 8000, 12000, 16000, 24000, 32000, 48000)
FIELDS = 3 * len(ANCHORS)


def held(logits, codes):
    face = (codes - 1) % 34
    idx = torch.where(codes > 34, 34 + face // 9, face)
    return logits.gather(2, idx[:, None, :, None].expand(-1, 3, -1, len(ANCHORS)))


class RonPrices(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.read = nn.Linear(width, len(ANCHORS))
        self.red = nn.Linear(width, len(ANCHORS), bias=False)
        self.register_buffer("scale", torch.tensor(ANCHORS) / 8000, persistent=False)

    def forward(self, queries, codes):
        plain = self.read(queries)
        fives = slice(4, 23, 9)
        logits = torch.cat(
            (plain, plain[:, :, fives] + self.red(queries[:, :, fives])), 2
        )
        prices = held(logits, codes).float()
        mean = (prices.softmax(-1) * self.scale).sum(-1)
        # Keep the scalar interface used by payment, rank and preview consumers.
        return (mean + torch.log(-torch.expm1(-mean))).to(logits.dtype), logits


def features(logits, codes):
    probs = logits.detach().float().softmax(-1)
    local = held(probs, codes).transpose(1, 2).flatten(2)
    return probs[:, :, :34].transpose(1, 2).flatten(2), local.masked_fill(
        (codes == 0)[..., None], 0
    )


def cost(logits, codes, payments):
    # Linear interpolation preserves the conditional expectation in range.
    labels = point_distribution(payments.float() * 100, ANCHORS)
    return -(labels * held(logits, codes).float().log_softmax(-1)).sum(-1)
