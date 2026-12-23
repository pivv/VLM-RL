"""Histogram regression with Gaussian-smoothed, detached scalar targets."""

import torch
from torch import nn
from torch.nn import functional as F


class HistogramValue(nn.Module):
    def __init__(self, width, *, limit, bins, sigma_bins=0.75):
        super().__init__()
        if bins < 2 or min(limit, sigma_bins) <= 0:
            raise ValueError("invalid histogram")
        step = 2 * limit / (bins - 1)
        self.linear = nn.Linear(width, bins)
        self.register_buffer("centers", torch.linspace(-limit, limit, bins))
        self.register_buffer(
            "edges", torch.linspace(-limit - step / 2, limit + step / 2, bins + 1)
        )
        self.sigma = step * sigma_bins

    def forward(self, x, bias=None):
        logits = self.linear(x).float()
        # A constant added to all logits would cancel under softmax. Tilt the
        # distribution along the score axis for the optional opponent feature.
        if bias is not None:
            logits = logits + bias * self.centers
        return logits.softmax(-1) @ self.centers, logits

    def targets(self, returns):
        y = returns.detach().float().clamp(self.centers[0], self.centers[-1])
        cdf = torch.special.ndtr((self.edges - y[..., None]) / self.sigma)
        return F.normalize(cdf.diff(dim=-1), p=1, dim=-1)

    def loss(self, logits, returns):
        return F.cross_entropy(logits, self.targets(returns))
