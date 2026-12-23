"""One-decision latent dynamics. No environment labels or reward targets."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class Forecast:
    following: Tensor  # conditional on there being another decision
    terminal: Tensor
    disagreement: Tensor


class LatentWorld(nn.Module):
    """Predict a residual in a fixed encoder's coordinates. Bootstrap by episode."""

    def __init__(self, state_dim, action_dim, members=5, width=128):
        super().__init__()
        if members < 2 or min(state_dim, action_dim, width) < 1:
            raise ValueError("need positive dimensions and multiple predictors")
        self.config = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "members": members,
            "width": width,
        }
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(state_dim + action_dim, width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, state_dim + 1),
            )
            for _ in range(members)
        )
        self.register_buffer("mean", torch.zeros(state_dim + action_dim))
        self.register_buffer("scale", torch.ones_like(self.mean))

    def normalize(self, z):
        width = self.config["state_dim"]
        return (z - self.mean[:width]) / self.scale[:width]

    def _inputs(self, z, a):
        return (torch.cat([z, a], -1) - self.mean) / self.scale

    def fit(self, z, a, following, done, episode, epochs=20):
        """CPU offline fit. Terminal targets are masked even when filled with NaN."""
        if done.dtype != torch.bool or done.all() or epochs < 1:
            raise ValueError("need boolean termination and at least one continuation")
        groups, inverse = torch.unique(episode, return_inverse=True)
        if len(groups) < 2:
            raise ValueError("need multiple independent episodes")
        x = torch.cat([z, a], dim=-1).detach()
        self.mean.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(0.01))
        x = (x - self.mean) / self.scale
        delta = self.normalize(following.detach()) - self.normalize(z.detach())
        for head in self.heads:
            sampled = torch.randint(len(groups), (len(groups),))
            indices = torch.arange(len(x)).repeat_interleave(
                sampled.bincount(minlength=len(groups))[inverse]
            )
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
            for _ in range(epochs):
                for idx in indices[torch.randperm(len(indices))].split(128):
                    pred = head(x[idx])
                    valid = ~done[idx]
                    loss = F.binary_cross_entropy_with_logits(
                        pred[:, -1], done[idx].float()
                    )
                    if valid.any():
                        loss = loss + F.mse_loss(pred[valid, :-1], delta[idx[valid]])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

    @torch.no_grad()
    def forward(self, z, a):
        x = self._inputs(z, a)
        output = torch.stack([head(x) for head in self.heads])
        changes = output[:, :, :-1]
        probs = output[:, :, -1].sigmoid()
        # Disagreement estimates model uncertainty, not environment randomness.
        variance = changes.var(0, unbiased=False).mean(-1) + probs.var(
            0, unbiased=False
        )
        return Forecast(
            z + changes.mean(0) * self.scale[: -self.config["action_dim"]],
            probs.mean(0),
            variance.sqrt(),
        )

    @torch.no_grad()
    def novelty(self, states, reference, k=8):
        """Mean distance to k actually visited states, in standardized coordinates."""
        if not 1 <= k <= len(reference):
            raise ValueError("not enough reference states")
        bank = self.normalize(reference)
        return (
            torch.cat(
                [
                    torch.cdist(self.normalize(chunk), bank)
                    .topk(k, largest=False)
                    .values.mean(1)
                    for chunk in states.split(256)
                ]
            )
            / bank.size(1) ** 0.5
        )
