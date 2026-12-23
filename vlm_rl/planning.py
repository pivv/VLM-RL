"""Offline option evaluation from real branches at a fixed decision horizon."""

import torch
from torch import nn

from .world import LatentWorld


class OptionPlanner(nn.Module):
    """One direct jump per mode. Predict the outcome of switching back to PPO.

    Undiscounted, one terminal reward. A readout estimates continuation return
    from a future latent. At termination, a separate readout uses the starting
    state and option because there is no future observation.
    """

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.world = LatentWorld(state_dim, action_dim)
        self.register_buffer("continuation", torch.zeros(state_dim + 1))
        self.register_buffer("terminal", torch.zeros(state_dim + action_dim + 1))

    @staticmethod
    def _fit(x, y):
        if not len(x):
            raise ValueError("need terminal and continuing examples")
        xc = x - x.mean(0)
        weight = torch.linalg.solve(
            xc.T @ xc + 10 * torch.eye(x.size(1), device=x.device, dtype=x.dtype),
            xc.T @ (y - y.mean()),
        )
        return torch.cat([weight, (y.mean() - x.mean(0) @ weight).reshape(1)])

    @staticmethod
    def _score(x, weights):
        return (x @ weights[:-1] + weights[-1]).clamp(0, 1)

    def fit(self, z, a, next_z, done, episodes, score):
        if done.dtype != torch.bool or not done.any() or done.all():
            raise ValueError("need terminal and continuing examples")
        self.world.fit(z, a, next_z, done, episodes)
        with torch.no_grad():
            self.continuation.copy_(
                self._fit(self.world.normalize(next_z[~done]), score[~done])
            )
            self.terminal.copy_(self._fit(self.world._inputs(z, a)[done], score[done]))

    @torch.no_grad()
    def forward(self, z, a):
        x = self.world._inputs(z, a)
        payout = self._score(x, self.terminal)
        heads = torch.stack([head(x) for head in self.world.heads])
        prob = heads[:, :, -1].sigmoid()
        cont = self._score(
            self.world.normalize(z) + heads[:, :, :-1], self.continuation
        )
        return prob * payout + (1 - prob) * cont


def choose_option(short, long):
    """Compare expected improvements relative to each horizon's own PPO forecast.

    Input [batch, PPO + N modes]. Output 0 for PPO, 1..N for short,
    N+1..2N for long. Ties favor no intervention, then the shorter option.
    """
    gains = [v[:, 1:] - v[:, :1] for v in (short, long)]
    return torch.cat([torch.zeros_like(short[:, :1]), *gains], 1).argmax(1)


def review_level(short, long, margin=0.03):
    """Select at most one review. Inputs [ensemble, PPO and other options].

    The spread is a warning signal, not a calibrated confidence interval.
    """
    gaps = []
    for values in (short, long):
        gains = values[:, 1:] - values[:, :1]
        best = gains[:, gains.mean(0).argmax()]
        gaps.append((float(best.mean()), float(best.std(unbiased=False))))
    if any(mean - spread > margin for mean, spread in gaps):
        return "none", gaps
    # A disputed short action gets tactical review. If neither horizon has a
    # convincing option, ask about the larger strategy including entry.
    if gaps[0][0] + gaps[0][1] > margin and gaps[0][1] > gaps[1][1]:
        return "local", gaps
    return "strategy", gaps
