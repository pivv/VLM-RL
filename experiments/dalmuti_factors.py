"""Conditional Dalmuti actions evaluated in parallel over the legal leaves."""

from collections import Counter
from functools import lru_cache
from math import log
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from vlm_rl.envs.dalmuti import JESTER

ORDERS = ("flat", "rank-first", "size-first")
PRIORS = ("balanced", "matched")


class Paths(NamedTuple):
    # All indices [batch, actions, depth]. Padding has its own singleton path.
    components: torch.Tensor
    parent: torch.Tensor
    child: torch.Tensor
    log_count: torch.Tensor
    active: torch.Tensor


@lru_cache(maxsize=4096)
def _paths(choices, order):
    """Build a trie. An edge and its child are identified by their first leaf."""
    if not any(a.kind in ("pass", "play") for a in choices):
        return None
    leaves = []
    for a in choices:
        if a.kind == "pass":
            leaves.append((0, 0, 0, 0))
            continue
        # Distinct coordinates for type (2), rank (13), size (14), joker use (3).
        # Joker-only leads have rank 13 and count the jokers in their total size.
        rank = 1 + a.cards[0]
        size = 14 + len(a.cards)
        pair = (rank, size) if order == "rank-first" else (size, rank)
        leaves.append((1, *pair, 29 + a.cards.count(JESTER)))
    if len(set(leaves)) != len(leaves):
        raise ValueError("ambiguous Dalmuti action encoding")
    ids = {}
    counts = Counter(p[:k] for p in leaves for k in range(1, 5))
    table = np.empty((len(leaves), 4, 3), dtype=np.int64)
    log_count = np.empty((len(leaves), 4), dtype=np.float32)
    for i, path in enumerate(leaves):
        for k, component in enumerate(path):
            prefix = path[: k + 1]
            table[i, k] = (
                component,
                ids.setdefault(path[:k], i),
                ids.setdefault(prefix, i),
            )
            log_count[i, k] = log(counts[prefix])
    return table, log_count


def action_paths(obs, order, actions, device):
    rows = [_paths(o.choices, order) for o in obs]
    if all(r is None for r in rows):
        return None
    table = np.zeros((len(obs), actions, 4, 3), dtype=np.int64)
    table[:, :, :, 1:] = np.arange(actions)[None, :, None, None]
    log_count = np.zeros(table.shape[:-1], dtype=np.float32)
    active = np.zeros((len(obs), 1), dtype=bool)
    for i, row in enumerate(rows):
        if row is not None:
            fields, counts = row
            table[i, : len(fields)] = fields
            log_count[i, : len(fields)] = counts
            active[i] = True
    return Paths(
        *torch.from_numpy(table).to(device).unbind(-1),
        torch.from_numpy(log_count).to(device),
        torch.from_numpy(active).to(device),
    )


def _log_mass(scores, indices):
    """Segmented logsumexp on the action axis, broadcast back to each leaf."""
    maxima = (
        torch.full_like(scores, -torch.inf)
        .scatter_reduce_(1, indices, scores.detach(), reduce="amax")
        .gather(1, indices)
    )
    sums = torch.zeros_like(scores).scatter_add_(1, indices, (scores - maxima).exp())
    return maxima + sums.gather(1, indices).log()


class ConditionalActor(nn.Module):
    """One output per component, conditioned on contextual legal-move features.

    Each parent normalizes only over its legal children. The shared flat score
    initializes the tree from the original actor. At zero residual, subtree sums
    telescope to that exact policy (matched). Subtree means instead give equal
    child probabilities for equal leaf scores (balanced).
    """

    def __init__(self, width, prior, *, bias=True):
        super().__init__()
        self.prior = prior
        self.heads = nn.Linear(width, 2 + 13 + 14 + 3, bias=bias)
        nn.init.zeros_(self.heads.weight)
        if bias:
            nn.init.zeros_(self.heads.bias)

    def log_conditionals(self, hidden, flat, paths):
        # A shared strategy produces one set of components for the entire state.
        scores = self.heads(hidden).expand(-1, flat.size(1), -1)
        delta = scores.gather(2, paths.components)
        scores = flat.unsqueeze(-1) + delta
        if self.prior == "balanced":
            scores = scores - paths.log_count
        return _log_mass(scores, paths.child) - _log_mass(scores, paths.parent)

    def forward(self, hidden, flat, paths):
        if paths is None:
            return flat
        joint = self.log_conditionals(hidden, flat, paths).sum(-1)
        return torch.where(paths.active, joint, flat)
