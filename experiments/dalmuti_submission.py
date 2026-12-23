"""Joint play scores from ordinary-card and jester queries over all Actor tokens."""

from collections import Counter
from dataclasses import replace
from typing import NamedTuple

import torch
from torch import nn

from vlm_rl.envs.dalmuti import JESTER, plays
from vlm_rl.strategy_towers import FiLM


def reply_candidates(obs):
    """Enumerate hand-only sets, keeping the actual table visible to the actor."""
    if not obs.table:
        raise ValueError("expected a response")
    return replace(obs, choices=plays(obs.hand, ()))


class Submissions(NamedTuple):
    tokens: torch.Tensor  # [B, max_hand + 2, 2] (printed rank, number submitted)
    pairs: torch.Tensor  # [B, choices, 2] indices into tokens, in environment order


def submissions(observations, size, actions, device):
    batch, pairs = [], []
    for obs in observations:
        # EMPTY + J0 passes. EMPTY + J1/J2 leads with jesters alone.
        # Occurrence k denotes a proposal to submit k cards of this rank.
        tokens = [(0, 0), (JESTER, 0)]
        seen = Counter()
        for rank in obs.hand:
            seen[rank] += 1
            tokens.append((rank, seen[rank]))
        index = {token: i for i, token in enumerate(tokens)}
        row = []
        for a in obs.choices:
            if a.kind != "play":
                row.append((0, 1))  # setup scores are supplied by the setup head
                continue
            wild = a.cards.count(JESTER)
            n = len(a.cards) - wild
            normal = (a.cards[0], n) if n else (0, 0)
            row.append((index[normal], index[JESTER, wild]))
        batch.append(tokens + [(-1, 0)] * (size - len(obs.hand)))
        pairs.append(row + [(0, 1)] * (actions - len(row)))
    return Submissions(
        torch.tensor(batch, device=device), torch.tensor(pairs, device=device)
    )


class SubmissionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.compare = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, queries, padding, memory, memory_padding):
        delta = self.cross(
            self.norm(queries),
            memory,
            memory,
            key_padding_mask=memory_padding,
            need_weights=False,
        )[0]
        return self.compare(queries + delta, src_key_padding_mask=padding)


class SubmissionDecoder(nn.Module):
    def __init__(self, width, depth, heads=8, *, strategy_film=False):
        super().__init__()
        self.rank = nn.Embedding(JESTER + 1, width)
        self.count = nn.Embedding(13, width)
        self.kind = nn.Embedding(3, width)
        self.memory_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(SubmissionBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.normal = nn.Linear(width, width + 1, bias=False)
        self.wild = nn.Linear(width, width + 1, bias=False)
        # Start close to uniform over legal pairs. The two interaction
        # projections multiply, so use sqrt(0.01) for each one.
        for head in (self.normal, self.wild):
            nn.init.orthogonal_(head.weight[:1], gain=0.01)
            nn.init.orthogonal_(head.weight[1:], gain=0.1)
        self.film = None
        if strategy_film:
            # An exact identity on the first rollout, including restored opponents.
            # The affine is zeroed below. Don't shift the rollout RNG between arms.
            with torch.random.fork_rng(devices=[]):
                self.film = FiLM(width)
            nn.init.zeros_(self.film.affine.weight)
            nn.init.zeros_(self.film.affine.bias)

    def forward(self, proposals, memory, memory_padding, strategy=None):
        rank, n = proposals.tokens.unbind(-1)
        padding = rank.lt(0)
        kind = rank.gt(0).long() + rank.eq(JESTER).long()
        q = self.rank(rank.clamp_min(0)) + self.count(n) + self.kind(kind)
        memory = self.memory_norm(memory)
        for block in self.blocks:
            q = block(q, padding, memory, memory_padding)
        q = self.norm(q)
        if self.film is not None:
            if strategy is None:
                raise ValueError("strategy FiLM requires the selected slot")
            q = self.film(q, strategy)
        # Score only the legal leaves. Both terms and the interaction are
        # normalized together by the existing categorical policy.
        i, j = proposals.pairs.unbind(-1)
        a = self.normal(q.gather(1, i[..., None].expand(-1, -1, q.size(-1))))
        b = self.wild(q.gather(1, j[..., None].expand(-1, -1, q.size(-1))))
        pair = (a[..., 1:] * b[..., 1:]).sum(-1) / q.size(-1) ** 0.5
        return a[..., 0] + b[..., 0] + pair
