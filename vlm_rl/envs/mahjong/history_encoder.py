"""Per-player public history. Encode a finished hand once, query it from many decisions."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .player_history import BOARD, END, KINDS, MOVE

MODES = ("pooled", "query", "facets", "events")
# The three kinds of evidence can co-occur. These are not player classes.
FACETS = ("pace", "pressure", "showdown")


class Bank(NamedTuple):
    summary: torch.Tensor  # [round, D]
    events: torch.Tensor  # [round, 2 + moves, D]
    valid: torch.Tensor
    facets: torch.Tensor
    facts: torch.Tensor


def evidence(actions, result):
    """Count what was observable. Do not infer that an alternative was available."""
    kind = actions[..., 0]
    discard = (kind == 1) | (kind == 2)
    voluntary = discard & (actions[..., 10] == 0)
    threats = actions[..., 16:].reshape(*kind.shape, 3, 7).bool()
    declared = threats[..., 0]
    under = voluntary & declared.any(-1)
    known = threats[..., 3:6].any(-1)
    risk = under & (declared & ~known).any(-1)
    reveal = result[:, 9] > 0
    masks = torch.stack((voluntary.any(1), under.any(1), reveal), -1)
    features = torch.stack(
        (
            ((kind >= 3) & (kind <= 5)).any(1),
            (kind == 2).any(1),
            (voluntary & actions[..., 9].bool()).sum(1) / 20,
            voluntary.sum(1) / 20,
            under.sum(1) / 10,
            risk.sum(1) / 10,
        ),
        -1,
    )
    # Aggregate settlement evidence separately from its availability.
    return masks, torch.cat((features, result[:, :10], result[:, -15:]), -1)


class PlayerHistoryEncoder(nn.Module):
    """All seats use the same parameters, each row can address just one player's past."""

    def __init__(self, width=32, heads=4, layers=2, window=16):
        super().__init__()
        self.width = width
        self.window = window
        self.kind = nn.Embedding(len(KINDS), width, padding_idx=0)
        self.face = nn.Embedding(35, width, padding_idx=0)
        self.move = nn.Linear(MOVE - 5, width)
        scale = [4, 4, 80, 70, 1, 1, 4, 1, 4, 4, 4] + [1, 1, 4, 1, 1, 1, 1] * 3
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.board = nn.Linear(BOARD, width)
        self.outcome = nn.Linear(END, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                heads,
                2 * width,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                dropout=0.0,
            ),
            layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.score = nn.Linear(width, 1, bias=False)
        self.age = nn.Parameter(torch.zeros(window))
        self.queries = nn.ModuleDict(
            {
                name: nn.Linear(width, width, bias=False)
                for name in MODES
                if name != "pooled"
            }
        )
        self.split = nn.Linear(width, len(FACETS))
        self.combine = nn.Linear(width * len(FACETS), width, bias=False)

    def encode(self, board, actions, result):
        """Rows must be complete, never a partly played hand with a future label."""
        kinds = actions[..., 0].long()
        tiles = actions[..., 1:5].long()
        # No physical copy identity for interchangeable tiles.
        faces = (tiles + 3) // 4
        x = (
            self.kind(kinds)
            + self.face(faces).sum(-2)
            + self.move(actions[..., 5:] / self.scale)
        )
        tokens = torch.cat(
            (self.board(board)[:, None], self.outcome(result)[:, None], x), 1
        )
        valid = F.pad(kinds != 0, (2, 0), value=True)
        hidden = self.encoder(tokens, src_key_padding_mask=~valid)
        facets, facts = evidence(actions, result)
        return Bank(hidden[:, 0], hidden, valid, facets, facts)

    @staticmethod
    def _weights(scores, valid):
        # Missing observations carry zero mass. Keep all-empty rows finite.
        return (
            torch.softmax(scores.masked_fill(~valid, torch.finfo(scores.dtype).min), -1)
            * valid
        )

    def read(self, bank, ids, context, mode="query"):
        """ids [B,H] are newest first with -1 for unknown. context is public [B,D]."""
        take = ids.clamp_min(0)
        valid = ids >= 0
        age = self.age[: ids.size(-1)]
        if mode == "events":
            # Direct query over individual past events, including board and end tokens.
            q = self.queries[mode](context)
            keys = bank.events[take]
            logits = torch.einsum("bd,bhtd->bht", q, keys) * self.width**-0.5
            mask = valid[..., None] & bank.valid[take]
            attn = self._weights((logits + age[:, None]).flatten(1), mask.flatten(1))
            return torch.bmm(attn[:, None], keys.flatten(1, 2)).squeeze(1)
        keys = bank.summary[take]
        logits = self.score(keys).squeeze(-1) + age
        if mode != "pooled":
            logits = (
                logits
                + (keys * self.queries[mode](context)[:, None]).sum(-1)
                * self.width**-0.5
            )
        if mode == "facets":
            scores = logits[..., None] + self.split(keys)
            mask = valid[..., None] & bank.facets[take]
            attn = self._weights(scores.transpose(1, 2), mask.transpose(1, 2))
            return self.combine(torch.bmm(attn, keys).flatten(1))
        return torch.bmm(self._weights(logits, valid)[:, None], keys).squeeze(1)

    @staticmethod
    def statistics(bank, ids):
        valid = ids >= 0
        features = bank.facts[ids.clamp_min(0)]
        return (features * valid[..., None]).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)

    def forward(self, bank, ids, context, mode="query"):
        """Confidence shrinkage for short histories. Cold-start delta is exactly zero."""
        if mode not in MODES:
            raise ValueError(mode)
        n = (ids >= 0).sum(-1, keepdim=True)
        return self.read(bank, ids, context, mode) * (n / (n + 4))

    def prepare(self, histories, mode="query"):
        """Batch of tables in observer-relative order, four newest-first lists each.

        Reuse the returned memory while weights and completed hands stay fixed.
        Only completed hands are accepted, never a pending decision or its labels.
        """
        if mode not in MODES:
            raise ValueError(mode)
        device = self.age.device
        lookup = np.full((len(histories), 4, self.window), -1, np.int64)
        rounds, indices = [], {}
        for b, seats in enumerate(histories):
            if len(seats) != 4:
                raise ValueError("expected four player histories")
            for s, hands in enumerate(seats):
                for t, hand in enumerate(hands[: self.window]):
                    if id(hand) not in indices:
                        indices[id(hand)] = len(rounds)
                        rounds.append(hand)
                    lookup[b, s, t] = indices[id(hand)]
        if not rounds:
            return None
        actions = np.zeros(
            (len(rounds), max(len(h.actions) for h in rounds), MOVE), np.uint8
        )
        for i, hand in enumerate(rounds):
            actions[i, : len(hand.actions)] = hand.actions
        bank = self.encode(
            torch.as_tensor(
                np.stack([h.board for h in rounds]), device=device, dtype=self.age.dtype
            ),
            torch.as_tensor(actions, device=device),
            torch.as_tensor(
                np.stack([h.result for h in rounds]),
                device=device,
                dtype=self.age.dtype,
            ),
        )
        return SeatMemory(self, bank, torch.as_tensor(lookup, device=device), mode)


@dataclass(frozen=True)
class SeatMemory:
    encoder: PlayerHistoryEncoder
    bank: Bank
    lookup: torch.Tensor
    mode: str

    def select(self, indices):
        """Repeated action candidates still read their original table."""
        return SeatMemory(self.encoder, self.bank, self.lookup[indices], self.mode)

    def __call__(self, public_seats):
        if public_seats.shape != (*self.lookup.shape[:2], self.encoder.width):
            raise ValueError("public seat count or encoder width mismatch")
        return self.encoder(
            self.bank, self.lookup.flatten(0, 1), public_seats.flatten(0, 1), self.mode
        ).view_as(public_seats)


class SeatStyle(nn.Module):
    """Use current public seat evidence to modulate the historical contribution."""

    def __init__(self, width, latent):
        super().__init__()
        self.project = nn.Linear(latent, width, bias=False)
        self.gate = nn.Linear(width, width)

    def forward(self, public, z):
        return self.gate(public).sigmoid() * self.project(z)


@dataclass(frozen=True)
class StyleCondition:
    adapter: SeatStyle
    styles: torch.Tensor

    def __call__(self, public):
        return self.adapter(public, self.styles)

    def select(self, indices):
        return StyleCondition(self.adapter, self.styles[indices])
