"""Actor-only evidence, added after opponent inference and before decoding."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import yaku_distance as yaku
from .constants import PAD_HAND
from .open_yaku import CALLS


def describe(obs, choices, faces):
    """Preserve the offered tile and source even when that tile isn't in hand."""
    rows = np.zeros((len(choices), 2), np.int16)
    for i, action in enumerate(obs.choices):
        if not action.tiles or not choices[i, 0]:
            continue
        source = obs.seat
        tile = action.tiles[-1]
        if action.kind in CALLS or action.kind == "ron":
            tile = next(t for t in action.tiles if t not in obs.hand)
            source = next(
                (m.seat for m in reversed(obs.history) if tile in m.tiles), obs.seat
            )
        rows[i] = faces[tile], (source - obs.seat) % 4
    return rows


def selected_tiles(h, ids):
    hand = F.pad(h[:, 1 : 1 + PAD_HAND], (0, 0, 1, 0))
    rows = torch.arange(len(h), device=h.device)[:, None, None]
    return hand[rows, ids].sum(-2) / (ids != 0).sum(-1, keepdim=True).clamp_min(1)


class OutcomeReader(nn.Module):
    """Only scenario rows belonging to a candidate are visible to its query."""

    def __init__(self, width, plans=False):
        super().__init__()
        self.register_buffer("scale", torch.tensor(yaku.SCALE, dtype=torch.float32))
        self.project = nn.Linear(len(yaku.SCALE), width, bias=False)
        self.followup = nn.Embedding(69, width, padding_idx=0)
        self.wait = nn.Embedding(69, width, padding_idx=0)
        self.mode = nn.Embedding(6, width)
        self.norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.routes = None
        if plans:
            self.register_buffer(
                "route_scale", torch.tensor(yaku.ROUTE_SCALE, dtype=torch.float32)
            )
            with torch.random.fork_rng(devices=[]):
                self.routes = nn.Linear(len(yaku.ROUTE_SCALE) + 3, width, bias=False)

    def forward(self, query, rows, valid, visibility=None):
        # Normalize without clipping long paths, particularly seven pairs
        # and thirteen orphans. Feasibility is encoded independently.
        x = rows[..., yaku.DIST : yaku.WIDTH].to(self.scale.dtype)
        features = self.project(x / self.scale)
        if self.routes is not None:
            routes = rows[..., yaku.WIDTH : yaku.IMMEDIATE] / self.route_scale
            features = features + self.routes(torch.cat((routes, visibility), -1))
        memory = self.norm(
            features
            + self.followup(rows[..., yaku.FOLLOWUP])
            + self.wait(rows[..., yaku.WAIT])
            + self.mode(rows[..., yaku.MODE])
        )
        ids = torch.arange(1, query.size(1) + 1, device=query.device)
        allowed = rows[:, None, :, yaku.PARENT] == ids[None, :, None]
        # Masked action rows cannot contribute to any score. Give them one
        # dummy key to prevent all-masked softmax, even on older torch builds.
        allowed[:, :, 0] |= ~valid
        delta = self.read(
            query,
            memory,
            memory,
            attn_mask=(~allowed).repeat_interleave(self.read.num_heads, 0),
            need_weights=False,
        )[0]
        return delta.masked_fill(~valid[..., None], 0)


class ActionTokens(nn.Module):
    """Keep hand pointers for discards. Give every special option its own query."""

    def __init__(self, width, kinds, prospects, plans=False):
        super().__init__()
        self.kind = nn.Embedding(kinds + 1, width)
        self.riichi = kinds
        self.readout = nn.Linear(width, 1)
        nn.init.orthogonal_(self.readout.weight, gain=0.05)
        nn.init.zeros_(self.readout.bias)
        self.outcomes = OutcomeReader(width, plans) if prospects else None

    def forward(
        self, h, mask, c, info, faces, sources, outcomes=None, *, visibility=None
    ):
        kind = c[..., 0]
        kind = torch.where(c[..., 1] == 1, self.riichi, kind)
        ids = c[..., 2:6]
        query = (
            self.kind(kind) + faces(info[..., 0].long()) + sources(info[..., 1].long())
        )
        selected = selected_tiles(h, ids)
        if self.outcomes is not None:
            query = query + self.outcomes(
                query + selected + h[:, :1], outcomes, kind > 0, visibility
            )
        # Only the representative copy receives the discard evidence. Duplicate
        # physical choices are masked by encode(), including equivalent red tiles.
        discard = kind == 1
        hand = h.scatter_add(
            1, ids[..., :1].expand_as(query), query * discard[..., None]
        )
        special = query + selected
        padding = (kind == 0) | discard
        return torch.cat((hand, special), 1), torch.cat((mask, padding), 1)

    def scores(self, candidates, c):
        # A riichi token supplies the conditional declaration logit to *both*
        # rows of the discard. Their total probability stays that of the tile.
        scores = self.readout(candidates).squeeze(-1)
        ids = c[..., 2]
        by_tile = scores.new_zeros((len(scores), PAD_HAND + 1))
        by_tile.scatter_add_(1, ids, scores * (c[..., 1] == 1))
        return scores, by_tile.gather(1, ids)
