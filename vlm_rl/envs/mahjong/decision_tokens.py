"""WU. Keep one row for each legal alternative without making it a physical tile."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import call_preview, draw_recovery, table_context, yaku_distance
from .constants import PAD_HAND


class Adapter(nn.Module):
    """Normalize a heterogeneous token after summing its typed projections."""

    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.mlp(x)


class Announcements(nn.Module):
    """One public declaration per seat. No physical tile, count or river slot."""

    def __init__(self, width):
        super().__init__()
        self.event = nn.Parameter(torch.randn(width) * 0.1)

    def forward(self, tower, visible, reach_kind, pending):
        # Use the real declaration discard's seat and age as its link. In a
        # pre-discard projection only the speaker is known (age zero).
        ages = visible.new_zeros(len(visible), 4)
        ages.scatter_add_(
            1, visible[..., 5], visible[..., 6] * (visible[..., 0] == reach_kind)
        )
        active = ages > 0
        if pending is not None:
            active[:, 0] |= pending
        seats = torch.arange(4, device=visible.device)
        x = self.event + tower.seat(seats) + tower.age(ages)
        # Metadata for seat_history_mask only. Its owner rule uses a positive
        # age for local keys. Never append this data to physical history.
        owners = visible.new_zeros(len(visible), 4, visible.size(-1))
        owners[..., 5] = seats
        owners[..., 6] = 1
        return x, ~active, owners


def pack(batch, device):
    """One 1-based choice index per special row. Zero always means padding.

    Map each continuation to its one-based decision token. Multiple scoring
    quotes for the same cut do not give that cut multiple draw forecasts.
    """
    selections = []
    risks = np.zeros(
        (len(batch), max(len(o.choices) for o in batch), call_preview.RISK_WIDTH),
        np.float32,
    )
    branches = np.zeros((len(batch), 2), np.int64)
    for obs in batch:
        kind, declaration = obs.choices[:, :2].T
        selections.append(
            np.flatnonzero((kind > 1) | ((kind == 1) & (declaration == 1))) + 1
        )
        if obs.declaration_cuts is not None:
            pair = np.asarray(obs.declaration_cuts, dtype=np.int64) - 1
            if (
                pair.shape != (2,)
                or (pair < 0).any()
                or (pair >= len(kind)).any()
                or (kind[pair] != 1).any()
                or declaration[pair[0]] == 1
                or declaration[pair[1]] != 1
            ):
                raise ValueError("invalid WU decline and riichi discard pair")
            branches[len(selections) - 1] = obs.declaration_cuts
            selections[-1] = np.append(selections[-1], obs.declaration_cuts[0])
        if (
            obs.choice_draws is None
            or not len(obs.choice_draws)
            or obs.choice_draws[-1, 0] != len(obs.outcomes)
        ):
            raise ValueError("missing WU continuation draw tables")
        if obs.ippatsu_quotes is None or obs.ippatsu_quotes.shape != (
            len(obs.outcomes),
            2,
        ):
            raise ValueError("missing WU ippatsu quotes")
    indices = np.zeros((len(batch), max(map(len, selections))), dtype=np.int64)
    capacity = max(
        len(o.choice_draws) + int(o.declaration_cuts is not None) for o in batch
    )
    plans = np.zeros((len(batch), capacity, 34, 4), np.int16)
    slots = np.zeros((len(batch), capacity), np.int64)
    ippatsu = np.zeros((len(batch), max(len(o.outcomes) for o in batch), 2), np.int16)
    for i, (obs, options) in enumerate(zip(batch, selections, strict=True)):
        if obs.followup_risk is not None:
            if obs.followup_risk.shape != (len(obs.choices), call_preview.RISK_WIDTH):
                raise ValueError("invalid WU continuation risks")
            risks[i, : len(obs.choices)] = obs.followup_risk
        indices[i, : len(options)] = options
        rows = obs.choice_draws
        ippatsu[i, : len(obs.outcomes)] = obs.ippatsu_quotes
        plans[i, : len(rows)] = rows[:, 1:].reshape(-1, 34, 4)
        ends = rows[:, 0].astype(np.int64)
        if ends[0] < 1 or (np.diff(ends) <= 0).any():
            raise ValueError("invalid WU continuation boundaries")
        parents = obs.outcomes[ends - 1, yaku_distance.PARENT].astype(np.int64) - 1
        targets = obs.choices[:, 2].astype(np.int64)
        special = options
        if obs.declaration_cuts is not None:
            # Declining is its own decision. It and the ordinary discard
            # reference the same facts but each uses its own contextual query.
            special = options[:-1]
            (cut,) = np.flatnonzero(parents == options[-1] - 1)
            plans[i, len(rows)] = plans[i, cut]
            slots[i, len(rows)] = table_context.HAND_CAPACITY + len(options)
        targets[special - 1] = table_context.HAND_CAPACITY + 1 + np.arange(len(special))
        slots[i, : len(rows)] = targets[parents]
    return tuple(
        torch.as_tensor(a, device=device)
        for a in (risks, indices, plans, slots, branches, ippatsu)
    )


class DrawEncoder(nn.Module):
    """Each contextual decision gates its own 34 possible draws."""

    def __init__(self, width, dim=24, *, layer=1, input_width=None):
        super().__init__()
        self.layer = layer
        self.face = nn.Parameter(torch.randn(34, dim) * 0.1)
        self.project = nn.Linear(draw_recovery.FACE_FIELDS + 6, dim)
        self.ippatsu = nn.Linear(2, input_width or width, bias=False)
        self.mix = nn.Sequential(nn.GELU(), nn.Linear(dim, dim), nn.GELU())
        self.out = nn.Linear(dim, width, bias=False)
        # The last channel shifts all 34 logits for this action. A small
        # nonzero start lets both the face MLP and query learn immediately.
        self.query = nn.Linear(width, dim + 1)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.constant_(self.query.bias[-1:], -3.0)

    def weights(self, tokens, faces, mass):
        q = self.query(nn.functional.layer_norm(tokens, (tokens.size(-1),)))
        keys = nn.functional.layer_norm(faces, (faces.size(-1),))
        scores = (keys * q[..., None, :-1]).sum(-1) * (faces.size(-1) ** -0.5)
        # Normalize the observable prior *before* gating. The whole set can
        # stay closed, and a lone unseen copy retains its small prior.
        prior = mass / mass.sum(-1, keepdim=True).clamp_min(0.25)
        return prior * torch.sigmoid(scores + q[..., -1:])

    def forward(self, tokens, plans, slots, state):
        facts = draw_recovery.unpack(plans, state.dtype)
        available = (1 - state[:, None, 54:88]).clamp(0, 1)
        valid = (plans[..., 3] & 1) != 0
        useful = (plans[..., 3] & 32) != 0
        mass = available * valid
        replacement = (plans[..., 3] & draw_recovery.RINSHAN) != 0
        wins = plans[..., 2].clamp_min(1)
        conditional = torch.stack(
            (
                replacement,
                plans[..., 2] > 0,
                plans[..., 0] / wins / 13,
                plans[..., 1] / wins / 80,
            ),
            -1,
        )
        facts = facts.masked_fill(replacement[..., None], 0)
        x = torch.cat(
            (
                facts,
                useful[..., None],
                mass[..., None],
                conditional * replacement[..., None],
            ),
            -1,
        )
        x = self.mix(self.project(x) + self.face)
        index = (slots - 1).clamp_min(0)[..., None].expand(-1, -1, tokens.size(-1))
        weights = self.weights(tokens.gather(1, index), x, mass)
        update = self.out((x * weights[..., None]).sum(-2)).to(tokens.dtype)
        # Ordinary rollout has one plan per decision. The all-cuts diagnostic
        # can retain multiple continuations for an unresolved call.
        target = slots[..., None].expand_as(update)
        pooled = tokens.new_zeros(len(tokens), tokens.size(1) + 1, tokens.size(2))
        pooled.scatter_reduce_(1, target, update, "mean", include_self=False)
        return tokens + pooled[:, 1:]


class HandInput(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.legal = nn.Linear(3, width, bias=False)
        self.adapt = Adapter(width)

    @staticmethod
    def flags(choices):
        # Restrict pointers to playable slots. A fixed meld, an offer and an
        # equivalent masked copy are never themselves discard candidates.
        kind, declaration = choices[..., 0], choices[..., 1]
        ids = choices[..., 2:6]
        counts = kind.new_zeros(len(kind), PAD_HAND + 1, 3)
        facts = torch.stack(
            ((kind == 1) & (declaration != 1), (kind == 1) & (declaration == 1)), -1
        )
        counts[..., :2].scatter_add_(1, ids[..., :1].expand_as(facts), facts.long())
        member = ((kind >= 3) & (kind <= 7))[..., None].expand_as(ids)
        counts[..., 2].scatter_add_(1, ids.flatten(1), member.flatten(1).long())
        return counts[:, 1:] > 0

    def forward(self, tiles, choices):
        tags = self.legal(self.flags(choices).to(tiles.dtype))
        tags = nn.functional.pad(tags, (0, 0, 0, tiles.size(1) - PAD_HAND))
        return self.adapt(tiles + tags)


class Selection(NamedTuple):
    indices: torch.Tensor
    branches: torch.Tensor
    choices: torch.Tensor
    tags: torch.Tensor
    first: nn.TransformerEncoder
    value: torch.Tensor | None
    hand_input: HandInput
    draws: DrawEncoder
    plans: torch.Tensor
    slots: torch.Tensor
    state: torch.Tensor


def member_links(indices, pointers, slots):
    """Which physical hand slots does this option use? No averaging."""
    gather = (indices - 1).clamp_min(0)[..., None].expand(-1, -1, 4)
    ids = pointers.gather(1, gather)
    positions = torch.arange(1, slots + 1, device=ids.device)
    return (ids[..., None] == positions).any(-2) & (indices > 0)[..., None]


class Alternatives(nn.Module):
    """Joint board, hand and choices from layer one. Only the critic has a V query."""

    def __init__(self, width, heads, channels):
        super().__init__()
        self.project_in = self.project_out = nn.Identity()
        self.option = Adapter(width)
        self.board = Adapter(width)
        self.branch = nn.Embedding(3, width, padding_idx=0)
        self.action = nn.Embedding(channels + 1, width, padding_idx=0)
        # A learned relation per head. Neither force nor mask distant keys.
        self.member_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, decoder, tiles, pad, special, selection, table):
        (
            indices,
            branches,
            choices,
            tags,
            first,
            value,
            hand_input,
            draws,
            plans,
            slots,
            state,
        ) = selection
        # Run the adapter *after* local safety, neighbor counts, opponent
        # forecasts and per-discard evidence have joined the physical rows.
        tiles = hand_input(tiles, choices)
        n, k = tiles.size(1), indices.size(1)
        option_pad = indices == 0
        selected = (indices - 1).clamp_min(0)
        gather = selected[..., None].expand(-1, -1, tiles.size(-1))
        role = (indices == branches[:, :1]).long() + 2 * (
            indices == branches[:, 1:]
        ).long()
        options = self.option(
            special.gather(1, gather)
            + self.branch(role.masked_fill(option_pad, 0))
            + self.action(tags.gather(1, selected).masked_fill(option_pad, 0))
        )

        # Empty groups carry no mass. Padded queries are never visible as keys.
        def bias(mask):
            count = (~mask).sum(1, keepdim=True).clamp_min(1).to(table.bias.dtype)
            return (-count.log()).expand_as(mask).masked_fill(mask, -torch.inf)

        x = torch.cat((tiles, options), 1)
        priors = torch.cat((bias(pad), bias(option_pad)), 1)
        if value is not None:
            x = torch.cat((x, value.expand(len(x), 1, -1)), 1)
            priors = nn.functional.pad(priors, (0, 1))
        boundary = x.size(1)
        priors = torch.cat((priors, table.bias), 1)
        x = self.project_in(torch.cat((x, self.board(table.memory)), 1))
        relation = None
        if k:
            linked = member_links(indices, choices[..., 2:6], n)
            edges = nn.functional.pad(linked, (0, x.size(1) - n, n, x.size(1) - n - k))
            edges = edges | edges.transpose(1, 2)
            relation = (
                edges[:, None] * self.member_bias.to(priors.dtype)[None, :, None, None]
            ).flatten(0, 1)
        for layer in first.layers:
            x = table_context.read_prefix(layer, x, priors, x.size(1), mask=relation)
        x = first.norm(x)
        for completed, layer in enumerate(decoder.layers, start=1):
            if completed == draws.layer:
                decisions = draws(x[:, : n + k], plans, slots, state)
                x = torch.cat((decisions, x[:, n + k :]), 1)
            keep = boundary if completed == len(decoder.layers) else x.size(1)
            x = table_context.read_prefix(layer, x, priors, keep)
        x = self.project_out(x)
        # Row zero is the V query on the critic and an unused sentinel on
        # the actor. The fixed slot numbers are independent of option count.
        summary = x[:, -1:] if value is not None else torch.zeros_like(x[:, :1])
        full = torch.zeros_like(special).scatter_add(
            1, gather, x[:, n : n + k].masked_fill(option_pad[..., None], 0)
        )
        return decoder.norm(torch.cat((summary, x[:, :PAD_HAND], full), 1)), None


def declare_first(scores, response, choices, branches):
    """log p(declare | s) + log p(cut | s, declare) in engine action order.

    Preview IDs are 1-based. The discard previews themselves, and decisions
    without a riichi option, carry two zeros and bypass the gate.
    """
    active = branches[:, :1] > 0
    gate = response.gather(1, (branches - 1).clamp_min(0)).log_softmax(1)
    declare = choices[..., 1] == 1
    valid = choices[..., 0] == 1
    masks = torch.stack((valid & ~declare, valid & declare), 1)
    # Avoid logsumexp(-inf,...) even on non-discard rows in the minibatch.
    partitions = scores[:, None].masked_fill(~masks & active[..., None], -torch.inf)
    offsets = gate - partitions.logsumexp(-1)
    joint = scores + offsets.gather(1, declare.long())
    return torch.where(active, joint, scores)
