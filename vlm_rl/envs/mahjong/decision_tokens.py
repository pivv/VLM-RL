"""WU. Keep one row for each legal alternative without making it a physical tile."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import (
    call_preview,
    draw_recovery,
    latency,
    table_context,
    wu_fast,
    yaku_distance,
)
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


def pack(batch, host_choices, choices, outcomes):
    """Build one-based decision slots with the existing device tensors.

    The host validates variable-length episode records and determines the
    padded sizes. All parent lookups and special-token routing are batched,
    without reading a tensor back from the GPU.
    """
    width, arrays = host_pack(batch, host_choices, outcomes.size(1))
    tensors = (torch.as_tensor(a, device=choices.device) for a in arrays)
    return route(choices, outcomes, width, *tensors)


def host_pack(batch, host_choices, outcome_count):
    n, actions = host_choices.shape[:2]
    risks = np.zeros((n, actions, call_preview.RISK_WIDTH), np.float32)
    branches = np.zeros((n, 2), np.int64)
    capacity = max(
        len(o.choice_draws) + int(o.declaration_cuts is not None)
        if o.choice_draws is not None
        else 0
        for o in batch
    )
    plans = np.zeros((n, capacity, 34, 4), np.int16)
    ends = np.zeros((n, capacity), np.int64)
    ippatsu = np.zeros((n, outcome_count, 2), np.int16)
    for i, obs in enumerate(batch):
        rows = obs.choice_draws
        if rows is None or not len(rows) or rows[-1, 0] != len(obs.outcomes):
            raise ValueError("missing WU continuation draw tables")
        ends[i, : len(rows)] = rows[:, 0]
        plans[i, : len(rows)] = rows[:, 1:].reshape(-1, 34, 4)
        if obs.ippatsu_quotes is None or obs.ippatsu_quotes.shape != (
            len(obs.outcomes),
            2,
        ):
            raise ValueError("missing WU ippatsu quotes")
        ippatsu[i, : len(obs.outcomes)] = obs.ippatsu_quotes
        if obs.followup_risk is not None:
            if obs.followup_risk.shape not in (
                (len(obs.choices), call_preview.RISK_WIDTH),
                (len(obs.choices), 13),
            ):
                raise ValueError("invalid WU continuation risks")
            risks[i, : len(obs.choices), : obs.followup_risk.shape[1]] = (
                obs.followup_risk
            )
        if obs.declaration_cuts is not None:
            pair = np.asarray(obs.declaration_cuts, dtype=np.int64) - 1
            if (
                pair.shape != (2,)
                or (pair < 0).any()
                or (pair >= len(obs.choices)).any()
                or (obs.choices[pair, 0] != 1).any()
                or obs.choices[pair[0], 1] == 1
                or obs.choices[pair[1], 1] != 1
            ):
                raise ValueError("invalid WU decline and riichi discard pair")
            branches[i] = obs.declaration_cuts
            # Declining and the ordinary cut read identical draw facts, but
            # each has its own contextual query. Only declaration lanes do this.
            parents = obs.outcomes[rows[:, 0] - 1, yaku_distance.PARENT]
            (cut,) = np.flatnonzero(parents == pair[0] + 1)
            plans[i, len(rows)] = plans[i, cut]
    if np.any(ends[:, 0] < 1) or np.any(
        (ends[:, 1:] != 0) & (ends[:, 1:] <= ends[:, :-1])
    ):
        raise ValueError("invalid WU continuation boundaries")
    kind, declaration = host_choices[:, :, :2].transpose(2, 0, 1)
    counts = np.count_nonzero((kind > 1) | ((kind == 1) & (declaration == 1)), axis=1)
    width = int((counts + (branches[:, 0] != 0)).max())
    return width, (risks, plans, ends, branches, ippatsu)


def route(choices, outcomes, width, risks, plans, ends, branches, ippatsu):
    device = choices.device
    n, actions = choices.shape[:2]
    capacity = plans.shape[1]
    active = ends > 0
    parents = outcomes[:, :, yaku_distance.PARENT].gather(1, (ends - 1).clamp_min(0))
    targets = choices[:, :, 2]
    if width:
        kind, declaration = choices[:, :, 0], choices[:, :, 1]
        special = (kind > 1) | ((kind == 1) & (declaration == 1))
        order = special.long().cumsum(1)
        # (n, actions+1) reserves column zero for the padding sentinel.
        indices = choices.new_zeros((n, actions + 1))
        ids = torch.arange(1, actions + 1, device=device)
        indices.scatter_(1, order.masked_fill(~special, 0), ids * special)
        indices.scatter_(
            1, (order[:, -1:] + 1).masked_fill(branches[:, :1] == 0, 0), branches[:, :1]
        )
        indices = indices[:, 1 : width + 1]
        targets = torch.where(special, table_context.HAND_CAPACITY + order, targets)
    else:
        indices = choices.new_zeros((n, 0))
    slots = targets.gather(1, (parents - 1).clamp_min(0)).masked_fill(~active, 0)
    if width:
        decline = (branches[:, :1] > 0) & (
            torch.arange(capacity, device=device) == active.sum(1, keepdim=True)
        )
        slots = torch.where(
            decline, table_context.HAND_CAPACITY + order[:, -1:] + 1, slots
        )
    return risks, indices, plans, slots, branches, ippatsu


def _upgrade_switch(module, state, prefix, *args):
    key = prefix + "switch.weight"
    if key in state and state[key].size(1) == 2:
        state[key] = nn.functional.pad(state[key], (0, 4))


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

    def enable_prices(self):
        # Extend the existing two wait-change columns once. No extra projection.
        self.switch.weight = nn.Parameter(
            nn.functional.pad(self.switch.weight.detach(), (0, 4))
        )
        self.switch.in_features = 6
        self.register_load_state_dict_pre_hook(_upgrade_switch)

    def weights(self, tokens, faces, mass):
        q = self.query(nn.functional.layer_norm(tokens, (tokens.size(-1),)))
        keys = nn.functional.layer_norm(faces, (faces.size(-1),))
        scores = (keys * q[..., None, :-1]).sum(-1) * (faces.size(-1) ** -0.5)
        # Normalize the observable prior *before* gating. The whole set can
        # stay closed, and a lone unseen copy retains its small prior.
        prior = mass / mass.sum(-1, keepdim=True).clamp_min(0.25)
        return prior * torch.sigmoid(scores + q[..., -1:])

    @latency.component("draw_encoder")
    def forward(
        self, tokens, plans, slots, state, details=None, *, stock=None, passage=None
    ):
        # Same candidate outcomes in both towers. Only the central critic
        # can remove draws fully accounted for by the other concealed hands.
        left = (1 - state[:, 54:88]).clamp(0, 1) if stock is None else stock
        available = left[:, None]
        valid = (plans[..., 3] & 1) != 0
        mass = available * valid
        x = draw_recovery.draw_features(plans, mass)
        x = self.project(x) + self.face
        if details is not None:
            from . import wu_routes

            x = x + self.details(wu_routes.draw_bits(details).to(x.dtype))
        if hasattr(self, "switch"):
            flags = plans[..., 3]
            changes = torch.stack(((flags & 128) != 0, (flags & 256) != 0), -1)
            if self.switch.in_features == 6:
                values, fraction = draw_recovery.price_features(plans, state)
                changes = torch.cat((changes, values, fraction.expand_as(values)), -1)
            x = x + self.switch(changes.to(x.dtype))
        if passage is not None:
            # Present evidence can inform the gate, never the future draw mass.
            x = x + passage[:, None]
        x = self.mix(x)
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
    central: bool = False
    stock: torch.Tensor | None = None
    passage: torch.Tensor | None = None
    latent: torch.Tensor | None = None
    route_draws: torch.Tensor | None = None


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
            central,
            stock,
            passage,
            latent,
            route_draws,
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
        board = self.board(table.memory)
        if latent is not None:
            board = board + latent.to(board.dtype)
        x = self.project_in(torch.cat((x, board), 1))
        relation = None
        flash = wu_fast.fused(x)
        if k:
            linked = member_links(indices, choices[..., 2:6], n)
            if flash:
                relation = wu_fast.member_factors(linked, self.member_bias, x.size(1))
            else:
                edges = nn.functional.pad(
                    linked, (0, x.size(1) - n, n, x.size(1) - n - k)
                )
                edges = edges | edges.transpose(1, 2)
                relation = (
                    edges[:, None]
                    * self.member_bias.to(priors.dtype)[None, :, None, None]
                ).flatten(0, 1)

        suffixes = {} if flash else None

        def block(layer, tokens, keep, mask=None):
            if flash:
                return wu_fast.block(
                    layer, tokens, priors, keep, mask, suffixes=suffixes
                )
            with wu_fast.precision(tokens):
                return table_context.read_prefix(layer, tokens, priors, keep, mask=mask)

        for layer in first.layers:
            x = block(layer, x, x.size(1), relation)
        x = first.norm(x)
        for completed, layer in enumerate(decoder.layers, start=1):
            if completed == draws.layer:
                decisions = draws(
                    x[:, : n + k],
                    plans,
                    slots,
                    state,
                    route_draws,
                    stock=stock,
                    passage=passage,
                )
                x = torch.cat((decisions, x[:, n + k :]), 1)
            # The extra queries are already present. Only keep their final
            # outputs for the shared, seat-conditioned Q readout.
            keep = (
                (boundary + 5 * central)
                if completed == len(decoder.layers)
                else x.size(1)
            )
            x = block(layer, x, keep)
        x = self.project_out(x)
        # Row zero is the V query on the critic and an unused sentinel on
        # the actor. The fixed slot numbers are independent of option count.
        summary = (
            x[:, boundary - 1 : boundary]
            if value is not None
            else torch.zeros_like(x[:, :1])
        )
        seats = decoder.norm(x[:, boundary + 1 : boundary + 5]) if central else None
        full = torch.zeros_like(special).scatter_add(
            1, gather, x[:, n : n + k].masked_fill(option_pad[..., None], 0)
        )
        return decoder.norm(torch.cat((summary, x[:, :PAD_HAND], full), 1)), seats


def action_rows(encoded, choices):
    """Align final decision tokens to engine actions in both WU towers.

    A normal discard (including declining riichi) is a physical hand row.
    Declarations and all non-discard actions have their own option row.
    """
    kind = choices[..., 0]
    throw = (kind == 1) & (choices[..., 1] != 1)
    held = encoded.gather(1, choices[..., 2, None].expand(-1, -1, encoded.size(-1)))
    return torch.where(throw[..., None], held, encoded[:, -kind.size(1) :])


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
