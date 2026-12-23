"""Optional readout for policies with variable sets of object-based candidates."""

import torch
from torch import nn


class GroupReadout(nn.Module):
    """Read each candidate's members, then relate candidates and the global state.

    The adapter supplies state [B,D], objects [B,H,D], group queries [B,G,D],
    nonnegative memberships [B,G,H] and action-to-group indices [B,A].
    Zero membership rows are padding. A real group may be temporarily unplayable.
    Indices 1..G select groups, 0 keeps the original action representation.
    The caller still masks illegal actions. No enumeration or rules live here.
    """

    def __init__(self, width, heads=8):
        super().__init__()
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.member_sum = nn.Linear(width, width, bias=False)
        self.mix = nn.TransformerEncoderLayer(
            width,
            heads,
            width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(width)
        self.actor = nn.Linear(width, width, bias=False)
        self.critic = nn.Linear(width, 1, bias=False)
        # Preserve the initial PPO distribution, value and opponent pool.
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.critic.weight)

    def encode_groups(self, state, objects, queries, members):
        members = members.to(objects.dtype)
        pad = ~members.bool().any(-1)
        # Multiplicity scales the unnormalized attention. Padded queries must
        # avoid an all -inf softmax, and their keys are excluded in the next layer.
        zero = members.eq(0)
        # Avoid log(0) in the autograd graph when memberships are learned.
        bias = members.masked_fill(zero, 1).log().masked_fill(zero, -torch.inf)
        bias = bias.masked_fill(pad.unsqueeze(-1), 0)
        read = self.read(
            queries + state[:, None],
            objects,
            objects,
            attn_mask=bias.repeat_interleave(self.read.num_heads, dim=0),
            need_weights=False,
        )[0]
        # Normalized attention alone can erase the number of identical objects.
        sets = queries + read + self.member_sum(members @ objects)
        seq = torch.cat((state[:, None], sets), dim=1)
        mask = nn.functional.pad(pad, (1, 0), value=False)
        return self.norm(self.mix(seq, src_key_padding_mask=mask)), pad

    def forward(self, state, objects, queries, members, indices):
        if queries.size(1) == 0:
            return state.new_zeros((*indices.shape, state.size(-1))), state.new_zeros(
                (len(state), 1)
            )
        tokens, pad = self.encode_groups(state, objects, queries, members)
        ids = indices.unsqueeze(-1)
        selected = tokens.gather(1, ids.expand(-1, -1, tokens.size(-1)))
        actor = self.actor(selected.masked_fill(ids.eq(0), 0))
        critic = self.critic(tokens[:, 0]).masked_fill(pad.all(1, keepdim=True), 0)
        return actor, critic


class LearnedGroupReadout(GroupReadout):
    """Soft, competing slots learned only through actor and critic gradients.

    This is a single assignment step. No hard partition, recurrent state or
    auxiliary reconstruction labels. Legal moves query the resulting slots.
    """

    def __init__(self, width, slots, heads=8):
        super().__init__(width, heads)
        self.slots = nn.Parameter(torch.randn(slots, width))
        self.query = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.key = nn.Linear(width, width)
        self.route = nn.MultiheadAttention(width, heads, batch_first=True)

    def assign(self, state, objects, padding):
        queries = self.query(self.slots + state[:, None])
        scores = queries @ self.key(objects).transpose(1, 2) / objects.size(-1) ** 0.5
        members = scores.softmax(dim=1).masked_fill(padding[:, None], 0)
        return queries, members

    def forward(self, state, objects, padding, actions):
        queries, members = self.assign(state, objects, padding)
        tokens, _ = self.encode_groups(state, objects, queries, members)
        sets = tokens[:, 1:]
        context = self.route(actions, sets, sets, need_weights=False)[0]
        return self.actor(context), self.critic(tokens[:, 0])


class ResidualStrategyReadout(nn.Module):
    """One shared strategy query, optionally preceded by a read per slot."""

    def __init__(self, width, slots, *, read_slots, heads=8):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(slots, width))
        self.update = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.gate = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, slots), nn.Sigmoid()
        )
        self.final_read = nn.MultiheadAttention(
            width, heads, batch_first=True, bias=False
        )
        self.slot_read = None
        if read_slots:
            # Keep common weights and the rollout RNG identical across both arms.
            with torch.random.fork_rng(devices=[]):
                self.slot_read = nn.MultiheadAttention(
                    width, heads, batch_first=True, bias=False
                )

    def strategies(self, context, objects, padding):
        # The identity path starts at the learned parameters, before adding context.
        delta = self.update(self.slots + context[:, None])
        if self.slot_read is not None:
            delta = (
                delta
                + self.slot_read(
                    delta,
                    objects,
                    objects,
                    key_padding_mask=padding,
                    need_weights=False,
                )[0]
            )
        return self.slots + delta

    def forward(self, context, objects, padding):
        groups = self.strategies(context, objects, padding)
        g = (self.gate(context).unsqueeze(-1) * groups).sum(dim=1)
        read = self.final_read(
            g[:, None], objects, objects, key_padding_mask=padding, need_weights=False
        )[0]
        # The actor applies LayerNorm to this residual once per state.
        return g[:, None] + read, g


class GatedGroupReadout(nn.Module):
    """Learn a gated strategy from objects, then optionally reread them per action."""

    def __init__(self, width, slots, *, reread, heads=8, strategy_hand=False):
        super().__init__()
        if slots < 1:
            raise ValueError("need at least one strategy slot")
        self.slots = nn.Parameter(torch.randn(slots, width))
        self.query = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, slots), nn.Sigmoid()
        )
        self.strategy_hand = strategy_hand
        self.action = nn.Sequential(
            nn.Linear((2 if strategy_hand else 3) * width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.reread = None
        if strategy_hand and reread:
            # An action can only change which card features are read.
            self.reread = nn.MultiheadAttention(
                width, heads, batch_first=True, bias=False
            )
        elif reread:
            # Match both the initial policy and the RNG state of the ablation.
            with torch.random.fork_rng(devices=[]):
                self.reread = nn.MultiheadAttention(width, heads, batch_first=True)
            nn.init.zeros_(self.reread.out_proj.weight)
            nn.init.zeros_(self.reread.out_proj.bias)

    def strategy(self, context, objects, padding):
        queries = self.query(self.slots + context[:, None])
        groups = self.read(
            queries, objects, objects, key_padding_mask=padding, need_weights=False
        )[0]
        # Independent gates. Multiple slots may contribute to the same decision.
        return (self.gate(context).unsqueeze(-1) * groups).sum(dim=1)

    def forward(self, context, objects, padding, actions):
        strategy = self.strategy(context, objects, padding)
        if self.strategy_hand:
            # No direct context, action residual or query residual in the actor input.
            g = strategy[:, None].expand_as(actions)
            read = torch.zeros_like(g)
            if self.reread is not None:
                query = self.action(torch.cat((actions, g), -1))
                read = self.reread(
                    query,
                    objects,
                    objects,
                    key_padding_mask=padding,
                    need_weights=False,
                )[0]
            return torch.cat((g, read), -1), strategy
        shared = torch.cat((context, strategy), -1)[:, None].expand(
            -1, actions.size(1), -1
        )
        queries = actions + self.action(torch.cat((actions, shared), -1))
        if self.reread is not None:
            queries = (
                queries
                + self.reread(
                    queries,
                    objects,
                    objects,
                    key_padding_mask=padding,
                    need_weights=False,
                )[0]
            )
        return queries, strategy
