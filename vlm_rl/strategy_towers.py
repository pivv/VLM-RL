"""Object sets for state estimation and strategy-conditioned action selection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FiLM(nn.Module):
    """Feature-wise affine conditioning, shared over the token dimension."""

    def __init__(self, width):
        super().__init__()
        self.affine = nn.Linear(width, 2 * width)

    def forward(self, x, condition):
        scale, shift = self.affine(condition).unsqueeze(1).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class PlayerTower(nn.Module):
    """Condition each relative seat on the global state, then model relations."""

    def __init__(self, features, width, heads=8):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.film = FiLM(width)
        self.transformer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, players, padding, context):
        x = self.film(self.embed(players), context)
        x = self.transformer(x, src_key_padding_mask=padding)
        return self.norm(x).masked_fill(padding[..., None], 0)


class ObjectBlock(nn.Module):
    """Apply strategy FiLM, public context and self-attention in that order."""

    def __init__(self, width, heads, *, strategy, attend_players):
        super().__init__()
        self.film = FiLM(width) if strategy else None
        self.context = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.transformer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross = (
            nn.MultiheadAttention(width, heads, batch_first=True)
            if attend_players
            else None
        )

    def forward(self, x, mask, context, players, player_mask, g=None):
        if self.film is not None:
            x = self.film(x, g)
        c = context[:, None].expand_as(x)
        x = x + self.context(torch.cat((x, c), -1))
        if self.cross is not None:
            x = (
                x
                + self.cross(
                    x,
                    players,
                    players,
                    key_padding_mask=player_mask,
                    need_weights=False,
                )[0]
            )
        return self.transformer(x, src_key_padding_mask=mask)


class StrategyTowers(nn.Module):
    """All masks mark padding. The strategy slots are independent of the environment."""

    def __init__(self, width, slots, depth, *, heads=8, attend_players=True):
        super().__init__()
        if min(slots, depth, width) < 1 or width % heads:
            raise ValueError(
                "expected positive depth and slots, and width divisible by heads"
            )

        def tower(strategy):
            return nn.ModuleList(
                ObjectBlock(
                    width, heads, strategy=strategy, attend_players=attend_players
                )
                for _ in range(depth)
            )

        self.state_blocks = tower(False)
        self.actor_blocks = tower(True)
        self.state_norm = nn.LayerNorm(width)
        self.actor_norm = nn.LayerNorm(width)
        self.slots = nn.Parameter(torch.randn(slots, width))
        self.update = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1), nn.Sigmoid()
        )

    def strategy(self, state, mask, context):
        basis = self.slots + self.update(self.slots)
        slots = basis.expand(len(context), -1, -1)
        evidence = self.read(
            slots, state, state, key_padding_mask=mask, need_weights=False
        )[0]
        weights = self.gate(
            torch.cat((slots, evidence, context[:, None].expand_as(slots)), -1)
        )
        # Object attention affects only the gates. Preserve the learned basis.
        return (slots * weights).sum(1), weights.squeeze(-1)

    def forward(self, objects, mask, context, players, player_mask):
        state = objects
        for block in self.state_blocks:
            state = block(state, mask, context, players, player_mask)
        state = self.state_norm(state).masked_fill(mask[..., None], 0)
        critic = torch.cat((context, state.sum(1)), -1)
        g, gates = self.strategy(state, mask, context)
        # Restart from the input embeddings. Only the gate connects the two towers.
        actor = objects
        for block in self.actor_blocks:
            actor = block(actor, mask, context, players, player_mask, g)
        actor = self.actor_norm(actor).masked_fill(mask[..., None], 0)
        return actor.sum(1), critic, gates


class OneHotGate(nn.Module):
    """One strategy per observation, with an extra, opt-in teacher slot at 0."""

    def __init__(self, width, temperature):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("gate temperature must be finite and positive")
        self.temperature = temperature
        self.norm = nn.LayerNorm(width)
        self.key = nn.Linear(width, width, bias=False)
        self.teacher = nn.Parameter(torch.randn(1, width))
        self.register_buffer("ready", torch.tensor(False))

    def forward(self, queries, evidence, memory, padding, *, guided=False):
        # Preserve query identity, even if all queries read similar observations.
        strategies = self.norm(queries + evidence)
        pooled = memory.masked_fill(padding[..., None], 0).sum(1)
        key = F.normalize(self.key(pooled), dim=-1)
        scores = (strategies * key[:, None]).sum(-1)
        # A newly admitted teacher is not balanced with the regular routes.
        # Require a one-logit margin to limit takeover by a random initial query.
        teacher_score = scores[:, :1] - 1.0
        if guided:
            # Train only the demonstrated route and shared layers on guide steps.
            scores = torch.cat((teacher_score, scores[:, 1:].detach()), dim=1)
            logits = scores / self.temperature
            return strategies[:, :1], logits.log_softmax(-1)[:, 0]

        scores = torch.cat(
            (teacher_score.masked_fill(~self.ready, -torch.inf), scores[:, 1:]), dim=1
        )
        # No gate draw in either rollout or PPO replay. Temperature affects only
        # the surrogate derivative, not the executed action or its likelihood.
        soft = (scores / self.temperature).softmax(-1)
        hard = F.one_hot(scores.argmax(-1), scores.size(1)).to(soft.dtype)
        weights = hard + (soft - soft.detach())
        selected = (weights[..., None] * strategies).sum(1, keepdim=True)
        return selected, weights, scores, strategies

    def balance(self, scores, slots=None):
        # Only the autonomous slots compete for a share of the balancing target.
        # Compute hard frequency over the full update, not each trajectory.
        regular = scores[:, 1:]
        probs = (regular / self.temperature).softmax(-1)
        if slots is None:
            ids = regular.argmax(-1)
        else:
            ids = torch.as_tensor(slots, device=scores.device)
            ids = ids[ids > 0] - 1
            if not len(ids):
                return probs.sum() * 0
        freq = F.one_hot(ids, regular.size(1)).to(probs.dtype).mean(0)
        return regular.size(1) * (freq * probs.mean(0)).sum() - 1


class StrategyTransformer(nn.Module):
    """Separate policy and value backbones over the same set of state tokens.

    Token 0 summarizes the board. Only A gets a strategy token, after layer 1.
    Depth counts layers after insertion in A and all layers in B.
    """

    def __init__(self, width, slots, depth, *, heads=8, temperature=None):
        super().__init__()
        if min(width, slots, depth) < 1 or width % heads:
            raise ValueError(
                "expected positive depth and slots, width divisible by heads"
            )

        def layer():
            return nn.TransformerEncoderLayer(
                width,
                heads,
                4 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

        self.first = layer()
        self.state_norm = nn.LayerNorm(width)
        self.slots = nn.Parameter(torch.randn(slots, width))
        self.update = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.query_norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        if temperature is None:
            self.gate = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.GELU(),
                nn.Linear(width, 1),
                nn.Sigmoid(),
            )
        else:
            self.gate = OneHotGate(width, temperature)
        self.actor_blocks = nn.ModuleList(layer() for _ in range(depth))
        self.critic_blocks = nn.ModuleList(layer() for _ in range(depth))
        self.critic_norm = nn.LayerNorm(width)

    def route(self, state, padding, *, guided=False):
        slots = self.slots
        if isinstance(self.gate, OneHotGate):
            teacher = self.gate.teacher
            slots = torch.cat((teacher if guided else teacher.detach(), slots))
        queries = self.query_norm(slots + self.update(slots))
        queries = queries.expand(len(state), -1, -1)
        memory = self.state_norm(state)
        evidence = self.read(
            queries, memory, memory, key_padding_mask=padding, need_weights=False
        )[0]
        if isinstance(self.gate, OneHotGate):
            return self.gate(queries, evidence, memory, padding, guided=guided)
        # The observation controls how much of each learned strategy to use.
        weights = self.gate(torch.cat((queries, evidence), dim=-1))
        return (weights * queries).sum(1, keepdim=True), weights.squeeze(-1)

    def strategy(self, state, padding):
        return self.route(state, padding)[:2]

    def actor_tokens(self, state, padding, g):
        actor = torch.cat((g, state), dim=1)
        actor_padding = F.pad(padding, (1, 0), value=False)
        for layer in self.actor_blocks:
            actor = layer(actor, src_key_padding_mask=actor_padding)
        return actor, actor_padding

    def actor_state(self, state, padding, g):
        actor, _ = self.actor_tokens(state, padding, g)
        return actor[:, 0]

    def critic_state(self, tokens, padding):
        critic = tokens
        for layer in self.critic_blocks:
            critic = layer(critic, src_key_padding_mask=padding)
        # The actor head starts with LayerNorm. B has its own final norm.
        return self.critic_norm(critic[:, 0])

    def forward(self, tokens, padding):
        state = self.first(tokens, src_key_padding_mask=padding)
        g, gates = self.strategy(state, padding)
        actor = self.actor_state(state, padding, g)
        return actor, self.critic_state(tokens, padding), gates
