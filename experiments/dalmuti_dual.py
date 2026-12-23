"""Dalmuti state tokens, dual backbones and an optional legality objective."""

import math
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn

from experiments.dalmuti import ACTIONS
from experiments.dalmuti_attention import MAX_HAND, uncontested_leader
from experiments.dalmuti_factors import ConditionalActor, Paths, action_paths
from experiments.dalmuti_submission import (
    SubmissionDecoder,
    Submissions,
    reply_candidates,
    submissions,
)
from vlm_rl.envs.dalmuti import JESTER
from vlm_rl.strategy_towers import PlayerTower, StrategyTowers, StrategyTransformer
from vlm_rl.transformer import DiscreteActorCritic

PLAYS = tuple(a for a in ACTIONS if a.kind in ("play", "pass"))
SETUP = tuple(a for a in ACTIONS if a.kind not in ("play", "pass"))
OUTPUT = {a: i for i, a in enumerate(PLAYS + SETUP)}
MAX_PLAYERS = 8
PLAYER_WIDTH = 10
GLOBAL_WIDTH = 12
COUNT_WIDTH = 2 * JESTER
BOARD_WIDTH = GLOBAL_WIDTH + COUNT_WIDTH


def projection(size, width):
    return nn.Sequential(
        nn.Linear(size, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width)
    )


class Inputs(NamedTuple):
    board: torch.Tensor
    players: torch.Tensor
    hand: torch.Tensor
    ids: torch.Tensor
    paths: Paths | None
    proposals: Submissions | None = None


def features(obs):
    """Keep only aggregate public counts. No event tokens, chronology or private counts in c."""
    n = len(obs.order)
    first = obs.choices[0]
    played = Counter(
        card
        for event in obs.history
        if event.action.kind == "play"
        for card in event.action.cards
    )
    board = [
        n / MAX_PLAYERS,
        obs.hand_number / obs.total_hands,
        1 / obs.total_hands,
        obs.table[0] / JESTER if obs.table else 0,
        len(obs.table) / 14,
        obs.table.count(JESTER) / 2,
        obs.passes / n,
        obs.stripped,
        first.kind == "tax" and len(first.cards) == 1,
        first.kind == "tax" and len(first.cards) == 2,
        first.kind in ("decline", "revolution"),
        sum(v > 0 for v in obs.sizes) / n,
    ]
    for r in range(1, JESTER + 1):
        total = 2 if r == JESTER else r
        if obs.stripped and n + 6 < r < JESTER:
            total = 0
        board.extend((total / 12, played[r] / 12))
    # Rotate the current play order (including revolutions) to start at self.
    # Finished players keep their relative seats and carry an inactive flag.
    offset = obs.order.index(obs.seat)
    holder = uncontested_leader(obs)
    players = [
        [
            1,
            s == obs.seat,
            i / (n - 1),
            obs.order.index(s) / (n - 1),
            obs.sizes[s] / MAX_HAND,
            obs.scores[s] / (obs.total_hands * (n - 1)),
            obs.sizes[s] > 0,
            s == obs.trick_leader,
            s == obs.last_player,
            s == holder,
        ]
        for i, s in enumerate(obs.order[offset:] + obs.order[:offset])
    ]
    players.extend([[0] * PLAYER_WIDTH] * (MAX_PLAYERS - n))
    # Identical copies have the same raw features. One-hot policies add local positions.
    hand = [
        [
            r,
            obs.hand.count(r) / 12,
            r == JESTER,
            obs.given.count(r) / 2,
            obs.received.count(r) / 2,
            played[r] / 12,
        ]
        for r in obs.hand
    ]
    return board, players, hand


class DualHandPolicy(DiscreteActorCritic):
    def __init__(
        self,
        *,
        width=32,
        layers=2,
        learned_slots=8,
        context="split",
        gate_temperature=1.0,
        balance_coef=0.01,
    ):
        super().__init__()
        if context not in ("concat", "split", "ab", "ste"):
            raise ValueError("expected concat, split, ab or ste")
        self.config = {
            "architecture": "dual",
            "width": width,
            "layers": layers,
            "learned_slots": learned_slots,
            "context": context,
        }
        self.ste = context == "ste"
        if self.ste:
            if not math.isfinite(balance_coef) or balance_coef < 0 or learned_slots < 2:
                raise ValueError(
                    "need a nonnegative balance weight and at least two slots"
                )
            self.config.update(
                gate_temperature=gate_temperature, balance_coef=balance_coef
            )
        self.ab = context in ("ab", "ste")
        public_width = GLOBAL_WIDTH if self.ab else BOARD_WIDTH
        if context == "concat":
            public_width += MAX_PLAYERS * PLAYER_WIDTH
        self.public = projection(public_width, width)
        self.rank = nn.Embedding(JESTER + 1, width, padding_idx=0)
        if self.ab:
            self.counts = projection(COUNT_WIDTH, width)
            self.relative_seat = nn.Parameter(torch.randn(MAX_PLAYERS, width) * 0.1)
            self.player = projection(PLAYER_WIDTH + width, width)
            self.card = projection(width + 6, width)
            self.towers = StrategyTransformer(
                width,
                learned_slots,
                layers,
                temperature=gate_temperature if self.ste else None,
            )
        else:
            self.card = nn.Linear(5, width)
            self.towers = StrategyTowers(
                width, learned_slots, layers, attend_players=context == "split"
            )
        self.critic = nn.Linear(width if self.ab else 2 * width, 1)
        nn.init.orthogonal_(self.critic.weight, gain=0.05)
        nn.init.zeros_(self.critic.bias)
        self.actor = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()
        )
        self.setup = nn.Linear(width, len(SETUP))
        self.conditional = ConditionalActor(width, "balanced")
        self.decoder = None
        for head in (self.setup, self.conditional.heads):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        if not self.ab:
            self.player = (
                PlayerTower(PLAYER_WIDTH, width) if context == "split" else None
            )
        if self.ste:
            # Shared across printed ranks, including both jesters.
            self.copy_position = nn.Embedding(12, width)
            nn.init.normal_(self.copy_position.weight, std=0.1)
        # Complete action tree for the auxiliary loss, independent of the observed hand.
        full = action_paths(
            [SimpleNamespace(choices=PLAYS)], "rank-first", len(PLAYS), "cpu"
        )
        for field, x in zip(Paths._fields, full, strict=True):
            self.register_buffer("full_" + field, x, persistent=False)
        self.register_buffer(
            "setup_size", torch.tensor([len(a.cards) for a in SETUP]), persistent=False
        )

    def _inputs(self, observations):
        device = self.rank.weight.device
        boards, players, hands = zip(*(features(o) for o in observations), strict=True)
        size = max(map(len, hands))
        actions = max(len(o.choices) for o in observations)
        for h in hands:
            h.extend([[0] * 6] * (size - len(h)))
        ids = [
            [OUTPUT[a] for a in o.choices] + [-1] * (actions - len(o.choices))
            for o in observations
        ]
        return Inputs(
            *(
                torch.tensor(rows, device=device, dtype=torch.float32)
                for rows in (boards, players, hands)
            ),
            torch.tensor(ids, device=device),
            action_paths(observations, "rank-first", actions, device)
            if self.decoder is None
            else None,
            submissions(observations, size, actions, device)
            if self.decoder is not None
            else None,
        )

    def global_context(self, inputs):
        if self.ab:
            return self.public(inputs.board[:, :GLOBAL_WIDTH])
        if self.player is not None:
            return self.public(inputs.board)
        return self.public(torch.cat((inputs.board, inputs.players.flatten(1)), -1))

    def state_tokens(self, inputs):
        """A and B share only the four input projections and rank embedding."""
        counts = inputs.board[:, GLOBAL_WIDTH:]
        ranks = inputs.hand[..., 0].long()
        # Board counts alternate deck totals and public plays for each rank.
        # Card features already include copies held and public plays of this rank.
        totals = counts[:, ::2].gather(1, (ranks - 1).clamp_min(0))
        cards = torch.cat(
            (self.rank(ranks), inputs.hand[..., 1:], totals[..., None]), -1
        )
        # Positions are local to the player table. Never index by the absolute
        # seat ID, the combined sequence position or the number of hand cards.
        seats = self.relative_seat.expand(len(inputs.players), -1, -1)
        players = self.player(torch.cat((inputs.players, seats), dim=-1))
        hand = self.card(cards)
        if self.ste:
            # Each rank with n copies always contributes the same set 0..n-1.
            # Reordering a hand only permutes the resulting tokens.
            seen = nn.functional.one_hot(ranks, JESTER + 1).cumsum(1)
            index = seen.gather(2, ranks[..., None]).squeeze(-1) - 1
            hand = hand + self.copy_position(index.masked_fill(ranks.eq(0), 0))
        tokens = torch.cat(
            (
                self.global_context(inputs)[:, None],
                self.counts(counts)[:, None],
                players,
                hand,
            ),
            dim=1,
        )
        padding = torch.cat((inputs.players[..., 0].eq(0), ranks.eq(0)), dim=1)
        padding = nn.functional.pad(padding, (2, 0), value=False)
        return tokens.masked_fill(padding[..., None], 0), padding

    def encode(self, inputs):
        """Expose the critic's state representation to replay and novelty probes."""
        return self.representations(inputs)[1]

    def representations(self, inputs):
        if self.ab:
            return self.towers(*self.state_tokens(inputs))
        c = self.global_context(inputs)
        players = inputs.players
        pad = players[..., 0].eq(0)
        if self.player is not None:
            players = self.player(players, pad, c)
        ranks = inputs.hand[..., 0].long()
        hand = self.rank(ranks) + self.card(inputs.hand[..., 1:])
        return self.towers(hand, ranks.eq(0), c, players, pad)

    def actor_output(self, state, padding, g):
        if self.decoder is not None:
            memory = self.towers.actor_tokens(state, padding, g)
            if self.decoder.film is not None:
                return (*memory, g[:, 0])
            return memory
        return self.towers.actor_state(state, padding, g)

    def action_scores(self, actor, inputs):
        hidden = self.actor(actor if self.decoder is None else actor[0][:, 0])
        ids = inputs.ids
        flat = self.setup(hidden).gather(1, (ids - len(PLAYS)).clamp_min(0))
        if self.decoder is not None:
            play = self.decoder(inputs.proposals, *actor)
            return torch.where(ids < len(PLAYS), play, flat).masked_fill(
                ids < 0, -torch.inf
            )
        flat = flat.masked_fill(ids < len(PLAYS), 0)
        scores = self.conditional(hidden[:, None], flat, inputs.paths)
        return scores.masked_fill(ids < 0, -torch.inf)

    def forward(self, inputs):
        actor, critic, _ = self.representations(inputs)
        return self.action_scores(actor, inputs), self.critic(critic).squeeze(-1)

    def routing(self, observations):
        tokens, pad = self.state_tokens(self._inputs(observations))
        state = self.towers.first(tokens, src_key_padding_mask=pad)
        return self.towers.route(state, pad)[2]

    def routing_loss(self, observations, *, slots=None):
        if not self.ste or not self.config["balance_coef"]:
            return None
        scores = self.routing(observations)
        return self.config["balance_coef"] * self.towers.gate.balance(scores, slots)

    @torch.no_grad()
    def route_metrics(self, observations, *, slots=None):
        # Recompute under the unmodified rollout policy. Skip forced moves.
        obs = [o for o in observations if len(o.choices) > 1]
        if not obs:
            return {"decisions": 0}
        scores = torch.cat(
            [self.routing(obs[i : i + 128]) for i in range(0, len(obs), 128)]
        )
        probs = (scores / self.towers.gate.temperature).softmax(-1)
        ids = scores.argmax(-1)
        if slots is not None:
            ids = torch.tensor(
                [
                    s
                    for o, s in zip(observations, slots, strict=True)
                    if len(o.choices) > 1
                ],
                device=scores.device,
            )
        counts = ids.bincount(minlength=scores.size(1))
        fractions = counts.float() / len(obs)
        return {
            "decisions": len(obs),
            "counts": counts.tolist(),
            "soft_mass": probs.mean(0).tolist(),
            "confidence": float(probs.max(1).values.mean()),
            "effective_slots": float(
                (-torch.special.xlogy(fractions, fractions).sum()).exp()
            ),
            "unused_regular": int((counts[1:] == 0).sum()),
        }

    def guided_log_prob(self, observations, actions):
        if not self.ste:
            return self.evaluate(observations, actions)[0]
        inputs = self._inputs(observations)
        tokens, pad = self.state_tokens(inputs)
        state = self.towers.first(tokens, src_key_padding_mask=pad)
        g, route_lp = self.towers.route(state, pad, guided=True)
        actor = self.actor_output(state, pad, g)
        scores = self.action_scores(actor, inputs)
        action_lp = torch.distributions.Categorical(logits=scores).log_prob(
            torch.as_tensor(actions, device=scores.device)
        )
        # Auxiliary cross-entropy for accepted teacher moves only, never a PPO ratio.
        return action_lp + 0.1 * route_lp

    def after_update(self):
        if self.ste:
            gate = self.towers.gate
            if gate.teacher.grad is not None:
                gate.ready.fill_(True)

    def legal_log_mass(self, inputs):
        """Log probability of the legal set before applying state-specific masks."""
        actor, _, _ = self.representations(inputs)
        return self._legal_log_mass(actor, inputs)

    def _legal_log_mass(self, actor, inputs):
        hidden = self.actor(actor)
        full = Paths(
            *(
                getattr(self, "full_" + k).expand(len(hidden), -1, -1)
                if k != "active"
                else self.full_active.expand(len(hidden), -1)
                for k in Paths._fields
            )
        )
        raw = self.conditional(
            hidden[:, None], hidden.new_zeros(len(hidden), len(PLAYS)), full
        )
        # Tax with one/two cards and revolution are separate decision phases.
        ids = inputs.ids
        phase = self.setup_size[(ids[:, 0] - len(PLAYS)).clamp_min(0)]
        setup = self.setup(hidden).masked_fill(
            self.setup_size != phase[:, None], -torch.inf
        )
        logp = torch.cat((raw, setup.log_softmax(1)), 1)
        chosen = logp.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, -torch.inf)
        return chosen.logsumexp(1)

    def invalid_loss(self, observations):
        return -self.legal_log_mass(self._inputs(observations)).mean()


class SampledHandPolicy(DualHandPolicy):
    """The same parameters as STE. PPO sees a categorical strategy and a conditional move."""

    def __init__(self, *, decoder_layers=0, strategy_film=False, **kwargs):
        super().__init__(context="ste", **kwargs)
        self._epsilon = 0.0
        self.config["context"] = "sample"
        if decoder_layers < 0:
            raise ValueError("decoder_layers must be nonnegative")
        if strategy_film and not decoder_layers:
            raise ValueError("strategy FiLM requires a submission decoder")
        if decoder_layers:
            # Preserve the seed and initialization of every shared module.
            self.conditional = None
            self.decoder = SubmissionDecoder(
                self.config["width"], decoder_layers, strategy_film=strategy_film
            )
            self.config["decoder_layers"] = decoder_layers
            if strategy_film:
                self.config["strategy_film"] = True

    def _routes(self, inputs):
        tokens, pad = self.state_tokens(inputs)
        state = self.towers.first(tokens, src_key_padding_mask=pad)
        # Ignore the STE output. Selection below is discrete with no surrogate gradient.
        _, _, scores, candidates = self.towers.route(state, pad)
        gate = torch.distributions.Categorical(
            logits=scores / self.towers.gate.temperature
        )
        return tokens, pad, state, gate, candidates

    def _conditional(self, routes, slots):
        _, pad, state, _, candidates = routes
        ids = torch.as_tensor(slots, device=state.device)
        selected = candidates[torch.arange(len(state), device=state.device), ids]
        return self.actor_output(state, pad, selected[:, None])

    @contextmanager
    def exploration(self, epsilon):
        """Use the same legal mixture for rollout and every replay of this PPO batch."""
        if not 0 <= epsilon < 1:
            raise ValueError("epsilon must be in [0, 1)")
        previous, self._epsilon = self._epsilon, epsilon
        try:
            yield
        finally:
            self._epsilon = previous

    def _move_logits(self, scores, ids):
        if not self._epsilon:
            return scores
        valid = ids.ge(0)
        counts = valid.sum(1, keepdim=True)
        mix = ids[:, :1].lt(len(PLAYS)) & counts.gt(1)
        # Only mix legal play/pass choices, conditional on the sampled strategy.
        # Keep the uniform term finite on padding until after logaddexp.
        mixed = torch.logaddexp(
            scores.log_softmax(1) + math.log1p(-self._epsilon),
            math.log(self._epsilon) - counts.to(scores.dtype).log(),
        )
        return torch.where(mix, mixed, scores).masked_fill(~valid, -torch.inf)

    def _joint(self, inputs, slots=None):
        routes = self._routes(inputs)
        tokens, pad, _, gate, _ = routes
        if slots is None:
            slots = gate.sample()
        else:
            slots = torch.as_tensor(slots, device=tokens.device)
        actor = self._conditional(routes, slots)
        scores = self.action_scores(actor, inputs)
        move = torch.distributions.Categorical(
            logits=self._move_logits(scores, inputs.ids)
        )
        value = self.critic(self.towers.critic_state(tokens, pad)).squeeze(-1)
        return slots, gate.log_prob(slots), move, value

    @torch.no_grad()
    def act_routed_batch(self, observations):
        slots, route_lp, move, value = self._joint(self._inputs(observations))
        actions = move.sample()
        joint = route_lp + move.log_prob(actions)
        return list(
            zip(
                actions.tolist(),
                joint.tolist(),
                value.tolist(),
                slots.tolist(),
                strict=True,
            )
        )

    def evaluate_routed(self, observations, actions, slots):
        _, route_lp, move, value = self._joint(self._inputs(observations), slots)
        actions = torch.as_tensor(actions, device=value.device)
        # Same conditional move entropy as STE. No extra gate entropy bonus.
        return route_lp + move.log_prob(actions), value, move.entropy()

    def reply_legality_loss(self, observations, slots):
        """Negative log valid submission mass before table masking, averaged over PPO steps.

        No pass logit, no epsilon, no reward change. Condition on the recorded
        strategy. Only replies with a legal non-pass alternative contribute.
        """
        if self.decoder is None:
            raise ValueError("reply legality requires a submission decoder")
        replies = [
            (obs, slot)
            for obs, slot in zip(observations, slots, strict=True)
            if obs.table and len(obs.choices) > 1
        ]
        if not replies:
            return self.rank.weight.new_zeros(())
        full = [reply_candidates(obs) for obs, _ in replies]
        inputs = self._inputs(full)
        allowed = []
        for (obs, _), row in zip(replies, full, strict=True):
            valid = set(obs.choices)
            allowed.append(
                [a in valid for a in row.choices]
                + [False] * (inputs.ids.size(1) - len(row.choices))
            )
        memory = self._conditional(self._routes(inputs), [slot for _, slot in replies])
        scores = self.action_scores(memory, inputs)
        mask = torch.tensor(allowed, device=scores.device)
        valid_scores = scores.masked_fill(~mask, -torch.inf)
        return (scores.logsumexp(1) - valid_scores.logsumexp(1)).sum() / len(
            observations
        )

    def sampled_logits(self, observations, rngs):
        """One independent gate draw per table using its restorable RNG."""
        inputs = self._inputs(observations)
        routes = self._routes(inputs)
        slots = [
            rng.choices(range(len(p)), p)[0]
            for rng, p in zip(rngs, routes[3].probs.tolist(), strict=True)
        ]
        return self.action_scores(self._conditional(routes, slots), inputs)

    def forward(self, inputs):
        # Consumers with no slot (e.g. action-only probes) need the exact marginal.
        routes = self._routes(inputs)
        tokens, pad, state, gate, candidates = routes
        logits = []
        for g in candidates.unbind(1):
            actor = self.actor_output(state, pad, g[:, None])
            logits.append(self.action_scores(actor, inputs).log_softmax(-1))
        valid = inputs.ids >= 0
        conditional = torch.stack(logits, 1).masked_fill(~valid[:, None], 0)
        marginal = (gate.logits[:, :, None] + conditional).logsumexp(1)
        value = self.critic(self.towers.critic_state(tokens, pad)).squeeze(-1)
        return marginal.masked_fill(~valid, -torch.inf), value

    def legal_log_mass(self, inputs):
        if self.decoder is not None:
            raise ValueError("full-deck legality loss is undefined for hand queries")
        routes = self._routes(inputs)
        _, pad, state, gate, candidates = routes
        masses = [
            self._legal_log_mass(
                self.towers.actor_state(state, pad, g[:, None]), inputs
            )
            for g in candidates.unbind(1)
        ]
        return (gate.logits + torch.stack(masses, 1)).logsumexp(1)
