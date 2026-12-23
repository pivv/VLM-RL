"""State encoders with the same public data and legal-action queries."""

import numpy as np
import torch
from torch import nn

from experiments.dalmuti import ACTIONS
from experiments.dalmuti_factors import ORDERS, PRIORS, ConditionalActor, action_paths
from experiments.dalmuti_groups import GroupAttention, group_batch
from vlm_rl.envs.dalmuti import JESTER
from vlm_rl.group_attention import (
    GatedGroupReadout,
    LearnedGroupReadout,
    ResidualStrategyReadout,
)
from vlm_rl.transformer import DiscreteActorCritic

# rank, second tax rank, relative seat, type, time, 16 numerical features
GAME, PLAYER, COUNT, HAND, TABLE, PLAY, PASS, REVOLT, DECLINE, TAX, SUBMIT = range(
    1, 12
)
KINDS = {
    "pass": PASS,
    "revolution": REVOLT,
    "decline": DECLINE,
    "tax": TAX,
    "play": SUBMIT,
}
MAX_HAND = 20
HAND_POOL_MODES = ("none", "actor", "critic", "both")
# One state-level output per tax/revolution choice. Play/pass use the conditional tree.
SETUP_ID = {
    a: i
    for i, a in enumerate(
        (a for a in ACTIONS if a.kind not in ("play", "pass")), start=1
    )
}


def play_context(obs):
    """Per physical rank. Leading allows a range, following requires one size."""
    options = [[] for _ in range(14)]
    for a in obs.choices:
        if a.kind == "play":
            for r in set(a.cards):
                options[r].append(a.cards)
    last = [0] * 14
    turn = 0
    for e in obs.history:
        if e.action.kind == "play":
            turn += 1
            for r in e.action.cards:
                last[r] = turn
    context = {}
    for r in range(1, 14):
        sets = options[r]
        sizes = {len(cards) for cards in sets}
        context[r] = (
            bool(sets),
            len(obs.table) / 14,
            min(sizes, default=0) / 14,
            max(sizes, default=0) / 14,
            min((cards.count(JESTER) for cards in sets), default=0) / 2,
            max((cards.count(r) for cards in sets), default=0) / 12,
            1 / (1 + turn - last[r]) if last[r] else 0,
        )
    return context


def uncontested_leader(obs):
    """Who leads if nobody beats the current set, including a finisher's set."""
    if not obs.table:
        return obs.seat if obs.choices and obs.choices[0].kind == "play" else None
    i = obs.order.index(obs.last_player)
    return next((s for s in obs.order[i:] + obs.order[:i] if obs.sizes[s]), None)


def encode_rows(obs, *, play_features=False, seat_features=False, output_ids=False):
    """Build from the acting seat's observation only. Zero IDs denote padding."""
    n = len(obs.order)
    offset = obs.order.index(obs.seat)
    seats = obs.order[offset:] + obs.order[:offset]
    relative = {s: i + 1 for i, s in enumerate(seats)}
    counts = [[0] * 8 for _ in range(14)]
    # Reconstruct the public hand sizes before the first play. Taxes always
    # exchange equal numbers. Never use server-only hands or future passes.
    sizes = list(obs.sizes)
    for e in obs.history:
        sizes[e.player] += len(e.action.cards)
    active, passes, previous, previous_out = n, 0, 0, False
    events = []
    opener = None
    for e in obs.history:
        who = relative[e.player]
        if e.action.kind == "pass":
            # One bit per relative seat, in the numerical block of the set.
            events[-1][5 + who - 1] = 1
            passes += 1
        elif e.action.kind == "play":
            cards = e.action.cards
            for r in cards:
                counts[r][who - 1] += 1
            lead = not events or passes == active - int(not previous_out)
            if lead:
                opener = e.player
            sizes[e.player] -= len(cards)
            events.append(
                [
                    cards[0],
                    0,
                    who,
                    PLAY,
                    len(events) + 1,
                    *([0] * 8),
                    len(cards) / 14,
                    cards.count(13) / 2,
                    sizes[e.player] / MAX_HAND,
                    int(lead),
                    0 if lead else previous / 13,
                ]
            )
            passes, previous, previous_out = 0, cards[0], sizes[e.player] == 0
            active -= int(previous_out)
    table = [
        obs.table[0] if obs.table else 0,
        0,
        relative.get(obs.last_player, 0),
        TABLE,
        0,
        len(obs.table) / 14,
        obs.table.count(13) / 2,
        obs.passes / n,
    ]
    game = [
        0,
        0,
        1,
        GAME,
        0,
        n / 8,
        obs.hand_number / obs.total_hands,
        1 / obs.total_hands,
        obs.choices[0].kind == "tax",
        obs.choices[0].kind == "decline",
        bool(obs.history and obs.history[0].action.kind == "revolution"),
    ]
    players = [
        [
            0,
            0,
            relative[s],
            PLAYER,
            0,
            obs.order.index(s) / (n - 1),
            obs.sizes[s] / MAX_HAND,
            obs.scores[s] / (obs.total_hands * (n - 1)),
            s == obs.seat,
            s == obs.last_player,
            s in obs.finished,
        ]
        for s in seats
    ]
    if seat_features:
        # Historical observations from earlier checkpoints lack trick_leader.
        holder = uncontested_leader(obs)
        opener = (
            obs.trick_leader
            if obs.trick_leader is not None
            else (opener if obs.table else holder)
        )
        game.extend((active / n, opener == obs.seat, holder == obs.seat))
        for row, s in zip(players, seats, strict=True):
            row.extend((obs.sizes[s] > 0, s == opener, s == holder))
    ranks = []
    for r in range(1, 14):
        total = 2 if r == 13 else r
        if obs.stripped and n + 6 < r < 13:
            total = 0
        mine, played = obs.hand.count(r), sum(counts[r])
        ranks.append(
            [
                r,
                0,
                0,
                COUNT,
                0,
                total / 12,
                mine / 12,
                played / 12,
                (total - mine - played) / 12,
                obs.given.count(r) / 2,
                obs.received.count(r) / 2,
                *[v / 12 for v in counts[r]],
            ]
        )
    hand = [[r, 0, 1, HAND, 0, obs.hand.count(r) / 12] for r in obs.hand]
    if play_features:
        context = play_context(obs)
        for row in hand:
            r = row[0]
            row.extend(context[r])
            # Unknown cards of this rank and total publicly played.
            row.extend(ranks[r - 1][7:9])
        for row in ranks:
            playable, *_, recent = context[row[0]]
            row.extend((playable, recent))
        for row in events:
            # Connect the historic anchor rank to current legal responses.
            row.extend((context[row[0]][0], row[0] == table[0] and bool(obs.table)))
        table.extend(
            (
                not obs.table and obs.choices[0].kind == "play",
                sum(int(c[0]) for c in context.values()) / 13,
            )
        )
    if output_ids:
        actions = [[SETUP_ID.get(a, 0), 0, 0, KINDS[a.kind]] for a in obs.choices]
        return ([game, *players], ranks, hand, [table, *events], actions)
    actions = [
        [
            a.cards[0] if a.cards else 0,
            a.cards[1] if a.kind == "tax" and len(a.cards) == 2 else 0,
            1,
            KINDS[a.kind],
            0,
            len(a.cards) / 14,
            a.cards.count(13) / 2,
        ]
        for a in obs.choices
    ]
    return ([game, *players], ranks, hand, [table, *events], actions)


class TableAttention(DiscreteActorCritic):
    """Unified, split with fusion, or five independent streams with gated slots."""

    def __init__(
        self,
        architecture="unified",
        width=128,
        layers=4,
        *,
        play_features=False,
        seat_features=False,
        hand_pool="none",
        group_attention=False,
        learned_slots=0,
        action_order="flat",
        factor_prior="balanced",
        reread_hand=True,
        strategy_hand=False,
        slot_cross=0,
    ):
        super().__init__()
        gated = architecture == "gated"
        if (
            slot_cross not in (0, 1, 2)
            or slot_cross
            and (
                not gated or strategy_hand or not reread_hand or action_order == "flat"
            )
        ):
            raise ValueError(
                "slot_cross requires one or two reads and a conditional gated actor"
            )
        self.slot_cross = slot_cross
        if strategy_hand and not gated:
            raise ValueError("strategy_hand requires the gated architecture")
        if width < 8 or width % 8:
            raise ValueError("expected width divisible by 8")
        if gated:
            if (
                layers != 1
                or learned_slots < 1
                or group_attention
                or hand_pool != "none"
            ):
                raise ValueError(
                    "gated needs one layer per stream, learned slots and no extra hand pool or groups"
                )
        elif architecture not in ("unified", "split") or layers < 2 or not reread_hand:
            raise ValueError("expected unified/split, >=2 layers, no gated ablation")
        self.config = {"architecture": architecture, "width": width, "layers": layers}
        if play_features:
            self.config["play_features"] = True
        if seat_features:
            self.config["seat_features"] = True
        self.rank = nn.Embedding(14, width, padding_idx=0)
        self.player = nn.Embedding(9, width, padding_idx=0)
        self.kind = nn.Embedding(12, width, padding_idx=0)
        self.time = nn.Embedding(81, width, padding_idx=0)
        self.numbers = nn.Linear(16, width)
        self.readout = nn.Parameter(torch.randn(1, 1, width) * 0.1)

        def layer():
            return nn.TransformerEncoderLayer(
                width,
                8,
                width * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

        self.fusion = nn.ModuleList(layer() for _ in range(layers - 1))
        self.norm = nn.LayerNorm(width)
        self.attend = (
            None if gated else nn.MultiheadAttention(width, 8, batch_first=True)
        )
        actor_width = width * 2 if strategy_hand else width
        bias = not (strategy_hand or slot_cross)
        # With both strategy and hand blocked, no component-specific learned bias
        # should survive. Legal child normalization still applies.
        self.actor = nn.Sequential(
            nn.LayerNorm(actor_width, elementwise_affine=bias),
            nn.Linear(actor_width, width, bias=bias),
            nn.GELU(),
            nn.Linear(width, len(SETUP_ID) if slot_cross else 1, bias=bias),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        self.critic = nn.Linear(2 * width if gated else width, 1)
        streams = {"unified": 1, "split": 4, "gated": 5}
        self.first = nn.ModuleList(layer() for _ in range(streams[architecture]))
        self.actor_hand = self.critic_hand = None
        if hand_pool != "none":
            self.add_hand_pool(hand_pool)
        self.groups = None
        if group_attention:
            with torch.random.fork_rng(devices=[]):
                self.groups = GroupAttention(width)
            self.config["group_attention"] = True

        if learned_slots < 0 or (learned_slots and group_attention):
            raise ValueError(
                "choose either rule-based groups or nonnegative learned slots"
            )
        if action_order not in ORDERS or factor_prior not in PRIORS:
            raise ValueError("unknown action order or factor prior")
        if action_order == "flat" and factor_prior != "balanced":
            raise ValueError("a factor prior requires a conditional actor")
        self.learned_groups = None
        self.conditional = None
        self.gated = None
        if learned_slots:
            if gated:
                self.context = nn.Sequential(
                    nn.Linear(5 * width, width),
                    nn.GELU(),
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                )
                if slot_cross:
                    self.gated = ResidualStrategyReadout(
                        width, learned_slots, read_slots=slot_cross == 2
                    )
                    self.config["slot_cross"] = slot_cross
                else:
                    self.gated = GatedGroupReadout(
                        width,
                        learned_slots,
                        reread=reread_hand,
                        strategy_hand=strategy_hand,
                    )
                if strategy_hand:
                    self.config["strategy_hand"] = True
                self.config["reread_hand"] = reread_hand
            else:
                with torch.random.fork_rng(devices=[]):
                    self.learned_groups = LearnedGroupReadout(width, learned_slots)
            self.config["learned_slots"] = learned_slots
        if action_order != "flat":
            with torch.random.fork_rng(devices=[]):
                self.conditional = ConditionalActor(width, factor_prior, bias=bias)
            self.config.update(action_order=action_order, factor_prior=factor_prior)

    def add_hand_pool(self, mode):
        """Attach zero-initialized paths to a new or previously trained policy."""
        if (
            mode not in HAND_POOL_MODES[1:]
            or "hand_pool" in self.config
            or self.config["architecture"] == "gated"
        ):
            raise ValueError(
                "expected actor, critic or both on a policy without pooling"
            )
        width = self.config["width"]

        def projection(outputs):
            # Initialization consumes no sampling RNG in matched from-scratch runs.
            with torch.random.fork_rng(devices=[]):
                layer = nn.Linear(width, outputs, bias=False, device="cpu")
            nn.init.zeros_(layer.weight)
            return layer.to(self.readout).train(self.training)

        if mode in ("actor", "both"):
            self.actor_hand = projection(width)
        if mode in ("critic", "both"):
            self.critic_hand = projection(1)
        self.config["hand_pool"] = mode

    def _inputs(self, observations):
        samples = [
            encode_rows(
                o,
                play_features=self.config.get("play_features", False),
                seat_features=self.config.get("seat_features", False),
                output_ids=bool(self.slot_cross),
            )
            for o in observations
        ]
        lengths = tuple(max(map(len, group)) for group in zip(*samples, strict=True))
        data = np.zeros((len(samples), sum(lengths), 21), dtype=np.float32)
        for i, groups in enumerate(samples):
            offset = 0
            for group, size in zip(groups, lengths, strict=True):
                for k, row in enumerate(group):
                    data[i, offset + k, : len(row)] = row
                offset += size
        inputs = torch.from_numpy(data).to(self.readout.device), lengths
        if self.groups is not None:
            inputs = (*inputs, group_batch(observations, lengths, self.readout.device))
        if self.conditional is not None:
            paths = action_paths(
                observations,
                self.config["action_order"],
                lengths[-1],
                self.readout.device,
            )
            inputs = (*inputs, paths)
        return inputs

    def _memory(self, inputs):
        x, lengths = inputs[:2]
        a = lengths[-1]
        if self.slot_cross:
            # Output indices are never embedded or passed to attention.
            invalid = x[:, -a:, 3].eq(0)
            x = x[:, :-a]
        rank, other, seat, kind, time = x[:, :, :5].long().unbind(-1)
        z = (
            self.rank(rank)
            + self.rank(other)
            + self.player(seat)
            + self.kind(kind)
            + self.time(time)
            + self.numbers(x[:, :, 5:])
        )
        sizes = (lengths[0] + 1, *lengths[1:-1])
        if self.gated is not None:
            # CLS + game, seats starting with self, public counts, hand, table + history.
            sizes = (2, lengths[0] - 1, *lengths[1:-1])
        queries = None
        if not self.slot_cross:
            queries, invalid = z[:, -a:], kind[:, -a:] == 0
            z, kind = z[:, :-a], kind[:, :-a]
        state = torch.cat([self.readout.expand(len(x), -1, -1), z], dim=1)
        mask = nn.functional.pad(kind.eq(0), (1, 0), value=False)
        if len(self.first) == 1:
            state = self.first[0](state, src_key_padding_mask=mask)
        else:
            state = torch.cat(
                [
                    layer(part, src_key_padding_mask=pad)
                    for layer, part, pad in zip(
                        self.first,
                        state.split(sizes, 1),
                        mask.split(sizes, 1),
                        strict=True,
                    )
                ],
                dim=1,
            )
        for layer in self.fusion:
            state = layer(state, src_key_padding_mask=mask)
        state = self.norm(state)
        if self.gated is not None:
            game, players, counts, hand, history = state.masked_fill(
                mask[..., None], 0
            ).split(sizes, 1)
            summary = torch.cat(
                (game[:, 0], players[:, 0], counts.mean(1), hand.sum(1), history[:, 0]),
                -1,
            )
            # Preserve the public [B,D] representation at index zero.
            state = torch.cat((self.context(summary)[:, None], state[:, 1:]), 1)
        return state, mask, queries, invalid

    def encode(self, inputs):
        """Keep the public CLS representation stable for selectors and managers."""
        memory, _, _, _ = self._memory(inputs)
        return memory[:, 0]

    @staticmethod
    def hand_sum(memory, mask, lengths):
        """Sum physical hand tokens after fusion, excluding CLS, other groups and pads."""
        seats, ranks, cards, _, _ = lengths
        start = 1 + seats + ranks
        hand = slice(start, start + cards)
        return memory[:, hand].masked_fill(mask[:, hand, None], 0).sum(dim=1)

    def _head_inputs(self, memory, mask, queries, lengths, goal=None, groups=None):
        if self.gated is not None:
            state = memory[:, 0]
            if goal is not None:
                state = state + goal
            start = 1 + lengths[0] + lengths[1]
            cards = slice(start, start + lengths[2])
            if self.slot_cross:
                actor_in, strategy = self.gated(state, memory[:, cards], mask[:, cards])
            else:
                actor_in, strategy = self.gated(
                    state, memory[:, cards], mask[:, cards], queries
                )
            return actor_in, self.critic(torch.cat((state, strategy), -1)).squeeze(-1)
        context = self.attend(
            queries, memory, memory, key_padding_mask=mask, need_weights=False
        )[0]
        actor_in = queries + context
        state = memory[:, 0]
        if goal is not None:
            actor_in = actor_in + goal[:, None]
            state = state + goal
        value = self.critic(state)
        if "hand_pool" in self.config:
            pooled = self.hand_sum(memory, mask, lengths)
            if self.actor_hand is not None:
                # Inject before the nonlinear head. A shared scalar logit
                # offset would cancel in the softmax over legal actions.
                actor_in = actor_in + self.actor_hand(pooled)[:, None]
            if self.critic_hand is not None:
                # Equivalent to a linear head over concatenated CLS and hand sum.
                value = value + self.critic_hand(pooled)
        if self.groups is not None or self.learned_groups is not None:
            start = 1 + lengths[0] + lengths[1]
            cards = slice(start, start + lengths[2])
            hand = memory[:, cards]
            if self.groups is not None:
                actor_delta, value_delta = self.groups(state, hand, self.rank, groups)
            else:
                actor_delta, value_delta = self.learned_groups(
                    state, hand, mask[:, cards], actor_in
                )
            actor_in = actor_in + actor_delta
            value = value + value_delta
        return actor_in, value.squeeze(-1)

    def head_features(self, inputs, *, goal=None):
        memory, mask, queries, invalid = self._memory(inputs)
        groups = inputs[2] if self.groups is not None else None
        actor_in, value = self._head_inputs(
            memory, mask, queries, inputs[1], goal, groups
        )
        return memory, mask, queries, invalid, actor_in, value

    def action_logits(self, inputs, hidden, invalid):
        if self.slot_cross:
            ids = inputs[0][:, -invalid.size(1) :, 0].long()
            setup = self.actor[-1](hidden[:, 0])
            flat = nn.functional.pad(setup, (1, 0)).gather(1, ids)
        else:
            flat = self.actor[-1](hidden).squeeze(-1)
        if self.conditional is not None:
            flat = self.conditional(hidden, flat, inputs[-1])
        return flat.masked_fill(invalid, -torch.inf)

    def forward(self, inputs, *, goal=None):
        _, _, _, invalid, actor_in, value = self.head_features(inputs, goal=goal)
        if self.conditional is None:
            return self.actor(actor_in).squeeze(-1).masked_fill(
                invalid, -torch.inf
            ), value
        hidden = self.actor[:-1](actor_in)
        return self.action_logits(inputs, hidden, invalid), value
