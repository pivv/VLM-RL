"""Hand pointers and optional opponent and candidate tokens for Mahjong PPO."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...hl_gauss import HistogramValue
from ...strategy_towers import OneHotGate
from ...transformer import DiscreteActorCritic
from . import yaku_distance
from .action_tokens import ActionTokens, describe, selected_tiles
from .constants import AKADORAS, PAD_HAND
from .env import Observation
from .hand_forecast import CriticForecast, HandForecast, PlayerForecast
from .history import relative_history
from .open_yaku import CALL_FEATURES, CALLS, OpenHandHeads, public_features
from .opponents import OpponentHeads
from .shape import FEATURES, hand_features

FORECAST_ARCHITECTURES = ("public_players_forecast", "public_players_forecast_critic")
DIRECT_ARCHITECTURES = ("public_players_direct", *FORECAST_ARCHITECTURES)
PLAN_ARCHITECTURES = ("public_players_hand", *DIRECT_ARCHITECTURES)
PUBLIC_ARCHITECTURES = (
    "public_players",
    "public_players_riichi",
    "public_players_calls",
    *PLAN_ARCHITECTURES,
)
ATTENTION_ARCHITECTURES = ("opponent_attention", *PUBLIC_ARCHITECTURES)
ARCHITECTURES = ("shared", "split", *ATTENTION_ARCHITECTURES)
RESPONSES = ("chi", "pon", "daiminkan", "ankan", "chakan", "ron", "tsumo", "yao9")
KINDS = ("pad", "hand", "indicator", "discard", "riichi", *RESPONSES)
FACE = tuple(t // 4 + 1 + (34 if t in AKADORAS else 0) for t in range(136))
PLAIN_FACE = tuple(t // 4 + 1 for t in range(136))
GLOBAL = 4 + 4 + 4 + 4 + 4 + 34 + 34 + 1


@dataclass(frozen=True)
class Encoded:
    state: np.ndarray
    tokens: np.ndarray
    choices: np.ndarray
    offer: int
    shape: np.ndarray | None = None
    previous: np.ndarray | None = None
    candidates: np.ndarray | None = None
    outcomes: np.ndarray | None = None
    riichi: np.ndarray | None = None


def riichi_features(obs):
    """Extra public query features in self, next, opposite, previous order."""
    rows = np.zeros((4, 3), dtype=np.uint8)
    for i in range(4):
        seat = obs.seats[(obs.seat + i) % 4]
        if seat.reached:
            # Count the declarer's subsequent discards. A call can cancel
            # ippatsu before that counter ever increments.
            since = next(
                (j for j, flag in enumerate(reversed(seat.reach_discards)) if flag), 0
            )
            rows[i] = seat.double_riichi, seat.ippatsu, since
    return rows


def encode(
    obs: Observation,
    *,
    hand_shape=False,
    structured_aux=False,
    opponent_history=False,
    public_players=False,
    riichi_context=False,
    action_tokens=False,
    yaku_features=False,
    plans=False,
    immediate=False,
    match_format=True,
) -> Encoded:
    """No copy numbers or hidden wall. Indices still point into obs.choices."""
    if not obs.choices:
        raise ValueError("expected a live Mahjong decision")
    faces = PLAIN_FACE if obs.game_type & 2 else FACE
    drawn = obs.hand[-1] if obs.drawn else None
    seen = set(obs.hand) | set(obs.indicators)
    hand = {tile: i + 1 for i, tile in enumerate(obs.hand)}
    # Token = role, up to four tile faces, relative player, age, flags, source.
    tokens = np.zeros((PAD_HAND + len(obs.indicators) + len(obs.history), 9), np.int64)
    for i, tile in enumerate(obs.hand):
        tokens[i] = (1, faces[tile], 0, 0, 0, 0, 0, tile == drawn, 0)
    for i, tile in enumerate(obs.indicators, PAD_HAND):
        tokens[i] = (2, faces[tile], 0, 0, 0, 0, 0, 0, 0)
    for age, move in enumerate(reversed(obs.history), 1):
        seen.update(move.tiles)
        row = tokens[-age]
        row[0] = KINDS.index(move.kind)
        row[1 : 1 + len(move.tiles)] = [faces[t] for t in move.tiles]
        row[5:] = (
            (move.seat - obs.seat) % 4,
            age,
            1 if move.drawn else 2 + move.called if move.called >= 0 else 0,
            (move.source - obs.seat) % 4 if move.source >= 0 else 0,
        )
    state = np.zeros(GLOBAL if match_format else GLOBAL - 1, np.float32)
    if match_format:
        state[88] = bool(obs.game_type & 8)
    for i in range(4):
        seat = (i + obs.seat) % 4
        state[i] = (obs.scores[seat] - 250) / 250
        state[i + 4] = obs.seats[seat].reached
        state[i + 8] = seat == obs.dealer
        state[i + 12] = seat == 0
    state[16:20] = (
        obs.round_index / 12,
        obs.honba / 5,
        obs.sticks / 4,
        obs.remaining / 70,
    )
    for t in obs.hand:
        state[20 + t // 4] += 0.25
    for t in seen:
        state[54 + t // 4] += 0.25

    # One representative per visible action. A red five or a different
    # discard source remains a separate choice. Zero denotes a padded action.
    # kind, riichi flag, four tile indices, optional public call features.
    choices = np.zeros(
        (len(obs.choices), 6 + (CALL_FEATURES if structured_aux else 0)), np.int64
    )
    unique = set()
    reaches = {c.tiles[0] for c in obs.choices if c.kind == "riichi"}
    for i, c in enumerate(obs.choices):
        discard = c.kind in ("discard", "riichi")
        key = (
            c.kind,
            tuple(sorted(faces[t] for t in c.tiles)),
            discard and c.tiles[0] == drawn,
        )
        if key in unique:
            continue
        unique.add(key)
        if discard:
            choices[i, 0] = 1
            if c.tiles[0] in reaches:
                choices[i, 1] = 1 if c.kind == "riichi" else -1
        elif c.kind == "pass":
            choices[i, 0] = 2
        else:
            choices[i, 0] = 3 + RESPONSES.index(c.kind)
        for j, tile in enumerate(c.tiles):
            choices[i, 2 + j] = hand.get(tile, 0)
        if structured_aux and c.kind in CALLS:
            choices[i, 6:] = public_features(obs, c)
    offer = (
        KINDS.index(obs.choices[1].kind)
        if obs.choices[0].kind == "pass"
        else KINDS.index("discard")
    )
    return Encoded(
        state,
        tokens,
        choices,
        offer,
        hand_features(obs, state) if hand_shape else None,
        relative_history(obs, include_self=public_players)
        if opponent_history
        else None,
        describe(obs, choices, faces) if action_tokens else None,
        yaku_distance.features(obs, choices, faces, plans=plans, immediate=immediate)
        if yaku_features
        else None,
        riichi_features(obs) if riichi_context else None,
    )


def _embeddings(width, match_format):
    return nn.ModuleDict(
        {
            "state": nn.Linear(GLOBAL if match_format else GLOBAL - 1, width),
            "face": nn.Embedding(69, width, padding_idx=0),
            "role": nn.Embedding(len(KINDS), width),
            "seat": nn.Embedding(4, width),
            "source": nn.Embedding(4, width),
            "age": nn.Embedding(137, width, padding_idx=0),
            "flag": nn.Embedding(6, width),
        }
    )


def _tile_embeddings(module, t):
    # Only public history has temporal positions. No hand sorting order.
    return (
        module.role(t[..., 0])
        + module.face(t[..., 1:5]).sum(-2)
        + module.seat(t[..., 5])
        + module.age(t[..., 6])
        + module.flag(t[..., 7])
        + module.source(t[..., 8])
    )


def _embed(module, state, t, offer, shape):
    x = _tile_embeddings(module, t)
    if shape is not None:
        x = x + F.pad(module.shape_projection(shape), (0, 0, 0, x.size(1) - PAD_HAND))
    cls = module.state(state) + module.role(offer)
    return torch.cat((cls[:, None], x), 1)


def _encoder(width, layers):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        ),
        layers,
        norm=nn.LayerNorm(width),
        enable_nested_tensor=False,
    )


class ActorDecoder(nn.Module):
    """Self-attention over A, then cross-attention to the player tokens."""

    def __init__(self, width, depth, slots, *, forecast=False):
        super().__init__()
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                4,
                2 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            depth,
            norm=nn.LayerNorm(width),
        )
        self.gate = None
        self.forecast = None
        if forecast:
            with torch.random.fork_rng(devices=[]):
                self.forecast = HandForecast(width)
        if slots:
            self.slots = nn.Parameter(torch.randn(slots, width))
            self.query_norm = nn.LayerNorm(width)
            self.route = nn.MultiheadAttention(width, 4, batch_first=True)
            self.gate = OneHotGate(width, temperature=1.0)

    def forward(self, h, mask, opponents, *, return_gate=False, forecast_inputs=None):
        if self.forecast is not None:
            # Read the players before forecasting. The remaining decoder layers
            # compare the updated candidates before the usual actor readout.
            for i, layer in enumerate(self.decoder.layers):
                h = layer(h, opponents, tgt_key_padding_mask=mask)
                if i == 0:
                    h, prediction = self.forecast(h, *forecast_inputs)
            return self.decoder.norm(h), prediction
        if self.gate is not None:
            # Only autonomous slots are enabled. Hard routing is deterministic
            # during rollout and PPO re-evaluation. No extra random draw.
            queries = self.query_norm(
                torch.cat((self.gate.teacher.detach(), self.slots))
            )
            queries = queries.expand(len(h), -1, -1)
            memory = torch.cat((h, opponents), 1)
            pad = F.pad(mask, (0, opponents.size(1)), value=False)
            read = self.route(
                queries, memory, memory, key_padding_mask=pad, need_weights=False
            )[0]
            g, _, scores, _ = self.gate(queries, read, memory, pad)
            h = torch.cat((g, h), 1)
            mask = F.pad(mask, (1, 0), value=False)
        out = self.decoder(h, opponents, tgt_key_padding_mask=mask)
        result = out[:, 1:] if self.gate is not None else out
        return (result, scores) if return_gate else result


class MahjongPolicy(DiscreteActorCritic):
    def __init__(
        self,
        width=32,
        layers=2,
        *,
        hand_shape=False,
        opponent_aux=False,
        call_aux=False,
        structured_aux=False,
        architecture="shared",
        strategy_slots=0,
        opponent_history=False,
        opponent_points=False,
        action_tokens=False,
        yaku_features=False,
        match_format=True,
        value_head="mse",
    ):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError("unknown Mahjong architecture")
        attention = architecture in ATTENTION_ARCHITECTURES
        self.public_players = architecture in PUBLIC_ARCHITECTURES
        self.plans = architecture in PLAN_ARCHITECTURES
        self.has_forecast = architecture in FORECAST_ARCHITECTURES
        if architecture in DIRECT_ARCHITECTURES and (strategy_slots or layers < 3):
            raise ValueError(
                "direct actors require no strategy slots and at least three layers"
            )
        if self.plans and not (yaku_features and hand_shape):
            raise ValueError("hand plans require hand shape and yaku features")
        self.riichi_context = architecture in (
            "public_players_riichi",
            "public_players_calls",
            *PLAN_ARCHITECTURES,
        )
        if attention and (not opponent_aux or layers < 2):
            raise ValueError(
                "opponent attention requires opponent supervision and at least two layers"
            )
        if strategy_slots < 0 or (
            (strategy_slots or opponent_history) and not attention
        ):
            raise ValueError(
                "opponent history and nonnegative strategy slots require opponent attention"
            )
        if opponent_points and not attention:
            raise ValueError("opponent point prediction requires opponent attention")
        if action_tokens and not attention:
            raise ValueError("action tokens require opponent attention")
        if yaku_features and not action_tokens:
            raise ValueError("yaku features require action tokens")
        self.match_format = match_format
        self.yaku_features = yaku_features
        self.architecture = architecture
        self.opponent_history = opponent_history
        # Preserve all names and initialization order of existing checkpoints.
        for name, layer in _embeddings(width, match_format).items():
            self.add_module(name, layer)
        self.encoder = _encoder(width, 1 if attention else layers)
        self.discard = nn.Linear(width, 2)
        self.response = (
            None
            if action_tokens
            else nn.Sequential(
                nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, len(RESPONSES))
            )
        )
        self.critic = nn.Linear(width, 1)
        for head in (
            [self.discard] if action_tokens else [self.discard, self.response[-1]]
        ):
            nn.init.orthogonal_(head.weight, gain=0.05)
            nn.init.zeros_(head.bias)
        self.shape_projection = (
            nn.Linear(FEATURES, width, bias=False) if hand_shape else None
        )

        self.structured_aux = structured_aux
        if self.public_players:
            self.public_state = nn.Linear(20 + int(match_format), width)
            self.public_encoder = _encoder(width, 1)
        self.opponents = None
        if opponent_aux:
            # Preserve the base model's PPO minibatch shuffling stream.
            with torch.random.fork_rng(devices=[]):
                self.opponents = OpponentHeads(
                    width,
                    structured_aux,
                    attention=attention,
                    history=opponent_history,
                    points=opponent_points,
                    public_players=self.public_players,
                    riichi_context=self.riichi_context,
                    calls=architecture in ("public_players_calls", *PLAN_ARCHITECTURES),
                )
        self.open_hand = None
        self.player_forecast = None
        if self.has_forecast:
            with torch.random.fork_rng(devices=[]):
                self.player_forecast = PlayerForecast(width)
        if call_aux:
            with torch.random.fork_rng(devices=[]):
                self.open_hand = OpenHandHeads(width, structured_aux)

        self.actor_decoder = (
            ActorDecoder(width, layers - 1, strategy_slots, forecast=self.has_forecast)
            if attention
            else None
        )
        self.actions = (
            ActionTokens(width, 3 + len(RESPONSES), yaku_features, self.plans)
            if action_tokens
            else None
        )
        self.critic_encoder = None
        if architecture != "shared":
            self.critic_inputs = _embeddings(width, match_format)
            if hand_shape:
                self.critic_inputs.shape_projection = nn.Linear(
                    FEATURES, width, bias=False
                )
            self.critic_encoder = _encoder(width, layers)
            if attention:
                self.critic_opponents = nn.Linear(width, width)
        self.critic_forecast = None
        if architecture == "public_players_forecast_critic":
            with torch.random.fork_rng(devices=[]):
                self.critic_forecast = CriticForecast(width, self.actions.riichi)

        self.value_head = value_head
        if value_head == "hlgauss":
            # One bin per 1,000 points in the trainer's /50,000 units.
            # Initialize after all shared weights to preserve paired actor seeds.
            with torch.random.fork_rng(devices=[]):
                self.critic = HistogramValue(width, limit=1.92, bins=193)
        elif value_head != "mse":
            raise ValueError("unknown value head")

    def encode(self, observation):
        return encode(
            observation,
            hand_shape=self.shape_projection is not None,
            structured_aux=self.structured_aux,
            opponent_history=self.opponent_history,
            public_players=self.public_players,
            riichi_context=self.riichi_context,
            action_tokens=self.actions is not None,
            yaku_features=self.yaku_features,
            plans=self.plans,
            immediate=self.has_forecast,
            match_format=self.match_format,
        )

    def _inputs(self, observations):
        batch = [o if isinstance(o, Encoded) else self.encode(o) for o in observations]

        def pad(rows):
            a = np.zeros((len(rows), max(map(len, rows)), rows[0].shape[1]), np.int64)
            for i, row in enumerate(rows):
                a[i, : len(row)] = row
            return a

        choices = []
        for o in batch:
            row = o.choices
            if self.structured_aux and row.shape[1] == 6:
                # The fixed opponent probe shares encoded discard rows across
                # models. A call requires the original public seat view.
                if o.offer in (KINDS.index(k) for k in CALLS):
                    raise ValueError("encode calls with structured_aux enabled")
                row = np.pad(row, ((0, 0), (0, CALL_FEATURES)))
            choices.append(row)
        inputs = tuple(
            torch.as_tensor(a, device=self.state.weight.device)
            for a in (
                np.stack([o.state for o in batch]),
                pad([o.tokens for o in batch]),
                pad(choices),
                [o.offer for o in batch],
            )
        )
        if self.shape_projection is not None:
            inputs += (
                torch.as_tensor(
                    np.stack([o.shape for o in batch]), device=self.state.weight.device
                ),
            )
        if self.opponent_history:
            seats = 4 if self.public_players else 3
            if any(o.previous is None or len(o.previous) != seats for o in batch):
                raise ValueError(
                    "encode with opponent_history for the selected architecture"
                )
            inputs += (
                torch.as_tensor(
                    np.stack([o.previous for o in batch]),
                    device=self.state.weight.device,
                ),
            )
        if self.riichi_context:
            if any(o.riichi is None for o in batch):
                raise ValueError("encode observations with riichi_context enabled")
            inputs += (
                torch.as_tensor(
                    np.stack([o.riichi for o in batch]), device=self.state.weight.device
                ),
            )
        if self.actions is not None:
            if any(o.candidates is None for o in batch):
                raise ValueError("encode observations with action tokens enabled")
            inputs += (
                torch.as_tensor(
                    pad([o.candidates for o in batch]), device=self.state.weight.device
                ),
            )
        if self.yaku_features:
            if any(o.outcomes is None for o in batch):
                raise ValueError("encode observations with yaku features enabled")
            if self.plans and any(
                o.outcomes.shape[1] == yaku_distance.WIDTH for o in batch
            ):
                raise ValueError("encode observations with hand plans enabled")
            if self.has_forecast and any(
                o.outcomes.shape[1] != yaku_distance.IMMEDIATE + 34 for o in batch
            ):
                raise ValueError("encode observations with immediate waits enabled")
            inputs += (
                torch.as_tensor(
                    pad([o.outcomes for o in batch]), device=self.state.weight.device
                ),
            )
        return inputs

    def action_logits(self, observations):
        return self(self._inputs(observations), actor_only=True)[0]

    def _public_memory(self, state, t):
        # Slice before self-attention. The full CLS and contextualized events
        # already contain private tiles, shape features and the legal offer.
        visible = t[:, PAD_HAND:]
        cls = self.public_state(torch.cat((state[:, :20], state[:, 88:]), -1))
        x = torch.cat((cls[:, None], _tile_embeddings(self, visible)), 1)
        padding = F.pad(visible[..., 0] == 0, (1, 0), value=False)
        return self.public_encoder(x, src_key_padding_mask=padding)

    @torch.no_grad()
    def _visibility(self, state, t, c, previous, riichi_info, rows):
        """Public estimates after each tenpai discard, assuming it stands.

        No simulated responses or draws. Candidate waits are only lookup keys.
        """
        yd = yaku_distance
        parent = (rows[..., yd.PARENT] - 1).clamp_min(0)
        quote = (rows[..., yd.MODE] == yd.RON) | (rows[..., yd.MODE] == yd.TSUMO)
        eligible = quote & (c[..., 0].gather(1, parent) == 1)
        bi, ri = eligible.nonzero(as_tuple=True)
        result = state.new_zeros((*parent.shape, 3))
        if not len(bi):
            return result
        keys, inverse = (bi * c.size(1) + parent[bi, ri]).unique(return_inverse=True)
        b, a = keys // c.size(1), keys % c.size(1)
        declarations = c[b, a, 1] == 1
        thrown = t[b, c[b, a, 2] - 1]
        # Only the face and tsumogiri flag of the candidate become public.
        public = F.pad(t[b], (0, 0, 0, 1))
        public[:, :PAD_HAND] = 0
        moves = public[..., 6] > 0
        public[..., 6] += moves.long()
        i = torch.arange(len(b), device=t.device)
        j = PAD_HAND + (public[..., 0] != 0).sum(1)
        first = ~(
            (moves & (public[..., 5] == 0)) | (public[..., 0] >= KINDS.index("chi"))
        ).any(1)
        public[i, j, 0] = torch.where(
            declarations, KINDS.index("riichi"), KINDS.index("discard")
        )
        public[i, j, 1] = thrown[:, 1]
        public[i, j, 6] = 1
        public[i, j, 7] = thrown[:, 7]
        s = state[b]
        s[:, 20:88] = 0
        s[:, 0] -= declarations.to(s.dtype) * (10 / 250)
        s[:, 18] += declarations.to(s.dtype) / 4
        s[declarations, 4] = 1
        flags = riichi_info[b]
        flags[declarations, 0, 0] = first[declarations].to(flags.dtype)
        flags[:, 0, 1] = declarations.to(flags.dtype)
        flags[:, 0, 2] += state[b, 4].to(flags.dtype)
        memory = self._public_memory(s, public)
        q = self.opponents.public_queries(
            s, public, memory, previous[b] if previous is not None else None, flags
        )
        pred = self.opponents.ready_wait(q[:, 0]).sigmoid()
        wait = (rows[bi, ri, yd.WAIT] - 1) % 34
        ready = pred[inverse, 0]
        waiting = pred[inverse, 1 + wait]
        result[bi, ri] = torch.stack((torch.ones_like(ready), ready, waiting), -1).to(
            result.dtype
        )
        return result

    def forward(
        self,
        inputs,
        *,
        predictions=False,
        public_predictions=False,
        call_predictions=False,
        forecast_predictions=False,
        actor_only=False,
        return_gate=False,
        value_logits=False,
    ):
        if value_logits and (actor_only or self.value_head != "hlgauss"):
            raise ValueError("value logits require the histogram critic")
        if forecast_predictions and not self.has_forecast:
            raise ValueError("no hand forecast head")
        if return_gate and (
            self.actor_decoder is None or self.actor_decoder.gate is None
        ):
            raise ValueError("no strategy gate")
        state, t, c, offer, *extra = inputs
        shape = extra.pop(0) if self.shape_projection is not None else None
        previous = extra.pop(0) if self.opponent_history else None
        riichi_info = extra.pop(0) if self.riichi_context else None
        mask = F.pad(t[..., 0] == 0, (1, 0), value=False)
        h = self.encoder(
            _embed(self, state, t, offer, shape), src_key_padding_mask=mask
        )
        if self.opponents is not None:
            extra_logits, tile_bias, value_bias, *memory = self.opponents(
                state,
                t,
                h,
                KINDS.index("discard"),
                KINDS.index("riichi"),
                previous,
                public_h=self._public_memory(state, t) if self.public_players else None,
                riichi_info=riichi_info,
                return_tile_estimates=self.critic_forecast is not None
                and not actor_only,
            )
            if self.public_players:
                public_logits = memory.pop()
        if self.actor_decoder is not None:
            actor_mask = mask
            if self.opponents.points is not None:
                h = h + F.pad(memory[1], (0, 0, 1, h.size(1) - 1 - PAD_HAND))
            if self.actions is not None:
                visibility = (
                    self._visibility(state, t, c, previous, riichi_info, extra[1])
                    if self.plans
                    else None
                )
                h, actor_mask = self.actions(
                    h,
                    mask,
                    c,
                    extra[0],
                    self.face,
                    self.source,
                    *extra[1:],
                    visibility=visibility,
                )
            if self.has_forecast:
                remaining = (state[:, 19] * 70).round()
                actor_memory, players = self.player_forecast(
                    memory[0], extra_logits[..., :1], state[:, 54:88], remaining
                )
                h, forecast = self.actor_decoder(
                    h,
                    actor_mask,
                    actor_memory,
                    forecast_inputs=(c, extra[1], remaining, players),
                )
            else:
                h = self.actor_decoder(
                    h, actor_mask, memory[0], return_gate=return_gate
                )
                if return_gate:
                    h, scores = h
            if self.actions is not None:
                response, declaration = self.actions.scores(h[:, mask.size(1) :], c)
        value = None
        if not actor_only:
            b = h
            if self.critic_encoder is not None:
                b = _embed(self.critic_inputs, state, t, offer, shape)
                if self.actor_decoder is not None:
                    # Pass public evidence before strategy selection. No value
                    # gradients into A, including its input embeddings.
                    u = self.critic_opponents(memory[0].detach())
                    if self.critic_forecast is not None:
                        b, u = self.critic_forecast.condition(b, u, players, memory[2])
                    b = torch.cat((b, u), 1)
                    mask = F.pad(mask, (0, u.size(1)), value=False)
                b = self.critic_encoder(b, src_key_padding_mask=mask)
            summary = b[:, 0]
            if self.critic_forecast is not None:
                summary = self.critic_forecast(
                    b, c, forecast.features, self.actor_decoder.forecast.scale
                )
            if self.value_head == "hlgauss":
                value, histogram = self.critic(
                    summary, value_bias if self.opponents is not None else None
                )
            else:
                value = self.critic(summary)
                if self.opponents is not None:
                    value = value + value_bias
                value = value.squeeze(-1)
        context = h[:, 0]
        ids = c[..., 2:6]
        selected = selected_tiles(h, ids)
        discards = self.discard(selected)
        if self.opponents is not None:
            bias = F.pad(tile_bias, (0, 0, 1, 0))
            discards = (
                discards
                + bias[torch.arange(len(h), device=h.device)[:, None], ids[..., 0]]
            )
        throw, reach = discards.unbind(-1)
        if self.actions is not None:
            reach = reach + declaration
        # Splitting the probability of a discard into riichi and non-riichi
        # must not double that tile's marginal mass.
        throw = throw + torch.where(
            c[..., 1] != 0, F.logsigmoid(c[..., 1] * reach), 0.0
        )
        features = torch.cat((context[:, None].expand_as(selected), selected), -1)
        kind = c[..., 0]
        if self.actions is None:
            responses = self.response(features)
            response = responses.gather(
                -1, (kind - 3).clamp_min(0).unsqueeze(-1)
            ).squeeze(-1)
            response = torch.where(kind == 2, 0.0, response)
        logits = torch.where(kind == 1, throw, response)
        if self.open_hand is not None:
            open_logits, adjust = self.open_hand(features, c)
            # The three open response kinds occupy indices 3..5. A prior
            # chi, pon or open kan makes our subsequent discards open too.
            already_open = (
                (t[..., 5] == 0)
                & (t[..., 0] >= KINDS.index("chi"))
                & (t[..., 0] <= KINDS.index("daiminkan"))
            ).any(1)
            logits = (
                logits
                + adjust[..., 0] * ((kind >= 3) & (kind <= 5))
                + adjust[..., 1] * ((kind == 1) & already_open[:, None])
            )
        result = logits.masked_fill(kind == 0, -torch.inf), value
        if predictions:
            if self.opponents is None:
                raise ValueError("this policy has no opponent heads")
            result = (*result, extra_logits)
        if public_predictions:
            if not self.public_players:
                raise ValueError(
                    "public predictions require a four-player public encoder"
                )
            result = (*result, public_logits)
        if call_predictions:
            if self.open_hand is None:
                raise ValueError("this policy has no open hand heads")
            result = (*result, open_logits)
        if forecast_predictions:
            result = (*result, forecast)
        if return_gate:
            result = (*result, scores)
        return (*result, histogram) if value_logits else result
