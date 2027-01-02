"""Hand pointers and optional opponent and candidate tokens for Mahjong PPO."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...hl_gauss import HistogramValue
from ...strategy_towers import OneHotGate
from ...transformer import DiscreteActorCritic
from . import action_payments as payments
from . import calculated_hand as calc
from . import (
    call_heads,
    decision_risk,
    draw_belief,
    event_forecast,
    latency,
    overtake,
    placement,
    preview_reuse,
    rank_risk,
    response_decoder,
    ron_prices,
    score_forecast,
    vrpo,
    wu_fast,
    wu_interaction,
    wu_latent,
    wu_suits,
    yaku_distance,
)
from . import decision_tokens as decisions
from . import draw_recovery as recovery
from . import hand_forecast as hf
from . import opponents as rival_model
from . import rival_shape as rs
from . import table_context as tc
from . import turn_forecast as tf
from . import wait_profiles as wp
from .action_tokens import (
    FIXED_FIELDS,
    PRIVATE_FIELDS,
    PROFILE_FIELDS,
    RESERVE_FIELDS,
    ROUTE_FIELDS,
    SEAT_FIELDS,
    ActionTokens,
    describe,
    discard_reserves,
    fixed_yaku,
    selected_tiles,
    table_facts,
    unseen_window,
)
from .constants import AKADORAS, PAD_HAND
from .env import Observation
from .hand_forecast import (
    WAIT,
    CriticForecast,
    HandForecast,
    PlayerForecast,
    hand_prediction,
    possible_yaku,
)
from .hand_observer import JOINT_MODES, ForecastInput, HandObserver
from .history import relative_history
from .open_yaku import CALL_FEATURES, CALLS, OpenHandHeads, public_features
from .opponent_tiles import ROUTE_LOGITS, SHANTEN_BINS, TileReader
from .opponents import (
    RISK_COLUMNS,
    SCORE_START,
    OpponentHeads,
    route_distribution,
    shanten_distribution,
    turn_distribution,
)
from .safety import (
    NEAR_SAFETY,
    PASSAGE_FIELDS,
    RIVER_CONTEXT,
    SAFETY_WIDTH,
    SOURCE_FIELDS,
    WAIT_SAFETY,
    durable_reads,
    passage_fields,
)
from .safety import discard_context as river_features
from .safety import tile_safety as public_safety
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
    safety: np.ndarray | None = None
    rank_quotes: np.ndarray | None = None
    situation: np.ndarray | None = None
    wait_codes: np.ndarray | None = None
    draw_faces: np.ndarray | None = None
    choice_draws: np.ndarray | None = None
    declaration_cuts: np.ndarray | None = None
    ippatsu_quotes: np.ndarray | None = None
    followup_risk: np.ndarray | None = None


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
    yaku_widths=False,
    discard_context=False,
    call_routes=False,
    immediate=False,
    match_format=True,
    tile_safety=False,
    rank_forecast=False,
    rank_utility=placement.BONUS,
    extended_plans=False,
    grouped_responses=False,
    marked_offer=False,
    wait_profiles=False,
    draw_masks=False,
    draw_recovery=False,
    decision_tokens=False,
    followups=None,
    whole_waits=False,
) -> Encoded:
    """No copy numbers or hidden wall. Indices still point into obs.choices."""
    if not obs.choices:
        raise ValueError("expected a live Mahjong decision")
    faces = PLAIN_FACE if obs.game_type & 2 else FACE
    drawn = obs.hand[-1] if obs.drawn else None
    hand = {tile: i + 1 for i, tile in enumerate(obs.hand)}
    common = None
    if decision_tokens:
        from .wt_batch import prepared

        batch = prepared()
        if batch is not None and batch.packed is not None:
            common = batch.packed.common.get(id(obs))
    if common is not None:
        tokens, state = common.tokens, common.state
    else:
        seen = set(obs.hand) | set(obs.indicators)
        # Token = role, up to four tile faces, relative player, age, flags, source.
        tokens = np.zeros(
            (PAD_HAND + len(obs.indicators) + len(obs.history), 9), np.int64
        )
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
    safety = (
        common.safety
        if common is not None
        else public_safety(obs)
        if tile_safety or discard_context
        else None
    )
    draw_faces = np.zeros((34, 4), np.int16) if draw_recovery else None
    choice_draws = [] if decision_tokens else None
    ippatsu_quotes = [] if decision_tokens else None
    outcomes = (
        yaku_distance.features(
            obs,
            choices,
            faces,
            plans=plans,
            immediate=immediate,
            call_routes=call_routes,
            extended=extended_plans,
            draw_masks=draw_masks,
            draw_recovery=draw_recovery,
            draw_faces=draw_faces,
            choice_draws=choice_draws,
            ippatsu_quotes=ippatsu_quotes,
            followups=followups,
        )
        if yaku_features
        else None
    )
    quotes = placement.quotes(obs, rank_utility) if rank_forecast else None
    if extended_plans:
        delta = placement.riichi_deltas(obs, choices, outcomes, rank_utility)
        quotes = np.concatenate((quotes, delta), axis=1)
    if grouped_responses:
        if common is None:
            tokens = response_decoder.expand_events(tokens, obs.history)
        quotes = np.concatenate(
            (quotes, response_decoder.option_facts(obs, faces)), axis=1
        )
    candidates = (
        describe(
            obs,
            choices,
            faces,
            yaku_widths=yaku_widths,
            reserves=discard_reserves(obs, safety, include_safe=not draw_masks)
            if discard_context
            else None,
        )
        if action_tokens
        else None
    )
    if marked_offer and obs.choices[0].kind == "pass":
        kind = obs.choices[1].kind
        if kind in CALLS or kind == "ron":
            # One actor-only reference to the public tile, even for three
            # possible chi. It owns no physical pointer, reserve or discard.
            if len(obs.hand) >= PAD_HAND or candidates is None:
                raise ValueError(
                    "incoming tile requires a free hand slot and action metadata"
                )
            flag = call_heads.RON_FLAG if kind == "ron" else call_heads.CALL_FLAG
            face, source = candidates[1, :2]
            tokens[len(obs.hand), [0, 1, 7, 8]] = (1, face, flag, source)
    return Encoded(
        state,
        tokens,
        choices,
        offer,
        hand_features(obs, state) if hand_shape else None,
        relative_history(obs, include_self=public_players)
        if opponent_history
        else None,
        candidates,
        outcomes,
        common.riichi
        if common is not None
        else riichi_features(obs)
        if riichi_context
        else None,
        safety if tile_safety else None,
        quotes,
        common.situation
        if common is not None
        else (
            np.concatenate(
                (table_facts(obs), decision_risk.pao(obs, state[54:88]).reshape(-1))
            )
            if whole_waits
            else table_facts(obs)
        )
        if extended_plans
        else None,
        wp.encode(obs, outcomes, faces, freeze=whole_waits, followups=followups)
        if wait_profiles
        else None,
        draw_faces,
        np.stack(choice_draws) if choice_draws is not None else None,
        ippatsu_quotes=np.asarray(ippatsu_quotes, np.int16)
        if decision_tokens
        else None,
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
    # In expanded inputs the three unused face columns are zero padding.
    faces = response_decoder.token_faces(t)
    face = (
        module.face(faces[..., 0])
        if faces.size(-1) == 1
        else module.face(faces).sum(-2)
    )
    x = (
        module.role(t[..., 0])
        + face
        + module.seat(t[..., 5])
        + module.age(t[..., 6])
        + module.flag(t[..., 7])
        + module.source(t[..., 8])
    )
    if t.size(-1) > response_decoder.GROUP:
        x = x + module.meld_group(t[..., response_decoder.GROUP])
        x = x + module.meld_relative(t[..., response_decoder.OFFSET])
        if hasattr(module, "token_roles"):
            x = x + module.token_roles.claim(response_decoder.claim_links(t))
    return x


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

    def __init__(
        self,
        width,
        depth,
        slots,
        *,
        forecast=False,
        rank_forecast=False,
        rank_utility=placement.BONUS,
    ):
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
                self.forecast = HandForecast(
                    width, rank_forecast=rank_forecast, rank_utility=rank_utility
                )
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
        tile_safety=False,
        tile_context=False,
        yaku_widths=False,
        discard_context=False,
        call_routes=False,
        opponent_tiles=False,
        public_layers=1,
        critic_layers=None,
        separate_public=False,
        opponent_yaku=False,
        rank_forecast=False,
        rank_utility=None,
        rank_targets=False,
        defense_targets=False,
        extended_plans=False,
        grouped_responses=False,
        call_head=None,
        action_critic=False,
        mirror_towers=False,
        rank_changes=False,
        table_context=False,
        tile_heads=False,
        pooled_value=False,
        no_prediction_bias=False,
        independent_hand=False,
        wait_profiles=False,
        opponent_shanten=False,
        turn_forecasts=False,
        hand_observer_layers=2,
        hand_observer_width=None,
        reader_width=32,
        seat_focus=False,
        final_read=None,
        local_supervision=False,
        direct_yaku=False,
        river_counts=False,
        river_context=False,
        whole_waits=False,
        action_payments=False,
        score_routes=False,
        face_memory=False,
        token_roles=False,
        decision_tokens=False,
        ron_distribution=False,
        critic_mode="ppo",
        reader_layers=None,
        reader_ffn=False,
        reader_passage=False,
        reader_discard_sources=False,
        reader_all_rivers=False,
        hand_ron=False,
        reader_counts_only=False,
        canonical_suits=False,
        public_interaction=False,
        opponent_style=False,
        action_outcomes=False,
        oracle_draws=False,
        matchup_forecast=False,
        rival_settlement=False,
        rival_shape=False,
        pair_hands=False,
        pair_input_mlp=False,
        pair_melds=False,
        placement_outcomes=False,
        actor_placement=False,
        all_seat_ranks=False,
        joint_ranks=False,
        public_latent=False,
        public_hybrid=False,
        early_faces=False,
        meld_visibility=False,
        actor_seat_latent=True,
        actor_later_calls=False,
        oracle_predictor=True,
        river_risk=False,
        meld_yaku=False,
        flush_profiles=False,
        outside_profiles=False,
        concealed_profiles=False,
        dora_profiles=False,
        detailed_routes=False,
        oracle_forecast=False,
        oracle_risk=True,
        draw_gate_layer=1,
        wu_arch=None,
        calculated_hand=False,
        hand_table=False,
        hand_table_mode="single",
        observer_face_self=False,
        hand_late_context=False,
        compact_waits=False,
        hand_melds=False,
        draw_recovery=False,
        table_details=False,
        table_reads=1,
        table_fusion="cross",
        table_self=False,
    ):
        super().__init__()
        hand_width = width if hand_observer_width is None else hand_observer_width
        if hand_width != width and not independent_hand:
            raise ValueError("a separate width requires an independent hand observer")
        if independent_hand and (
            hand_width < 4 or hand_width % 4 or hand_observer_layers < 1
        ):
            raise ValueError(
                "hand observer needs positive depth and four equal attention heads"
            )
        if architecture not in ARCHITECTURES:
            raise ValueError("unknown Mahjong architecture")
        attention = architecture in ATTENTION_ARCHITECTURES
        self.public_players = architecture in PUBLIC_ARCHITECTURES
        self.plans = architecture in PLAN_ARCHITECTURES
        self.yaku_widths = yaku_widths
        self.discard_context = discard_context
        if (tile_context or yaku_widths or discard_context) and not self.plans:
            raise ValueError("tile context requires hand plans")
        self.has_forecast = architecture in FORECAST_ARCHITECTURES
        self.call_routes = call_routes
        self.opponent_shanten = opponent_shanten
        self.rival_shape = rival_shape
        if rival_shape and not (
            decision_tokens
            and turn_forecasts
            and oracle_forecast
            and not oracle_predictor
        ):
            raise ValueError(
                "rival shape requires WU turn forecasts and the independent oracle"
            )
        self.whole_waits = whole_waits
        self.action_payments = action_payments
        self.score_routes = score_routes
        self.compact_waits = compact_waits
        if compact_waits and not score_routes:
            raise ValueError("compact waits require score routes")
        self.hand_melds = hand_melds
        self.decision_tokens = decision_tokens
        self.actor_seat_latent = actor_seat_latent
        self.actor_later_calls = actor_later_calls
        self.reader_passage = reader_passage
        if flush_profiles and not (meld_yaku and opponent_yaku):
            raise ValueError("flush profiles require meld and seat yaku")
        self.flush_profiles = flush_profiles
        if outside_profiles and not (meld_yaku and opponent_yaku):
            raise ValueError("outside profiles require meld and seat yaku")
        self.outside_profiles = outside_profiles
        if concealed_profiles and not (meld_yaku and opponent_yaku):
            raise ValueError("concealed profiles require meld and seat yaku")
        self.concealed_profiles = concealed_profiles
        if actor_later_calls and not (decision_tokens and whole_waits):
            raise ValueError("later call evidence requires WU per-face forecasts")
        if (
            reader_all_rivers
            or hand_ron
            or reader_counts_only
            or reader_passage
            or river_risk
            or meld_yaku
            or not actor_seat_latent
        ) and not (
            decision_tokens
            and table_details
            and opponent_tiles
            and turn_forecasts
            and score_routes
        ):
            raise ValueError("explicit event evidence requires WU table predictions")
        if ron_distribution and not decision_tokens:
            raise ValueError("conditional face prices require WU decision tokens")
        self.ron_distribution = ron_distribution
        if wu_arch and not decision_tokens:
            raise ValueError("WU architecture requires decision tokens")
        if draw_gate_layer not in (1, 2) or (
            draw_gate_layer != 1 and not decision_tokens
        ):
            raise ValueError("draw gate layer 2 requires WU decision tokens")
        if decision_tokens and not (
            calculated_hand
            and tile_heads
            and token_roles
            and draw_recovery
            and table_fusion == "joint_readout"
            and final_read == "unified"
            and no_prediction_bias
        ):
            raise ValueError("decision tokens require the WT joint towers and observer")
        self.draw_recovery = draw_recovery
        if draw_recovery and not (score_routes and yaku_widths):
            raise ValueError("draw recovery requires score routes and yaku widths")
        self.table_details = table_details
        if table_fusion != "cross" and (
            table_fusion not in JOINT_MODES or not face_memory
        ):
            raise ValueError("joint decision encoding requires face memory")
        self.table_reads = table_reads if table_fusion == "cross" else 0
        if table_self not in (0, 1, 2):
            raise ValueError("table self-attention depth must be 0, 1 or 2")
        if table_self and not face_memory:
            raise ValueError("table self-attention requires face memory")
        if hand_melds and not score_routes:
            raise ValueError("hand melds require score routes")
        if table_details and not face_memory:
            raise ValueError("table details require face memory")
        if table_reads not in (1, 2) or (
            table_reads == 2 and (layers < 4 or not face_memory)
        ):
            raise ValueError(
                "two table reads require face memory and at least four layers"
            )
        if observer_face_self and not (opponent_tiles and final_read):
            raise ValueError("per-seat attention requires final opponent queries")
        if hand_late_context and not hand_table:
            raise ValueError("late context requires the hand table")
        if hand_table_mode != "single" and not hand_table:
            raise ValueError("forecast table mode requires the hand table")
        if hand_table_mode == "split" and not hand_late_context:
            raise ValueError("split reads require late hand context")
        if hand_table_mode in JOINT_MODES and hand_late_context:
            raise ValueError("joint encoding requires early hand context")
        if token_roles and not (hand_melds and face_memory and grouped_responses):
            raise ValueError(
                "token roles require face memory, physical hand melds and grouped responses"
            )
        self.calculated_hand = calculated_hand
        if calculated_hand and (
            not compact_waits or hand_table or direct_yaku or not rank_forecast
        ):
            raise ValueError(
                "calculated hand requires compact waits, ranks and no private forecaster"
            )
        self.hand_table = hand_table
        if hand_table and not score_routes:
            raise ValueError("hand table requires score routes")
        self.face_memory = face_memory
        if face_memory and not score_routes:
            raise ValueError("face memory requires score routes")
        if score_routes and not (
            action_payments and defense_targets and turn_forecasts
        ):
            raise ValueError(
                "score routes require payments, defense targets and turn forecasts"
            )
        goals = hf.SINGLE_GOALS if score_routes else hf.GOALS
        fixed_fields = FIXED_FIELDS + (PROFILE_FIELDS if flush_profiles else 0)
        self.seat_fields = SEAT_FIELDS + (fixed_fields if score_routes else 0)
        if action_payments and not (whole_waits and wait_profiles and independent_hand):
            raise ValueError("action payments require the WN hand and wait observers")
        self.turn_forecasts = turn_forecasts
        if final_read not in (None, "private", "joint", "split", "unified"):
            raise ValueError("invalid final opponent read")
        if local_supervision and final_read is None:
            raise ValueError(
                "local supervision requires early counts and focused reads"
            )
        seat_focus = seat_focus or final_read is not None
        self.final_read = final_read
        if (
            seat_focus or direct_yaku or river_counts or river_context or whole_waits
        ) and not turn_forecasts:
            raise ValueError("forecast ablations require WK")
        self.seat_focus = seat_focus
        if turn_forecasts and (opponent_shanten or not table_context):
            raise ValueError(
                "turn forecasts replace opponent shanten on the table model"
            )
        if (opponent_shanten or turn_forecasts) and not (
            wait_profiles and rank_changes and opponent_yaku and grouped_responses
        ):
            raise ValueError(
                "opponent shanten requires wait profiles, rank risks, yaku and grouped responses"
            )
        self.opponent_tiles = opponent_tiles
        if call_routes and not self.has_forecast:
            raise ValueError("call routes require a forecast model")
        if opponent_tiles and not separate_public:
            raise ValueError("opponent tiles require a separate public observer")
        self.rank_forecast = rank_forecast
        self.rank_utility = tuple(rank_utility or placement.BONUS)
        self.rank_targets = rank_targets
        self.extended_plans = extended_plans
        self.grouped_responses = grouped_responses
        self.call_head = call_head
        self.rank_changes = rank_changes
        self.table_context = table_context
        self.tile_heads = tile_heads
        if independent_hand and not (
            pooled_value
            and no_prediction_bias
            and separate_public
            and call_aux
            and structured_aux
            and opponent_points
            and hand_shape
        ):
            raise ValueError(
                "independent hand requires WF and supervised public/call heads"
            )
        if (pooled_value or no_prediction_bias) and not tile_heads:
            raise ValueError(
                "pooled V and prediction bias ablations require tile heads"
            )
        if tile_heads and not table_context:
            raise ValueError("tile heads require the paired table-context towers")
        if table_context and not (rank_changes and match_format):
            raise ValueError("table context requires rank risks and match format")
        if mirror_towers and not (
            action_critic and critic_layers in (None, layers - 1)
        ):
            raise ValueError(
                "mirrored critic requires the same seat layer count as the actor"
            )
        if rank_changes and not (mirror_towers and defense_targets and tile_safety):
            raise ValueError(
                "rank risks require matched towers, safety and defense thresholds"
            )
        if action_critic and call_head != "incoming":
            raise ValueError(
                "the aligned action critic requires the incoming hand actor"
            )
        if call_head and not grouped_responses:
            raise ValueError("call heads require grouped responses")
        if grouped_responses and not (extended_plans and opponent_tiles):
            raise ValueError(
                "grouped responses require extended plans and opponent tiles"
            )
        if extended_plans and not (rank_targets and call_routes):
            raise ValueError("extended plans require rank targets and call routes")
        if defense_targets and not rank_targets:
            raise ValueError("defense targets require rank targets")
        if rank_targets and not (
            rank_forecast and architecture == "public_players_forecast_critic"
        ):
            raise ValueError("rank targets require independent forecast towers")
        if rank_targets:
            self.register_buffer(
                "defense_ladder",
                placement.defense_ladder() if defense_targets else None,
                persistent=False,
            )
            target_width = 6 if defense_targets else 4
            with torch.random.fork_rng(devices=[]):
                if extended_plans:
                    self.actor_situation = nn.Linear(PRIVATE_FIELDS, width, bias=False)
                    self.critic_situation = nn.Linear(PRIVATE_FIELDS, width, bias=False)
                    self.actor_seats = nn.Linear(self.seat_fields, width, bias=False)
                    self.critic_seats = nn.Linear(self.seat_fields, width, bias=False)
                    nn.init.zeros_(self.actor_situation.weight)
                    nn.init.zeros_(self.critic_situation.weight)
                    nn.init.zeros_(self.actor_seats.weight)
                    nn.init.zeros_(self.critic_seats.weight)
                self.actor_targets = nn.Linear(target_width, width, bias=False)
                self.critic_targets = nn.Linear(target_width, width, bias=False)
                nn.init.zeros_(self.actor_targets.weight)
                nn.init.zeros_(self.critic_targets.weight)
        if rank_forecast and not self.has_forecast:
            raise ValueError("placement forecasts require a hand forecast model")
        if separate_public and not self.has_forecast:
            raise ValueError("independent public predictor requires a forecast model")
        if opponent_yaku and not separate_public:
            raise ValueError("opponent yaku requires the independent public predictor")
        if public_layers < 1 or (public_layers != 1 and not self.public_players):
            raise ValueError("public depth requires a public encoder")
        if critic_layers is not None and (
            critic_layers < 1 or architecture == "shared"
        ):
            raise ValueError("critic depth requires a separate critic")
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
        self.public_inputs = None
        if self.public_players:
            self.public_state = nn.Linear(20 + int(match_format), width)
            self.public_in = nn.Identity()
            self.public_out = nn.Identity()
            predictor_width = wu_arch["predictor_width"] if wu_arch else width
            if predictor_width != width:
                self.public_in = nn.Linear(width, predictor_width)
                self.public_out = nn.Linear(predictor_width, width)
            self.public_encoder = _encoder(
                predictor_width,
                wu_arch["predictor_layers"] if wu_arch else public_layers,
            )
            if separate_public:
                # Identical initial observations across the paired experiments.
                # Separate storage keeps policy updates out of the public observer.
                self.public_inputs = nn.ModuleDict(
                    {
                        name: deepcopy(getattr(self, name))
                        for name in ("role", "face", "seat", "age", "flag", "source")
                    }
                )
        self.opponents = None
        if opponent_aux:
            # Preserve the base model's PPO minibatch shuffling stream.
            with torch.random.fork_rng(devices=[]):
                tile_reader = None
                if opponent_tiles:
                    with torch.random.fork_rng(devices=[]):
                        tile_reader = TileReader(
                            width,
                            KINDS,
                            opponent_shanten=opponent_shanten,
                            rival_shape=rival_shape,
                            turn_forecasts=turn_forecasts,
                            reader_width=wu_arch["reader_width"]
                            if wu_arch
                            else reader_width,
                            independent_width=bool(wu_arch),
                        )
                        tile_reader.seat_focus = seat_focus
                        if river_context:
                            tile_reader.context = nn.Linear(
                                RIVER_CONTEXT, width, bias=False
                            )
                            # Begin with exactly the same predictions as the control.
                            nn.init.zeros_(tile_reader.context.weight)
                self.opponents = OpponentHeads(
                    width,
                    structured_aux,
                    attention=attention,
                    history=opponent_history,
                    points=opponent_points,
                    public_players=self.public_players,
                    riichi_context=self.riichi_context,
                    calls=architecture in ("public_players_calls", *PLAN_ARCHITECTURES),
                    tile_reader=tile_reader,
                    rank_changes=rank_changes,
                )
        self.self_visibility = self.tile_beliefs = None
        if opponent_tiles:
            with torch.random.fork_rng(devices=[]):
                self.self_visibility = nn.Linear(5, width, bias=False)
                nn.init.zeros_(self.self_visibility.weight)
                self.tile_beliefs = nn.Linear(5 * 23 - 5, width, bias=False)
                nn.init.zeros_(self.tile_beliefs.weight)
                route_width = (
                    tf.WIDTH + rs.FEATURES * rival_shape
                    if turn_forecasts
                    else SHANTEN_BINS + 1
                    if opponent_shanten
                    else ROUTE_LOGITS
                )
                self.actor_routes = nn.Linear(route_width, width, bias=False)
                self.critic_routes = nn.Linear(route_width, width, bias=False)
                nn.init.zeros_(self.actor_routes.weight)
                nn.init.zeros_(self.critic_routes.weight)
        self.open_hand = None
        self.player_forecast = None
        if self.has_forecast:
            with torch.random.fork_rng(devices=[]):
                self.player_forecast = PlayerForecast(
                    width,
                    goals=goals,
                    separate_public=separate_public,
                    opponent_yaku=opponent_yaku,
                    rank_changes=rank_changes,
                )
        if call_aux:
            with torch.random.fork_rng(devices=[]):
                self.open_hand = OpenHandHeads(hand_width, structured_aux)

        self.actor_decoder = (
            ActorDecoder(
                width,
                layers - 1,
                strategy_slots,
                forecast=self.has_forecast,
                rank_forecast=rank_forecast,
                rank_utility=self.rank_utility,
            )
            if attention
            else None
        )

        def action_encoder(dim):
            return ActionTokens(
                dim,
                3 + len(RESPONSES),
                yaku_features,
                self.plans,
                tile_context,
                yaku_widths,
                discard_context,
                call_routes,
                extended_plans,
            )

        self.actions = action_encoder(width) if action_tokens else None
        self.critic_encoder = None
        if architecture != "shared":
            self.critic_inputs = _embeddings(width, match_format)
            if hand_shape:
                self.critic_inputs.shape_projection = nn.Linear(
                    FEATURES, width, bias=False
                )
            self.critic_encoder = _encoder(width, critic_layers or layers)
            if attention:
                self.critic_opponents = nn.Linear(width, width)
        self.critic_forecast = None
        if architecture == "public_players_forecast_critic":
            with torch.random.fork_rng(devices=[]):
                self.critic_forecast = CriticForecast(
                    width,
                    self.actions.riichi,
                    goals=goals,
                    opponent_yaku=opponent_yaku,
                    rank_forecast=rank_forecast,
                )

        self.value_head = value_head
        if value_head == "hlgauss":
            # One bin per 1,000 points in the trainer's /50,000 units.
            # Initialize after all shared weights to preserve paired actor seeds.
            with torch.random.fork_rng(devices=[]):
                self.critic = HistogramValue(width, limit=1.92, bins=193)
        elif value_head != "mse":
            raise ValueError("unknown value head")
        self.neighborhood = None
        if tile_context:
            with torch.random.fork_rng(devices=[]):
                self.neighborhood = nn.Linear(5, width, bias=False)
                nn.init.zeros_(self.neighborhood.weight)
        self.tile_safety = tile_safety
        if tile_safety:
            if self.opponents is None:
                raise ValueError("tile safety requires opponent heads")
            # Independent projections preserve the separation of A and B.
            with torch.random.fork_rng(devices=[]):
                self.actor_safety = nn.Linear(SAFETY_WIDTH, width, bias=False)
                nn.init.zeros_(self.actor_safety.weight)
                if self.critic_encoder is not None:
                    self.critic_safety = nn.Linear(SAFETY_WIDTH, width, bias=False)
                    nn.init.zeros_(self.critic_safety.weight)
        self.response_decoder = None
        if grouped_responses:
            with torch.random.fork_rng(devices=[]):
                for tower in (self, self.public_inputs, self.critic_inputs):
                    tower.meld_group = nn.Embedding(17, width, padding_idx=0)
                    tower.meld_relative = nn.Embedding(6, width, padding_idx=0)
                self.response_decoder = (
                    call_heads.CallHead(width, call_head)
                    if call_head
                    else response_decoder.ResponseDecoder(width)
                )

        self.critic_features = None
        if action_critic:
            # One observation schema. No shared trainable projections, policy
            # logits or chosen-action inputs on the value/auxiliary Q path.
            with torch.random.fork_rng(devices=[]):
                if tile_heads:
                    q_head = nn.ModuleDict(
                        {
                            "discard": deepcopy(self.discard),
                            "response": deepcopy(self.response_decoder.output),
                            "readout": deepcopy(self.actions.readout),
                            "risk": deepcopy(self.opponents.actor),
                        }
                    )
                    if self.open_hand is not None:
                        q_head["open_bias"] = deepcopy(self.open_hand.bias)
                else:
                    q_head = nn.Sequential(
                        nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1)
                    )
                self.critic_features = nn.ModuleDict(
                    {
                        "self_visibility": deepcopy(self.self_visibility),
                        "tile_beliefs": deepcopy(self.tile_beliefs),
                        "neighborhood": deepcopy(self.neighborhood),
                        "actions": deepcopy(self.actions),
                        "change": deepcopy(self.response_decoder.change),
                        "q": q_head,
                    }
                )
                self.critic_features.actions.readout = None
        self.critic_decoder = None
        if mirror_towers:
            # Separate parameters. Reuse the actor's exact block definition,
            # masks and forecast injection order, including the initial layer.
            self.critic_encoder = deepcopy(self.encoder)
            self.critic_decoder = deepcopy(self.actor_decoder.decoder)
            self.critic_opponents = nn.Identity()
            self.critic_forecast.kind = None
        if rank_changes:
            with torch.random.fork_rng(devices=[]):
                self.actor_rank_risk = rank_risk.Projection(width)
                self.critic_rank_risk = rank_risk.Projection(width)
        if table_context:
            with torch.random.fork_rng(devices=[]):
                self.actor_table = tc.TableContext(width, KINDS)
                self.critic_table = deepcopy(self.actor_table)
                self.state = nn.Linear(5, width)
                self.critic_inputs.state = deepcopy(self.state)
                self.actor_decoder.decoder = tc.HandDecoder(
                    self.actor_decoder.decoder,
                    width,
                    tile_heads=tile_heads,
                    reads=table_reads,
                    fusion=table_fusion,
                    table_self=table_self,
                )
                self.critic_decoder = deepcopy(self.actor_decoder.decoder)
                self.public_state = nn.Linear(5, width)
                self.opponents.use_table_seats(width)
            if final_read is not None:
                reader = self.opponents.tiles
                reader.final_read = final_read
                reader.local_supervision = local_supervision
                if final_read == "split":
                    reader.table_read = deepcopy(reader.private_read)
        # Remove the unused readouts after initialization so every retained
        # projection starts with exactly the same weights across WD/WE/WF.
        if pooled_value:
            self.critic_forecast.read = None
            self.critic_forecast.norm = None
        if no_prediction_bias:
            self.opponents.actor = self.opponents.value = None
            del self.critic_features.q["risk"]
            if self.open_hand is not None:
                self.open_hand.bias = None
                del self.critic_features.q["open_bias"]

        self.wait_profiles = wait_profiles
        if wait_profiles and not (
            independent_hand and opponent_tiles and table_context
        ):
            raise ValueError(
                "wait profiles require independent hand and four table queries"
            )
        self.independent_hand = independent_hand
        self.hand_observer = None
        if independent_hand:
            with torch.random.fork_rng(devices=[]):
                original = self.actor_decoder.forecast
                # Only forecast readouts cross into the policy. Keep the public
                # seat input at its native width when widening this tower.
                same = hand_width == width
                private = (
                    original
                    if same
                    else HandForecast(
                        hand_width,
                        rank_forecast=rank_forecast,
                        rank_utility=self.rank_utility,
                    )
                )
                if not calculated_hand:
                    self.hand_observer = HandObserver(
                        hand_width,
                        GLOBAL,
                        _encoder(hand_width, hand_observer_layers),
                        self.actions if same else action_encoder(hand_width),
                        private.predict,
                        future_deal=not turn_forecasts,
                        seat_width=width,
                        goals=goals,
                        seat_fields=self.seat_fields,
                    )
                if actor_placement:
                    self.placement_head = placement.RankForecast(
                        width,
                        self.rank_utility,
                        hand_end=True,
                        actor=True,
                        all_seats=all_seat_ranks,
                        joint=joint_ranks,
                    )
                else:
                    self.placement_head = private.ranks
                    self.placement_state = nn.Linear(20, hand_width)
                if calculated_hand:
                    self.calibration = nn.Linear(len(calc.SCALES), 1)
                    nn.init.zeros_(self.calibration.weight)
                    nn.init.zeros_(self.calibration.bias)
                    fields = calc.INPUTS
                    if placement_outcomes and not actor_placement:
                        self.placement_head = placement.RankForecast(
                            hand_width, self.rank_utility, hand_end=True
                        )
                        response = rival_model.Responses
                        fields = calc.placement_width(
                            response.PERSONAL + response.OUTCOMES
                        )
                        if public_interaction:
                            fields = calc.placement_width(0) + 4 * wu_interaction.FIELDS
                    if not actor_placement:
                        self.placement_option = nn.Linear(
                            fields, hand_width, bias=False
                        )
                    self.actor_decoder.forecast = calc.CalculatedInput(
                        width,
                        rival_settlement=rival_settlement,
                        hand_end=placement_outcomes,
                        quotes_only=actor_placement,
                    )
                    # Retain the separate supervised call task with a linear readout.
                    self.open_hand.predict = nn.Linear(
                        calc.INPUTS + CALL_FEATURES - 1, 3
                    )
                else:
                    self.actor_decoder.forecast = ForecastInput(
                        width, original, future_deal=not turn_forecasts
                    )
                    if score_routes:
                        self.hand_observer.predict[-1] = nn.Linear(
                            hand_width, hf.WAIT_LOGITS.stop - hf.COMPOSITES
                        )
                        self.actor_decoder.forecast.compact_waits = compact_waits
                        forecast_fields = hf.GROSS + 1 - hf.COMPOSITES
                        if compact_waits:
                            forecast_fields += wp.WIDTH - hf.FACES
                        self.actor_decoder.forecast.project = nn.Linear(
                            forecast_fields, width, bias=False
                        )
                        self.actor_decoder.forecast.overtake = nn.Linear(
                            overtake.FIELDS, width, bias=False
                        )
                if score_routes:
                    self.public_inputs["locked_yaku"] = nn.Linear(
                        fixed_fields, width, bias=False
                    )
                    # Retain the old serialized rows while omitting the
                    # composite suit routes in all three outcome encoders.
                    self.actions.outcomes.only_single_routes()
                    if not calculated_hand:
                        self.hand_observer.actions.outcomes.only_single_routes()
                    self.critic_features.actions.outcomes = deepcopy(
                        self.actions.outcomes
                    )
                    # CalculatedInput initializes all its own columns.
                    if not calculated_hand:
                        nn.init.xavier_uniform_(
                            self.actor_decoder.forecast.project.weight, gain=0.2
                        )
                    nn.init.xavier_uniform_(self.actor_targets.weight, gain=0.2)
                    nn.init.xavier_uniform_(self.actor_seats.weight, gain=0.2)
                    self.critic_targets = deepcopy(self.actor_targets)
                    self.critic_seats = deepcopy(self.actor_seats)
                self.critic_forecast.early = deepcopy(self.actor_decoder.forecast)
                self.critic_forecast.prospects = None
                self.critic_forecast.rank_project = None
                # Equal initial features and operations, separate parameter storage.
                for name in self.critic_inputs:
                    self.critic_inputs[name] = deepcopy(getattr(self, name))
                self.critic_forecast.risk = deepcopy(self.opponents.advice)
                self.critic_forecast.call_risk = deepcopy(self.opponents.calls.project)

        if wait_profiles:
            with torch.random.fork_rng(devices=[]):
                self.opponents.wait_head = wp.SeatHead(
                    self.opponents.tiles.count.in_features, whole=whole_waits
                )
                if not calculated_hand:
                    self.hand_observer.enable_wait_profiles(
                        hand_width, compact=compact_waits
                    )
                if whole_waits:
                    if not compact_waits:
                        self.hand_observer.whole = nn.Linear(hand_width, wp.S)
                    if not calculated_hand:
                        self.hand_observer.decision_projection = nn.Linear(
                            decision_risk.FIELDS, hand_width, bias=False
                        )
                    self.actor_decision = nn.Linear(
                        decision_risk.FIELDS, width, bias=False
                    )
                    self.critic_decision = deepcopy(self.actor_decision)
                if river_counts:
                    self.opponents.wait_head.count_weight = nn.Parameter(
                        torch.zeros(wp.P)
                    )
                if direct_yaku:
                    self.hand_observer.enable_yaku_distances()
                if not compact_waits:
                    self.actor_decoder.forecast.wait_project = nn.Linear(
                        wp.FACES * wp.WIDTH, width, bias=False
                    )
                    self.critic_forecast.early.wait_project = deepcopy(
                        self.actor_decoder.forecast.wait_project
                    )
                self.actor_wait = nn.Linear(4 * wp.WIDTH, width, bias=False)
                self.critic_wait = deepcopy(self.actor_wait)
                self.actor_wait_position = nn.Linear(wp.P, width, bias=False)
                self.critic_wait_position = deepcopy(self.actor_wait_position)

        if turn_forecasts:
            with torch.random.fork_rng(devices=[]):
                self.draw_belief = draw_belief.DrawBelief()
                self.opponent_scores = score_forecast.ScoreHead(width)
                self.actor_scores = nn.Linear(
                    score_forecast.FEATURES, width, bias=False
                )
                self.critic_scores = deepcopy(self.actor_scores)
                if not calculated_hand:
                    self.hand_observer.turn_head = nn.Linear(hand_width, tf.HORIZON)
                    self.actor_decoder.forecast.turn_project = nn.Linear(
                        tf.HORIZON, width, bias=False
                    )
                signals = draw_belief.FEATURES + (
                    overtake.SCENARIOS if score_routes else 0
                )
                if compact_waits:
                    signals += wp.CHANGE_FIELDS
                if draw_recovery:
                    signals += recovery.FIELDS
                self.actions.outcomes.belief = nn.Linear(signals, width, bias=False)
                self.critic_features.actions.outcomes.belief = deepcopy(
                    self.actions.outcomes.belief
                )
                if not calculated_hand:
                    self.hand_observer.actions.outcomes.belief = (
                        deepcopy(self.actions.outcomes.belief)
                        if hand_width == width
                        else nn.Linear(signals, hand_width, bias=False)
                    )
                    self.critic_forecast.early.turn_project = deepcopy(
                        self.actor_decoder.forecast.turn_project
                    )
                self.actor_frontier = nn.Linear(7, width, bias=False)
                self.critic_frontier = deepcopy(self.actor_frontier)
                if action_payments and not calculated_hand:
                    self.hand_observer.score_head = score_forecast.ScoreHead(hand_width)
                    self.hand_observer.payment_head = payments.PaymentHead(hand_width)
                    self.actor_decoder.forecast.settlement = nn.Linear(
                        score_forecast.FEATURES + payments.FEATURES, width, bias=False
                    )
                    self.critic_forecast.early.settlement = deepcopy(
                        self.actor_decoder.forecast.settlement
                    )
        if score_routes:
            # Policy-only projections. Preserve the fitted observers and start
            # with zero effect on both decisions and values.
            with torch.random.fork_rng(devices=[]):
                self.actor_near_safe = nn.Linear(NEAR_SAFETY, width, bias=False)
                self.actions.outcomes.wait_safety = nn.Linear(
                    WAIT_SAFETY, width, bias=False
                )
                nn.init.zeros_(self.actor_near_safe.weight)
                nn.init.zeros_(self.actions.outcomes.wait_safety.weight)
                self.critic_near_safe = deepcopy(self.actor_near_safe)
                self.critic_features.actions.outcomes.wait_safety = deepcopy(
                    self.actions.outcomes.wait_safety
                )
                if compact_waits and not calculated_hand:
                    self.actor_decoder.forecast.reset_joint_projections()
                    self.critic_forecast.early = deepcopy(self.actor_decoder.forecast)
                if face_memory or hand_table:
                    fields = tc.FACE_FIELDS + (
                        wp.CURRENT_FIELDS if compact_waits else 0
                    )
                    if draw_recovery:
                        fields += recovery.FACE_FIELDS
                if face_memory:
                    self.actor_table.inventory = self.critic_table.inventory = None
                    fields += ron_prices.FIELDS if ron_distribution else 0
                    self.actor_table.faces = nn.Linear(fields, width)
                    self.critic_table.faces = deepcopy(self.actor_table.faces)
                    self.player_forecast.face_memory = True
                    self.critic_forecast.face_memory = True
                    self.player_forecast.project = nn.Linear(
                        1 + len(hf.TIMES), width, bias=False
                    )
                    if table_details:
                        self.actor_table.enable_details(width)
                        self.critic_table = deepcopy(self.actor_table)
                        nn.init.xavier_uniform_(self.player_forecast.project.weight)
                    else:
                        nn.init.zeros_(self.player_forecast.project.weight)
                    self.critic_forecast.players = deepcopy(
                        self.player_forecast.project
                    )

        if token_roles:
            with torch.random.fork_rng(devices=[]):
                self.token_roles = tc.TokenRoles(width)
                self.critic_inputs.token_roles = deepcopy(self.token_roles)
                self.public_inputs.token_roles = deepcopy(self.token_roles)
        if hand_melds and not calculated_hand:
            with torch.random.fork_rng(devices=[]):
                self.hand_observer.enable_melds(KINDS)
        if hand_table:
            with torch.random.fork_rng(devices=[]):
                self.hand_observer.enable_table(fields, hand_table_mode)
                self.hand_observer.hand_only = hand_late_context
        if observer_face_self:
            with torch.random.fork_rng(devices=[]):
                self.opponents.tiles.enable_face_mix()

        if decision_tokens:
            self.hand_input = decisions.HandInput(width)
            self.critic_inputs.hand_input = deepcopy(self.hand_input)
            self.public_inputs.token_input = decisions.Adapter(width)
            self.public_inputs.announcements = decisions.Announcements(width)
            self.actions.joint_options = self.critic_features.actions.joint_options = (
                True
            )
            self.actions.outcomes.pending = nn.Linear(2, width, bias=False)
            self.critic_features.actions.outcomes.pending = deepcopy(
                self.actions.outcomes.pending
            )
            reader = self.opponents.tiles
            if ron_distribution:
                self.opponents.points = ron_prices.RonPrices(reader.read.embed_dim)
                self.ron_hand = nn.Linear(ron_prices.FIELDS, width, bias=False)
                self.critic_features.ron_hand = deepcopy(self.ron_hand)
            reader.token_input = decisions.Adapter(reader.read.embed_dim)
            reader.seat_summary = nn.Parameter(torch.randn(reader.read.embed_dim) * 0.1)
            if draw_gate_layer > min(
                len(self.actor_decoder.decoder.layers), len(self.critic_decoder.layers)
            ):
                raise ValueError("WU needs a joint layer after the draw gate")
            self.actions.draw_encoder = decisions.DrawEncoder(
                width, layer=draw_gate_layer
            )
            self.critic_features.actions.draw_encoder = deepcopy(
                self.actions.draw_encoder
            )
            self.actor_table.keep_own_calls = self.critic_table.keep_own_calls = True
            self.critic_value_token = nn.Parameter(torch.randn(1, 1, width) * 0.1)
            self.actor_decoder.decoder.alternatives = decisions.Alternatives(
                width,
                self.encoder.layers[0].self_attn.num_heads,
                len(call_heads.INCOMING_ACTIONS),
            )
            self.critic_decoder.alternatives = deepcopy(
                self.actor_decoder.decoder.alternatives
            )
            # WU reads declarations separately, so remove WT's early scatter.
            self.actor_decoder.decoder.declaration = self.critic_decoder.declaration = (
                None
            )
            self.actor_decoder.forecast.reach = self.critic_forecast.early.reach = None

            if wu_arch:
                # The FTT preset uses one width end to end. Keep projections
                # only for older checkpoints and explicit mixed-width runs.
                for tower, name, decoder, features, gate in (
                    (
                        "actor",
                        "encoder",
                        self.actor_decoder.decoder,
                        self.actions,
                        "draw_gate_layer",
                    ),
                    (
                        "critic",
                        "critic_encoder",
                        self.critic_decoder,
                        self.critic_features.actions,
                        "critic_draw_gate_layer",
                    ),
                ):
                    dim = wu_arch[tower + "_width"]
                    depth = wu_arch[tower + "_layers"]
                    if not 1 <= wu_arch[gate] < depth:
                        raise ValueError("WU needs a joint layer after the draw gate")
                    if width != dim:
                        setattr(self, name, _encoder(dim, 1))
                        decoder.alternatives.project_in = nn.Linear(width, dim)
                        decoder.alternatives.project_out = nn.Linear(dim, width)
                    if width != dim or len(decoder.layers) != depth - 1:
                        decoder.layers = _encoder(dim, depth - 1).layers
                    if width != dim or wu_arch["draw_width"] != 24:
                        features.draw_encoder = decisions.DrawEncoder(
                            dim, wu_arch["draw_width"], input_width=width
                        )
                    features.draw_encoder.layer = wu_arch[gate]
        if critic_mode not in ("ppo", "vrpo") or (
            critic_mode == "vrpo" and not decision_tokens
        ):
            raise ValueError("central critic requires WU")
        if reader_ffn and reader_layers is None:
            raise ValueError("reader FFN requires joint reader layers")
        self.early_faces = early_faces
        if early_faces and not (
            reader_counts_only and self.seat_focus and self.table_context
        ):
            raise ValueError("early faces require a seat-local counts-only reader")
        if reader_counts_only and (reader_layers is None or hand_ron):
            raise ValueError("counts only requires a joint reader without hand ron")
        if hand_ron and (not reader_ffn or (reader_layers or 0) < 2):
            raise ValueError("hand ron requires at least two joint FFN layers")
        if reader_all_rivers and (not reader_ffn or (reader_layers or 0) < 2):
            raise ValueError("all rivers requires at least two joint FFN layers")
        if reader_discard_sources and not reader_passage:
            raise ValueError("discard sources require passage evidence")
        if reader_passage and reader_layers is None:
            raise ValueError("passage evidence requires joint reader layers")
        if reader_layers is not None:
            if reader_layers < 1 or not decision_tokens:
                raise ValueError(
                    "reader depth requires positive layers and WU decision tokens"
                )
            with torch.random.fork_rng(devices=[]):
                reader = self.opponents.tiles
                encoder = (
                    _encoder(reader.read.embed_dim, reader_layers)
                    if reader_ffn
                    else None
                )
                reader.join_hand(reader_layers, encoder=encoder)
                reader.all_rivers = reader_all_rivers
                if reader_passage:
                    reader.discard_sources = reader_discard_sources
                    fields = PASSAGE_FIELDS + (
                        SOURCE_FIELDS if reader_discard_sources else 0
                    )
                    reader.passage = nn.Linear(
                        fields, reader.local.out_features, bias=False
                    )
                    nn.init.zeros_(reader.passage.weight)
                    # Separate policy weights. Only the public facts are shared.
                    draw_dim = self.actions.draw_encoder.face.size(-1)
                    self.actor_passage = nn.Linear(
                        3 * fields
                        + (wu_interaction.RELEASE if public_interaction else 0),
                        width + draw_dim,
                        bias=False,
                    )
                    nn.init.zeros_(self.actor_passage.weight)
                if reader_counts_only:
                    reader.face_key = nn.Linear(
                        reader.local.out_features, width, bias=False
                    )
                if early_faces:
                    # Public counts and dora only. Private blockers are added
                    # after the first layer, separately for each rival.
                    reader.opening = nn.Linear(
                        11 + (fields if reader_passage else 0), width
                    )
                    dim = reader.local.out_features
                    reader.bridge = (
                        nn.Identity()
                        if predictor_width == dim
                        else nn.Linear(predictor_width, dim, bias=False)
                    )
                if hand_ron:
                    # Start at the original logit, preserving every shared weight.
                    dim = reader.local.out_features
                    reader.hand_ron = nn.Sequential(
                        nn.Linear(2 * dim, dim),
                        nn.GELU(),
                        nn.Linear(dim, 1, bias=False),
                    )
                    nn.init.zeros_(reader.hand_ron[-1].weight)
        if (
            oracle_forecast or not oracle_risk or not oracle_predictor
        ) and critic_mode != "vrpo":
            raise ValueError("Oracle options require VRPO")
        self.oracle_forecast = oracle_forecast
        self.oracle_predictor = oracle_predictor
        self.oracle_risk = oracle_risk and oracle_predictor
        self.critic_mode = critic_mode
        self.central = None
        if critic_mode == "vrpo":
            # Both regimes score actions with the same seat-conditioned map.
            # V is always the policy expectation, including single-hand drills.
            del self.critic_features["q"]
            self.critic = None
            self.value_head = "expected_q"
            with torch.random.fork_rng(devices=[]):
                self.central = vrpo.Central(width, forecast=oracle_forecast)
        self.event_training = None
        if river_risk or meld_yaku:
            self.register_buffer(
                "event_seed", torch.zeros((), dtype=torch.long), persistent=False
            )
            # Keep all shared weights identical for same-seed ablations.
            with torch.random.fork_rng(devices=[]):
                extra = 0
                if river_risk:
                    self.opponents.river_risk = event_forecast.RiverRisk(width)
                    extra += event_forecast.RIVER_FIELDS
                if meld_yaku:
                    self.opponents.meld_yaku = event_forecast.MeldYaku(
                        width,
                        flush_profiles=flush_profiles,
                        outside_profiles=outside_profiles,
                        concealed_profiles=concealed_profiles,
                    )
                    if flush_profiles:
                        # Shared public flush head replaces two independent seat logits.
                        self.player_forecast.yaku = nn.Linear(
                            width, 1 + len(hf.SINGLE_GOALS) - 2
                        )
                        self.actor_flush = nn.Linear(5, width, bias=False)
                        self.actor_suits = nn.Linear(4, width, bias=False)
                        self.critic_suits = nn.Linear(4, width, bias=False)
                    self.actor_yaku_families = nn.Linear(
                        len(event_forecast.FAMILIES), width, bias=False
                    )
                    if outside_profiles:
                        # Preserve the policy exactly at the first resumed inference.
                        with torch.random.fork_rng(devices=[]):
                            self.actor_outside = nn.Linear(4, width, bias=False)
                            nn.init.zeros_(self.actor_outside.weight)
                    if concealed_profiles:
                        with torch.random.fork_rng(devices=[]):
                            self.actor_concealed = nn.Linear(
                                len(event_forecast.CONCEALED), width, bias=False
                            )
                            nn.init.zeros_(self.actor_concealed.weight)
                    extra += event_forecast.MELD_FIELDS
                river = self.actor_table.river
                extended = nn.Linear(river.in_features + extra, width, bias=False)
                with torch.no_grad():
                    extended.weight[:, : river.in_features].copy_(river.weight)
                self.actor_table.river = extended
        if actor_later_calls:
            # Reuse the tile projection and start with zero influence from the
            # new channels. Keep the Critic and the predictor unchanged.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                old = self.actor_decision
                self.actor_decision = nn.Linear(
                    old.in_features + event_forecast.LATER_FIELDS,
                    old.out_features,
                    bias=False,
                )
                self.actor_decision.weight[:, : old.in_features].copy_(old.weight)
                self.actor_decision.weight[:, old.in_features :].zero_()
        if not oracle_predictor:
            with torch.random.fork_rng(devices=[]):
                self._build_oracle_inputs(width, rival_settlement)
        self.oracle_draws = oracle_draws
        if oracle_draws:
            if oracle_predictor or not oracle_forecast:
                raise ValueError(
                    "oracle_draws requires an independent four-seat oracle"
                )
            with torch.random.fork_rng(devices=[]):
                draw = self.critic_features.actions.draw_encoder
                draw.switch = nn.Linear(2, draw.face.size(-1), bias=False)
                self.critic_calculation.draw = nn.Linear(1, width, bias=False)
                self.central.forecast.draw = nn.Linear(1, width, bias=False)
                for head in (
                    draw.switch,
                    self.critic_calculation.draw,
                    self.central.forecast.draw,
                ):
                    nn.init.zeros_(head.weight)
        self.canonical_suits = canonical_suits
        if canonical_suits:
            if not (decision_tokens and self.calculated_hand and reader_layers):
                raise ValueError("canonical suits require the WU joint reader")
            with torch.random.fork_rng(devices=[]):
                for tower in (
                    self.actor_table,
                    self.critic_table,
                    self.opponents.tiles,
                ):
                    tower.green = nn.Linear(1, width, bias=False)
                    nn.init.normal_(tower.green.weight, std=0.02)

        if action_outcomes and not opponent_style:
            raise ValueError("action_outcomes requires opponent_style")
        if pair_hands and not opponent_style:
            raise ValueError("pair_hands requires opponent_style")
        if matchup_forecast and not opponent_style:
            raise ValueError("matchup_forecast requires opponent_style")
        if (
            rival_settlement
            and not public_interaction
            and not (matchup_forecast and pair_hands)
        ):
            raise ValueError(
                "rival_settlement requires matchup_forecast and pair_hands"
            )
        if pair_input_mlp and not pair_hands:
            raise ValueError("pair_input_mlp requires pair_hands")
        if pair_melds and not (pair_hands and self.hand_melds):
            raise ValueError("pair_melds requires pair_hands and expanded melds")
        if placement_outcomes and not (
            (action_outcomes or public_interaction)
            and rival_settlement
            and calculated_hand
            and rank_forecast
        ):
            raise ValueError(
                "placement_outcomes requires matchup outcomes and settlement forecasts"
            )
        if actor_placement and not (public_interaction and decision_tokens):
            raise ValueError("actor_placement requires public WU decision tokens")
        if public_latent and not (
            actor_placement and not oracle_predictor and canonical_suits
        ):
            raise ValueError(
                "public_latent requires canonical public WU with Actor rank head and independent critic"
            )
        if public_hybrid and not public_latent:
            raise ValueError("public_hybrid requires public_latent")
        self.public_latent = public_latent
        self.public_hybrid = public_hybrid
        self.latent_only = public_latent and not public_hybrid
        if all_seat_ranks and not actor_placement:
            raise ValueError("all_seat_ranks requires actor_placement")
        if joint_ranks and not all_seat_ranks:
            raise ValueError("joint_ranks requires all_seat_ranks")
        self.actor_placement = actor_placement
        self.all_seat_ranks = all_seat_ranks
        self.joint_ranks = joint_ranks
        self.public_interaction = public_interaction
        if public_interaction:
            reader = self.opponents.tiles
            if not (
                reader_counts_only
                and early_faces
                and reader_passage
                and reader.local_supervision
                and reader.seat_summary is not None
                and reader.player.out_features == width
                and placement_outcomes
                and not opponent_style
                and not self.actor_seat_latent
            ):
                raise ValueError(
                    "public interaction requires the four-seat FTT placement reader"
                )
            with torch.random.fork_rng(devices=[]):
                reader.interaction = wu_interaction.Interaction(width)
                self.actor_interaction = nn.Linear(
                    wu_interaction.ACTOR, width, bias=False
                )
                nn.init.zeros_(self.actor_interaction.weight)
                self.actor_fixed_draw = nn.Linear(1, width, bias=False)
                draw = self.actions.draw_encoder
                draw.switch = nn.Linear(2, draw.face.size(-1), bias=False)
        self.detailed_routes = detailed_routes
        if detailed_routes:
            from . import wu_routes

            if not public_interaction:
                raise ValueError("detailed_routes requires public_interaction")
            for actions in (self.actions, self.critic_features.actions):
                wu_routes.install(actions)
        self.dora_profiles = dora_profiles
        if dora_profiles:
            from . import dora_forecast

            if not public_interaction:
                raise ValueError("dora_profiles requires public_interaction")
            with torch.random.fork_rng(devices=[]):
                self.opponents.dora = dora_forecast.DoraHead(width)
                self.actor_dora = nn.Linear(dora_forecast.ACTOR, width, bias=False)
                nn.init.zeros_(self.actor_dora.weight)
        self.placement_outcomes = placement_outcomes
        self.pair_melds = pair_melds
        self.pair_input_mlp = pair_input_mlp
        self.rival_settlement = rival_settlement
        self.matchup_forecast = matchup_forecast
        self.action_outcomes = action_outcomes
        self.opponent_style = opponent_style
        self.meld_visibility = meld_visibility
        if opponent_style or meld_visibility:
            if not (
                decision_tokens
                and self.calculated_hand
                and self.wait_profiles
                and not oracle_predictor
            ):
                raise ValueError(
                    "WU response forecasts require the independent oracle and public reader"
                )
            with torch.random.fork_rng(devices=[]):
                if opponent_style:
                    reader = self.opponents.tiles
                    if (
                        not reader_counts_only
                        or reader.joint_encoder is None
                        or len(reader.joint_encoder.layers) < 2
                        or reader.seat_summary is None
                    ):
                        raise ValueError(
                            "WU matchup tokens need two or more joint 34-face layers with seat summaries"
                        )
                    reader.pair_hands = pair_hands
                    dim = reader.player.out_features
                    if early_faces and pair_hands:
                        reader.pair_opening_layers = len(self.public_encoder.layers)
                    hand_dim = predictor_width if reader.pair_opening_layers else dim
                    reader.matchup = nn.Linear(2 * hand_dim + 24, hand_dim)
                    self.opponents.responses = rival_model.Responses(
                        self.opponents.ready_wait.in_features,
                        dim,
                        outcomes=action_outcomes,
                        pair_hands=pair_hands,
                        pair_melds=pair_melds,
                        hand_dim=hand_dim,
                        forecast_fields=calc.MATCHUP_FIELDS if matchup_forecast else 0,
                        settlement_fields=calc.SETTLEMENT_FIELDS
                        if rival_settlement
                        else 0,
                    )
                    self.actor_style = nn.Linear(
                        2 * self.opponents.responses.PUBLIC
                        + 4 * self.opponents.responses.PERSONAL
                        + 1,
                        width,
                        bias=False,
                    )
                    nn.init.zeros_(self.actor_style.weight)
                    self.actor_matchup = nn.Linear(
                        6 * self.opponents.responses.PERSONAL, width, bias=False
                    )
                    nn.init.zeros_(self.actor_matchup.weight)
                    self.actor_fixed_draw = nn.Linear(1, width, bias=False)
                    nn.init.zeros_(self.actor_fixed_draw.weight)
                    if action_outcomes:
                        count = rival_model.Responses.OUTCOMES
                        self.actor_outcome_seats = nn.Linear(
                            4 * count, width, bias=False
                        )
                        self.actor_outcomes = nn.Linear(6 * count, width, bias=False)
                        draw = self.actions.draw_encoder
                        draw.switch = nn.Linear(2, draw.face.size(-1), bias=False)
                        for head in (
                            self.actor_outcome_seats,
                            self.actor_outcomes,
                            draw.switch,
                        ):
                            nn.init.zeros_(head.weight)
                if meld_visibility:
                    self.actor_meld_visibility = nn.Linear(3, width, bias=False)
                    nn.init.zeros_(self.actor_meld_visibility.weight)

            if rival_settlement:
                self.register_load_state_dict_pre_hook(calc.load_split_settlement)
            if pair_input_mlp:
                with torch.random.fork_rng(devices=[]):
                    reader.pair_input = decisions.Adapter(hand_dim)
                    # Identity at upgrade. Keep the hidden layer trainable.
                    nn.init.zeros_(reader.pair_input.mlp[-1].weight)
                    nn.init.zeros_(reader.pair_input.mlp[-1].bias)

        if public_interaction:
            for actions in (self.actions, self.critic_features.actions):
                if hasattr(actions.draw_encoder, "switch"):
                    actions.draw_encoder.enable_prices()
        if public_latent:
            wu_latent.install(self, width)

    def _build_oracle_inputs(self, width, rival_settlement):
        """Keep the centralized tower independent of all learned observer outputs."""
        self.critic_opponents = self.critic_forecast = None
        self.critic_routes = self.critic_wait = self.critic_wait_position = None
        self.critic_scores = self.critic_rank_risk = None
        for name in ("self_visibility", "tile_beliefs", "ron_hand"):
            if name in self.critic_features:
                del self.critic_features[name]
        self.critic_table.prediction = None
        face_width = self.critic_table.faces.in_features - (
            tc.FACE_FIELDS - tc.FACE_FACTS
        )
        if self.ron_distribution:
            face_width -= ron_prices.FIELDS
        self.critic_table.faces = nn.Linear(face_width, width)
        self.critic_calculation = calc.CalculatedInput(
            width, oracle=True, rival_settlement=rival_settlement
        )
        self.critic_decision = nn.Linear(decision_risk.KNOWN_FIELDS, width, bias=False)
        outcomes = self.critic_features.actions.outcomes
        outcomes.pending = None
        # Drop three public visibility estimates and two predicted offers.
        outcomes.routes = nn.Linear(outcomes.routes.in_features - 3, width, bias=False)
        outcomes.belief = nn.Linear(outcomes.belief.in_features - 2, width, bias=False)

    @latency.timed("preview")
    @torch.no_grad()
    def preview_tensor(self, rows):
        # Preview rows have no resolved declaration pair yet. Both conditional
        # logits come from this actor; the critic never proposes a discard.
        inputs = self._inputs(rows)
        capture = None
        if self.independent_hand and getattr(rows, "links", None):
            capture = preview_reuse.Predictions(self, len(rows))
        _, _, selected = self(
            inputs,
            actor_only=True,
            return_discard_risks=True,
            _wu_preview=True,
            _capture=capture,
        )
        if capture is not None:
            rows.predictions = capture
        return selected

    @staticmethod
    def preview_choices(inputs, scores, risks, visibility=None, ready=None):
        declared = inputs[2][..., 1] == 1
        plain = scores.masked_fill(declared, -torch.inf).argmax(1)
        reach = scores.masked_fill(~declared, -torch.inf).argmax(1)
        # Gather on the actor device. Neither the score
        # nor the hypothetical choice becomes an additional PPO action.
        chosen = risks[torch.arange(len(plain), device=plain.device), plain]
        result = torch.cat(
            (plain[:, None], reach[:, None], chosen.flatten(1).float()), 1
        )
        # These rows already ran the public encoder for the post-meld view
        # and the scored tenpai cuts. Use only the greedy cut, never the wall.
        fields = result.new_zeros((len(result), 3))
        if visibility is not None:
            rows = inputs[7]
            mask = (rows[..., 0] == plain[:, None] + 1) & (visibility[..., 0] > 0)
            weight = mask.float() * rows[..., 22].float()
            # One vote per unseen copy, even if a wait has both win modes.
            keys = (rows[..., 2].long() - 1) % 68
            repeat = weight.new_zeros(len(result), 68).scatter_add_(
                1, keys, mask.float()
            )
            weight = weight / repeat.gather(1, keys).clamp_min(1)
            mean = (visibility[..., 1:3] * weight[..., None]).sum(1) / weight.sum(
                1, keepdim=True
            ).clamp_min(1)
            fields = torch.cat((ready[:, 0].float(), mean), -1)
        return torch.cat((result, fields), -1)

    def greedy_previews(self, rows):
        # Scalar environments and reference checks only.
        result = self.preview_tensor(rows)
        return [(int(a), int(b), risk) for a, b, *risk in result.tolist()]

    def encode(self, observation, *, followups=None):
        if self.decision_tokens and followups is None:
            from .wt_batch import encode_batch

            return encode_batch(self, [observation])[0]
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
            yaku_widths=self.yaku_widths,
            discard_context=self.discard_context,
            call_routes=self.call_routes,
            immediate=self.has_forecast,
            match_format=self.match_format,
            tile_safety=self.tile_safety,
            rank_forecast=self.rank_forecast,
            rank_utility=self.rank_utility,
            extended_plans=self.extended_plans,
            grouped_responses=self.grouped_responses,
            marked_offer=self.call_head == "incoming" and not self.decision_tokens,
            wait_profiles=self.wait_profiles,
            draw_masks=self.turn_forecasts,
            draw_recovery=self.draw_recovery,
            decision_tokens=self.decision_tokens,
            followups=followups,
            whole_waits=self.whole_waits,
        )

    @latency.timed("inputs")
    def _inputs(self, observations, *, fused_upload=True):
        if self.decision_tokens:
            from . import wu_rollout
            from .wt_batch import encode_batch

            ready = getattr(observations, "linked_inputs", None)
            if ready is not None:
                observations.linked_inputs = None
                return preview_reuse.attach(ready, observations)
            batch = list(observations)
            if batch and isinstance(batch[0], wu_rollout.Row):
                return wu_rollout.gather(batch, self.state.weight.device)
            pending = [o for o in batch if not isinstance(o, Encoded)]
            if pending:
                encoded = encode_batch(self, pending)
                if len(pending) == len(batch):
                    observations = batch = encoded
                else:
                    ready = iter(encoded)
                    batch = [
                        o if isinstance(o, Encoded) else next(ready) for o in batch
                    ]
            packed = getattr(observations, "packed_discard", None)
            if packed is not None:
                observations.packed_discard = None
                ready = packed.take(self, observations)
                if ready is not None:
                    if observations.verify_discard:
                        reference = self._inputs(list(observations), fused_upload=False)
                        for actual, expected in zip(ready, reference, strict=True):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    return preview_reuse.attach(ready, observations)
        else:
            batch = [
                o if isinstance(o, Encoded) else self.encode(o) for o in observations
            ]

        target = self.state.weight.device
        fused = (
            fused_upload
            and self.decision_tokens
            and target.type == "cuda"
            and self.compact_waits
            and self.draw_recovery
            and self.turn_forecasts
            and self.whole_waits
            and not self.opponent_history
        )
        staging = "cpu" if fused else target

        def pad(rows, dtype=np.int64):
            if fused and dtype == np.int64:
                # Keep compact replay arrays narrow until the GPU gather.
                dtype = np.result_type(*(x.dtype for x in rows))
            a = np.zeros((len(rows), max(map(len, rows)), rows[0].shape[1]), dtype)
            for i, row in enumerate(rows):
                a[i, : len(row)] = row
            return a

        choices = []
        for o in batch:
            if o.tokens.shape[1] != (
                response_decoder.OFFSET + 1 if self.grouped_responses else 9
            ):
                raise ValueError("observation has incompatible meld encoding")
            row = o.choices
            if self.structured_aux and row.shape[1] == 6:
                # The fixed opponent probe shares encoded discard rows across
                # models. A call requires the original public seat view.
                if o.offer in (KINDS.index(k) for k in CALLS):
                    raise ValueError("encode calls with structured_aux enabled")
                row = np.pad(row, ((0, 0), (0, CALL_FEATURES)))
            choices.append(row)
        host_tokens = pad([o.tokens for o in batch])
        host_choices = pad(choices)
        inputs = tuple(
            torch.as_tensor(a, device=staging)
            for a in (
                np.stack([o.state for o in batch]),
                host_tokens,
                host_choices,
                [o.offer for o in batch],
            )
        )
        if self.shape_projection is not None:
            inputs += (
                torch.as_tensor(np.stack([o.shape for o in batch]), device=staging),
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
                    device=staging,
                ),
            )
        if self.riichi_context:
            if any(o.riichi is None for o in batch):
                raise ValueError("encode observations with riichi_context enabled")
            inputs += (
                torch.as_tensor(np.stack([o.riichi for o in batch]), device=staging),
            )
        if self.actions is not None:
            if any(o.candidates is None for o in batch):
                raise ValueError("encode observations with action tokens enabled")
            if self.discard_context and any(
                o.candidates.shape[1]
                not in (2 + RESERVE_FIELDS, 2 + ROUTE_FIELDS + RESERVE_FIELDS)
                for o in batch
            ):
                raise ValueError("encode observations with discard context enabled")
            if self.yaku_widths and any(
                o.candidates.shape[1] < 2 + ROUTE_FIELDS for o in batch
            ):
                raise ValueError("encode observations with yaku widths enabled")
            inputs += (
                torch.as_tensor(pad([o.candidates for o in batch]), device=staging),
            )
        if self.yaku_features:
            if any(o.outcomes is None for o in batch):
                raise ValueError("encode observations with yaku features enabled")
            if self.plans and any(
                o.outcomes.shape[1] == yaku_distance.WIDTH for o in batch
            ):
                raise ValueError("encode observations with hand plans enabled")
            if self.has_forecast and any(
                o.outcomes.shape[1] < yaku_distance.WAIT_END for o in batch
            ):
                raise ValueError("encode observations with immediate waits enabled")
            outcome_width = (
                yaku_distance.EXTENDED_END
                + (draw_belief.FIELDS if self.turn_forecasts else 0)
                + (recovery.FIELDS if self.draw_recovery else 0)
                if self.extended_plans
                else yaku_distance.CALL_END
            )
            if self.call_routes and any(
                o.outcomes.shape[1] != outcome_width for o in batch
            ):
                raise ValueError("encode observations with call routes enabled")
            host_rows = pad([o.outcomes for o in batch])
            outcomes = torch.as_tensor(host_rows, device=staging)
            inputs += (outcomes,)
        if self.tile_safety:
            inputs += (
                torch.as_tensor(np.stack([o.safety for o in batch]), device=staging),
            )
        if self.rank_forecast:
            if any(o.rank_quotes is None for o in batch):
                raise ValueError("missing placement quotes")
            inputs += (
                torch.as_tensor(
                    pad([o.rank_quotes for o in batch], np.float32),
                    device=staging,
                ),
            )
        if self.extended_plans:
            if any(o.situation is None for o in batch):
                raise ValueError("missing extended situation")
            inputs += (
                torch.as_tensor(
                    np.stack([o.situation for o in batch]),
                    device=staging,
                ),
            )
        if self.draw_recovery and (self.face_memory or self.hand_table):
            if any(o.draw_faces is None for o in batch):
                raise ValueError("missing current-hand draw recovery")
            inputs += (
                torch.as_tensor(
                    np.stack([o.draw_faces for o in batch]),
                    device=staging,
                ),
            )
        if self.wait_profiles:
            if any(o.wait_codes is None for o in batch):
                raise ValueError("missing WI river and wait data")
            codes = pad([o.wait_codes for o in batch], np.int16)
            if fused:
                from .wu_transfer import upload

                ready = upload(batch, inputs, codes, target)
                return preview_reuse.attach(ready, observations)
            device = self.state.weight.device
            if self.compact_waits:
                # Collapse options before transfer. Keep each seat's public
                # river per face, including our actual pre-action river.
                inputs += (
                    torch.as_tensor(
                        np.bitwise_or.reduce(codes[:, 4:], axis=-1), device=device
                    ),
                    wp.current_batch(
                        batch, host_tokens, host_choices, host_rows, outcomes
                    )
                    if self.draw_recovery and self.turn_forecasts
                    else torch.as_tensor(
                        np.stack([wp.current_codes(o) for o in batch]), device=device
                    ),
                )
                codes = codes[:, :4]
            inputs += (torch.as_tensor(codes, device=device),)
        if self.decision_tokens:
            inputs += decisions.pack(batch, host_choices, inputs[2], outcomes)
            return preview_reuse.attach(inputs, observations)
        return inputs

    def action_logits(self, observations):
        return self(self._inputs(observations), actor_only=True)[0]

    def _public_memory(
        self,
        state,
        t,
        *,
        details=False,
        previous=None,
        flags=None,
        seat_memory=None,
        river_fields=None,
        pending=None,
        passage=None,
        green=None,
        self_only=False,
        personal=None,
        pair_padding=None,
    ):
        # Slice before self-attention. The full CLS and contextualized events
        # already contain private tiles, shape features and the legal offer.
        visible = t[:, PAD_HAND:]
        board = (
            tc.round_fields(state)
            if self.table_context
            else torch.cat((state[:, :20], state[:, 88:]), -1)
        )
        cls = self.public_state(board)
        inputs = self if self.public_inputs is None else self.public_inputs
        events = _tile_embeddings(inputs, visible)
        facts = None
        if self.opponent_tiles:
            extra, facts = self.opponents.tiles.public(visible)
            events = events + extra
            reader = self.opponents.tiles
            if reader.context is not None:
                fields = (
                    river_fields
                    if river_fields is not None
                    else river_features(
                        visible, state[:, 8:12], reader.discard, reader.riichi
                    )
                )
                events = events + reader.context(fields)
        prefix = cls[:, None]
        if self.table_context:
            seats = self.opponents.player(state, previous, flags)
            if self.score_routes:
                seats = seats + self.public_inputs.locked_yaku(
                    fixed_yaku(
                        visible, state, KINDS, flush_profiles=self.flush_profiles
                    )
                )
            if hasattr(inputs, "token_roles"):
                prefix, seats = inputs.token_roles(state, prefix, seats)
            prefix = torch.cat((prefix, seats), 1)
        x = torch.cat((prefix, events), 1)
        padding = F.pad(visible[..., 0] == 0, (prefix.size(1), 0), value=False)
        mask_events = visible
        history_size = x.size(1)
        if self.decision_tokens:
            announcements, absent, owners = inputs.announcements(
                inputs, visible, KINDS.index("riichi"), pending
            )
            x = torch.cat((x, announcements), 1)
            padding = torch.cat((padding, absent), 1)
            mask_events = torch.cat((visible, owners), 1)
            if self.early_faces:
                # Append face keys only to the encoder. Their seat labels
                # are for the attention mask, never part of river history.
                count = 1 if self_only else 4
                faces = reader.opening_faces(
                    inputs, seats[:, :count], visible, facts, passage, green
                ).flatten(1, 2)
                x = torch.cat((x, faces), 1)
                padding = F.pad(padding, (0, faces.size(1)))
                mask_events = torch.cat(
                    (mask_events, owners[:, :count].repeat_interleave(34, 1)), 1
                )
            x = inputs.token_input(x)
        encoded = self.public_in(x)
        if personal is not None:
            # Prefix the private rows for this read only. Public queries
            # never see these keys, including in the fused attention path.
            encoded = reader.opening_pairs(encoded, personal)
            if pair_padding is None:
                pair_padding = t[:, :PAD_HAND, 1] == 0
            hidden = F.pad(pair_padding.repeat(1, 3), (3, 0))
            scope = reader.seat_limits(mask_events, 0, pair_padding.size(1))
            prior = padding
            padding = torch.cat((hidden, padding), 1)
        if self.decision_tokens and wu_fast.fused(encoded):
            factors = (
                wu_fast.seat_factors(wu_fast.owners(mask_events))
                if self.seat_focus
                else None
            )
            if personal is not None:
                factors = reader._personal_factors(factors, 0, hidden.size(1), scope)
                if wu_fast.enabled("COMPACT_PAIRS"):
                    factors = wu_fast.pair_readout(factors)
            suffixes = {}
            for layer in self.public_encoder.layers:
                # Visibility consumes only public history. The announcement
                # and face tokens remain keys and values right to the end.
                readout = (
                    self_only
                    and not details
                    and layer is self.public_encoder.layers[-1]
                )
                encoded = wu_fast.block(
                    layer,
                    encoded,
                    padding,
                    history_size if readout else encoded.size(1),
                    factors,
                    suffixes=suffixes,
                )
            encoded = self.public_encoder.norm(encoded)
        else:
            attention_mask = None
            if self.seat_focus:
                from .opponent_tiles import seat_history_mask

                heads = self.public_encoder.layers[0].self_attn.num_heads
                attention_mask = seat_history_mask(mask_events, heads)
                if personal is not None:
                    attention_mask = reader._personal_mask(
                        attention_mask, 0, hidden, heads, prior, scope
                    )
            if self.decision_tokens and wu_fast.mixed(encoded):
                # Avoid the inference-only Transformer fast path under autocast.
                for layer in self.public_encoder.layers:
                    with wu_fast.precision(encoded):
                        encoded = tc.read_prefix(
                            layer,
                            encoded,
                            padding,
                            encoded.size(1),
                            mask=attention_mask,
                        )
                encoded = self.public_encoder.norm(encoded)
            else:
                encoded = self.public_encoder(
                    encoded, mask=attention_mask, src_key_padding_mask=padding
                )
        if self.early_faces and details:
            # Preserve the full Transformer width across the public/private
            # boundary. The smaller readout below serves the public heads.
            joined = reader.bridge(encoded)
            if personal is not None:
                length = hidden.size(1)
                encoded = encoded[:, length:]
                facts = (*facts, joined[:, length:], joined[:, :length])
            else:
                facts = (*facts, joined)
        encoded = self.public_out(encoded[:, :history_size])
        if seat_memory is not None:
            # Read each player's earlier hands from their contextualized public
            # seat, before private-hand correction.
            if not self.table_context:
                raise ValueError("player histories require public table seats")
            seats = encoded[:, 1:5]
            encoded = torch.cat(
                (encoded[:, :1], seats + seat_memory(seats), encoded[:, 5:]), 1
            )
        return (encoded, facts) if details else encoded

    @torch.no_grad()
    def _visibility(
        self, state, t, c, previous, riichi_info, rows, seat_memory=None, *, route=None
    ):
        """Public estimates after each tenpai discard, assuming it stands.

        WU also reads one pending announcement per declaring seat view. All
        legal declaration cuts share this public prior. Private waits are
        lookup keys only, applied after the predictor has produced 34 logits.
        """
        yd = yaku_distance
        if route is None:
            parent = (rows[..., yd.PARENT] - 1).clamp_min(0)
            quote = (rows[..., yd.MODE] == yd.RON) | (rows[..., yd.MODE] == yd.TSUMO)
            eligible = quote & (c[..., 0].gather(1, parent) == 1)
            bi, ri = eligible.nonzero(as_tuple=True)
            keys, inverse = (bi * c.size(1) + parent[bi, ri]).unique(
                return_inverse=True
            )
        else:
            parent = route.parent
            keys, pre = route.indices()
        result = state.new_zeros((*parent.shape, 5 if self.decision_tokens else 3))
        if self.decision_tokens:
            result[..., 3] = (c[..., 1].gather(1, parent) == 1) & (
                rows[..., yd.PARENT] > 0
            )
        if not len(keys):
            return result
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
        s[:, 4] = torch.where(declarations, 1, s[:, 4])
        flags = riichi_info[b]
        flags[:, 0, 0] = torch.where(
            declarations, first.to(flags.dtype), flags[:, 0, 0]
        )
        flags[:, 0, 1] = declarations.to(flags.dtype)
        flags[:, 0, 2] += state[b, 4].to(flags.dtype)
        pending = None
        post = len(b)
        if self.decision_tokens:
            # Read the same history with the declaration alone. The stick,
            # ippatsu and river change only in the post-discard alternatives.
            if route is None:
                pre = (c[..., 1] == 1).any(1).nonzero(as_tuple=True)[0]
            b = torch.cat((b, pre))
            pending = torch.arange(len(b), device=t.device) >= post
            before = F.pad(t[pre], (0, 0, 0, 1))
            before[:, :PAD_HAND] = 0
            public = torch.cat((public, before))
            baseline = state[pre]
            baseline[:, 20:88] = 0
            s = torch.cat((s, baseline))
            flags = torch.cat((flags, riichi_info[pre]))
        # Recompute the order from the projected river, including only the
        # discard (if any) actually visible in each hypothetical observation.
        if self.canonical_suits:
            view = wu_suits.View(wu_suits.public_order(public))
            public = view.tokens(public)
        past = previous[b] if previous is not None else None
        if self.decision_tokens:
            wu_fast.observe(len(s), extra=True)
        memory = self._public_memory(
            s,
            public,
            previous=past,
            flags=flags,
            seat_memory=seat_memory.select(b) if seat_memory is not None else None,
            pending=pending,
            green=self.opponents.tiles.green(view.green)
            if self.early_faces and self.canonical_suits
            else None,
            self_only=True,
        )
        q = self.opponents.public_queries(s, public, memory, past, flags)
        pred = self.opponents.ready_wait(q[:, 0])
        if self.opponents.river_risk is not None:
            correction = self.opponents.river_risk(
                memory[:, 5:], public[:, PAD_HAND:], self.opponents.tiles
            )
            pred = pred + F.pad(correction[:, 0], (1, 0))
        pred = pred.sigmoid()
        if self.canonical_suits:
            pred = wu_suits.replace_axis(pred, 1, view.back)
        if route is not None:
            return route.write(result, pred, rows, pre, post)
        wait = (rows[bi, ri, yd.WAIT] - 1) % 34
        ready = pred[inverse, 0]
        waiting = pred[inverse, 1 + wait]
        result[bi, ri, :3] = torch.stack(
            (torch.ones_like(ready), ready, waiting), -1
        ).to(result.dtype)
        if self.decision_tokens:
            prior = state.new_zeros((len(state), 34))
            prior[pre] = pred[post:, 1:].to(state.dtype)
            result[bi, ri, 4] = prior[bi, wait] * result[bi, ri, 3]
        return result

    def _opponent_outputs(
        self,
        state,
        t,
        h,
        previous,
        riichi_info,
        wait_codes,
        safety,
        seat_memory,
        actor_only,
        river_fields=None,
        passage=None,
        public_order=None,
        frozen_reader=False,
        response_shape=None,
        response_forecast=None,
        response_settlement=None,
        targets=None,
    ):
        if self.canonical_suits:
            if public_order is None:
                public_order = wu_suits.public_order(t)
            view = wu_suits.View(public_order)
            physical_codes = t[:, :PAD_HAND, 1]
            state, t = view.state(state), view.tokens(t)
            wait_codes = wu_suits.gather(wait_codes, view.faces, 2)
            passage = wu_suits.gather(passage, view.faces, 2)
            if h is not None:
                h = F.pad(
                    _tile_embeddings(self.public_inputs, t[:, :PAD_HAND]), (0, 0, 1, 0)
                )
        public = tile_inputs = personal = None
        rank_context = None
        if self.rank_targets:
            if targets is None:
                targets = placement.overtake_thresholds(state, self.defense_ladder)
            if self.rank_changes:
                rank_context = rank_risk.context(state, targets)
        if self.public_players:
            if self.decision_tokens:
                wu_fast.observe(len(state))
            # A standalone WU roll-in has no supervised targets. Its actor
            # learns the projections of detached evidence, never this reader.
            with torch.no_grad() if frozen_reader else nullcontext():
                green = (
                    self.opponents.tiles.green(view.green)
                    if self.canonical_suits
                    else None
                )
                pair_padding = layout = None
                if response_shape is not None:
                    if self.pair_melds:
                        # Use the reader's public suit order, not the Actor's.
                        layout = tc.full_hand(t, self.opponents.tiles)
                        pair_padding = layout.tokens[..., 0] == 0
                    personal = self.opponents.responses.personal(
                        state,
                        t[:, :PAD_HAND, 1].long(),
                        response_shape,
                        safety,
                        response_forecast,
                        response_settlement,
                        layout=layout,
                    )
                staged = (
                    personal is not None and self.opponents.tiles.pair_opening_layers
                )
                public_h, facts = self._public_memory(
                    state,
                    t,
                    details=True,
                    previous=previous,
                    flags=riichi_info,
                    seat_memory=seat_memory,
                    river_fields=river_fields,
                    passage=passage,
                    green=green,
                    personal=personal if staged else None,
                    pair_padding=pair_padding,
                )
                if staged:
                    facts, personal = facts[:-1], facts[-1]
                if pair_padding is not None:
                    personal = tc.MatchupHand(personal, pair_padding)
            if self.opponent_tiles:
                tile_inputs = public_h, facts, self.public_inputs.face
                if hasattr(self.public_inputs, "token_roles"):
                    tile_inputs += (
                        (
                            self.public_inputs.token_roles.face,
                            self.public_inputs.role.weight[1],
                        ),
                    )
                if self.canonical_suits:
                    tile_inputs += (green,)
            public = self.opponents.public_queries(
                state, t, public_h, previous, riichi_info
            )
        output = self.opponents(
            state,
            t,
            h if self.public_inputs is None or h is None else h.detach(),
            KINDS.index("discard"),
            KINDS.index("riichi"),
            previous,
            public=public,
            tile_inputs=tile_inputs,
            passage=passage,
            wait_codes=wait_codes[:, :4] if self.wait_profiles else None,
            rank_context=rank_context,
            safety=safety,
            frozen_reader=frozen_reader,
            personal=personal,
            return_tile_estimates=(
                self.critic_forecast is not None or not self.oracle_predictor
            )
            and (not actor_only or self.independent_hand),
        )
        allowed = meld = None
        if self.opponent_shanten or self.turn_forecasts:
            events = t[:, PAD_HAND:]
            with_sets = self.opponents.meld_yaku is not None
            allowed = possible_yaku(events, include_self=with_sets)
            if with_sets:
                meld = self.opponents.meld_yaku(
                    public_h[:, 5:],
                    public,
                    events,
                    state,
                    allowed,
                    facts[1],
                    reader=self.opponents.tiles,
                )
                allowed = allowed[:, 1:]
        if self.public_latent:
            output, latent = output[:-1], (*output[-1], view.back)
        if self.canonical_suits:
            output, meld = view.predictions(output, meld, physical_codes)
        result = output, public, targets, rank_context, allowed, meld
        return (*result, latent) if self.public_latent else result

    def discard_observers(
        self, state, tokens, previous, riichi_info, wait_codes, safety, seat_memory=None
    ):
        """WN opponent path for discard snapshots, without generating candidate plans."""
        if not (
            self.table_context
            and self.whole_waits
            and self.public_players
            and self.independent_hand
            and self.opponent_tiles
        ):
            raise ValueError("requires WN public seats, tile counts and wait profiles")
        hand = tokens[:, :PAD_HAND]
        h = None
        if self.opponents.tiles.face_key is None:
            h = tc.summarize(
                _tile_embeddings(self.public_inputs, hand), hand[..., 0] == 0
            )
        output, *_ = self._opponent_outputs(
            state,
            tokens,
            h,
            previous,
            riichi_info,
            wait_codes,
            safety,
            seat_memory,
            False,
            passage=passage_fields(tokens[:, PAD_HAND:], self.opponents.tiles)
            if self.reader_passage
            else None,
        )
        # Public logits, concealed counts and wait profiles are the final outputs
        # in the same order used by forward(observer_only=True).
        return output[0], output[-1], output[-3], output[-2]

    def forward(
        self,
        inputs,
        *,
        predictions=False,
        public_predictions=False,
        count_predictions=False,
        wait_predictions=False,
        call_predictions=False,
        forecast_predictions=False,
        actor_only=False,
        return_discard_risks=False,
        return_gate=False,
        value_logits=False,
        action_values=False,
        vector_q=False,
        practice=False,
        observer_only=False,
        seat_memory=None,
        _capture=None,
        _wu_visibility=None,
        _wu_preview=False,
        _wu_critic_rows=None,
        _wu_rollin=False,
    ):
        if seat_memory is not None and not (self.table_context and self.public_players):
            raise ValueError("player histories require public table seats")
        if observer_only and self.actor_placement:
            # Placement now needs the final Actor rows, never the oracle.
            actor_only = True
        if observer_only and not self.turn_forecasts:
            raise ValueError("observer-only mode needs the WK forecast heads")
        if action_values and (actor_only or self.critic_features is None):
            raise ValueError("action values require the aligned critic")
        if value_logits and (actor_only or self.value_head != "hlgauss"):
            raise ValueError("value logits require the histogram critic")
        if wait_predictions and not self.wait_profiles:
            raise ValueError("model has no wait profiles")
        if count_predictions and not self.opponent_tiles:
            raise ValueError("no concealed count predictor")
        if forecast_predictions and not self.has_forecast:
            raise ValueError("no hand forecast head")
        if return_gate and (
            self.actor_decoder is None or self.actor_decoder.gate is None
        ):
            raise ValueError("no strategy gate")
        standing = private_hands = None
        if self.central is not None and len(inputs) == 22:
            inputs, private_hands = inputs[:-1], inputs[-1]
            if actor_only or observer_only:
                private_hands = None
            elif self.oracle_forecast and private_hands.size(1) == 4:
                standing = private_hands
                private_hands = standing[:, 1:, :PAD_HAND]
        if _wu_critic_rows is not None and (
            private_hands is None
            or not 0 < _wu_critic_rows == len(private_hands) <= len(inputs[0])
            or (
                (torch.is_grad_enabled() or self.training)
                and not (vector_q and action_values)
            )
        ):
            raise ValueError(
                "WU critic prefix needs one private hand set per live row and vector Q during training"
            )
        if practice and (private_hands is None or vector_q):
            raise ValueError(
                "VRPO practice requires four hands and a single learner target"
            )
        if vector_q and (private_hands is None or not action_values):
            raise ValueError("VRPO requires pre-action hands and action values")
        preview_inputs = inputs if _wu_preview else None
        state, t, c, offer, *extra = inputs
        oracle_stock = (
            vrpo.inventory(state[:_wu_critic_rows], private_hands)
            if not actor_only and private_hands is not None
            else None
        )
        if return_discard_risks and not self.decision_tokens:
            raise ValueError("discard preview requires WU decision tokens")
        previews = None
        if self.decision_tokens:
            previews = extra[-6]
            indices, plans, draw_slots, branches, ippatsu_quotes = extra[-5:]
            del extra[-6:]
        shape = extra.pop(0) if self.shape_projection is not None else None
        previous = extra.pop(0) if self.opponent_history else None
        riichi_info = extra.pop(0) if self.riichi_context else None
        actor_t = t
        # Rules, labels, replay and all action pointers stay physical. Translate
        # only the tensors read by learned projections. Both towers use our
        # own hand to break symmetry, never the Critic's hidden opponents.
        suits = public_order = None
        model_tokens, model_state = t, state
        response_forecast = own_draw = None
        settlement = response_settlement = targets = row_evidence = None
        if self.matchup_forecast:
            response_forecast, own_draw = calc.matchup_forecast(
                state, c, extra[1], plans, draw_slots
            )
        elif self.public_interaction and not self.actor_placement:
            response_forecast = calc.placement_changes(state, plans, draw_slots)
        if self.rival_settlement:
            targets = placement.overtake_thresholds(state, self.defense_ladder)
            row_evidence = overtake.waits(extra[1], targets)
            settlement, _ = calc.rival_settlement(state, c, extra[1], row_evidence[0])
            if self.opponent_style:
                response_settlement = calc.settlement_slots(c, settlement)
        if self.canonical_suits:
            public_order = wu_suits.public_order(t)
            suits = wu_suits.View(wu_suits.hand_order(state, t, public_order))
            model_tokens, model_state = suits.tokens(t), suits.state(state)
            plans = suits.plans(plans)
        route_details = route_draws = None
        if self.detailed_routes:
            from . import wu_routes

            route_details, route_draws = wu_routes.features(
                extra[1], state, draw_slots, branches, suits
            )
        inventory = actor_t[:, :PAD_HAND] if self.table_context else actor_t
        actor_mask = F.pad(inventory[..., 0] == 0, (1, 0), value=False)
        token_mask = mask = actor_mask
        if self.call_head == "incoming" and not self.decision_tokens:
            # Inventory and belief lookups see only owned tiles. W uses the
            # marked actor_t and the same attention mask on both backbones.
            marker = call_heads.marked(actor_t)
            t = actor_t.masked_fill(marker[..., None], 0)
            mask = actor_mask | F.pad(marker[:, : inventory.size(1)], (1, 0))
        wait_codes = extra.pop() if self.wait_profiles else None
        if self.compact_waits:
            reference = extra.pop()
            summary_codes = extra.pop()
        seat_wait = tile_wait = None
        draw_faces = (
            extra.pop()
            if self.draw_recovery and (self.face_memory or self.hand_table)
            else None
        )
        situation = extra.pop() if self.extended_plans else None
        decision_tiles = None
        if self.whole_waits:
            situation, pao = situation.split(
                (PRIVATE_FIELDS + 4 * SEAT_FIELDS, PAD_HAND * 3 * 2), -1
            )
        if self.score_routes:
            seats = situation[:, PRIVATE_FIELDS:].unflatten(-1, (4, SEAT_FIELDS))
            seats = torch.cat(
                (
                    seats,
                    fixed_yaku(
                        model_tokens[:, PAD_HAND:],
                        state,
                        KINDS,
                        flush_profiles=self.flush_profiles,
                    ),
                ),
                -1,
            )
            situation = torch.cat((situation[:, :PRIVATE_FIELDS], seats.flatten(1)), -1)
        quotes = extra.pop() if self.rank_forecast else None
        safety = extra.pop() if self.tile_safety else None
        unseen = riichi_delta = None
        if self.grouped_responses:
            quotes, option_facts = (
                quotes[..., : -response_decoder.OPTION],
                quotes[..., -response_decoder.OPTION :],
            )
        if self.extended_plans:
            own = situation[:, None, :PRIVATE_FIELDS]
            # Private status never enters the public predictor or its seat tokens.
            unseen = 136 - 4 * state[:, 54:88].sum(1, keepdim=True)
            quotes, riichi_delta = quotes.split(
                (placement.WIDTH, placement.RIICHI_DELTA), -1
            )
        if safety is not None:
            # Unknown and padding have no active bits. Never pass these
            # private-hand lookups into the four-seat public predictor.
            codes = torch.arange(1, 4, device=t.device)
            evidence = (safety[..., None] == codes).flatten(2).to(state.dtype)
            pad = (0, 0, 1, inventory.size(1) - PAD_HAND)

        layout = (
            tc.full_hand(model_tokens, self.opponents.tiles)
            if self.hand_melds
            else None
        )
        actor_fixed = critic_fixed = None

        def encode_hand(tower, encoder, inputs, padding, private, safe, early=None):
            if self.table_context:
                if layout is not None:
                    # Fixed sets only occupy unused pointer rows. Embed the
                    # full hand once and add action facts to playable rows.
                    inputs = layout.tokens
                elif suits is not None:
                    inputs = model_tokens[:, :PAD_HAND]
                embedded = _tile_embeddings(tower, inputs)
                tiles = embedded[:, :PAD_HAND] + tower.shape_projection(shape)
                tiles = tiles + safe(evidence)
                if early is not None:
                    tiles = tiles + early[0]
                hand_padding = padding[:, 1:]
                if layout is not None:
                    # Only the original, actionable rows receive after-action facts.
                    tiles = layout.merge(tiles, embedded)
                    hand_padding = layout.tokens[..., 0] == 0
                if self.decision_tokens:
                    # Preserve one-based hand indices only. The first encoder
                    # runs once the candidate rows have been assembled.
                    return F.pad(tiles, (0, 0, 1, 0))
                tiles = encoder(tiles, src_key_padding_mask=hand_padding)
                return tc.summarize(tiles, hand_padding)
            x = _embed(tower, state, inputs, offer, shape)
            if self.extended_plans:
                x = x + F.pad(private(own), (0, 0, 0, x.size(1) - 1))
            if safety is not None:
                x = x + F.pad(safe(evidence), pad)
            return (
                encoder(x, src_key_padding_mask=padding) if encoder is not None else x
            )

        actor_early = critic_early = None
        if not self.independent_hand:
            h = encode_hand(
                self,
                self.encoder,
                inventory,
                actor_mask,
                getattr(self, "actor_situation", None),
                getattr(self, "actor_safety", None),
            )
        elif self.opponent_tiles and self.opponents.tiles.face_key is not None:
            # Candidate keys come directly from rival face queries.
            h = None
        else:
            # Ron and call predictors need a tile key before the policy runs.
            # Use the observer's embeddings, with no offer in the private hand.
            hand = _tile_embeddings(self.public_inputs, t[:, :PAD_HAND])
            h = (
                F.pad(hand, (0, 0, 1, 0))
                if self.decision_tokens
                else tc.summarize(hand, mask[:, 1:])
            )
        public_ready = river_fields = meld = None
        passage = None
        if self.reader_passage:
            reader = self.opponents.tiles
            # A public discard is still pending during the response window.
            # Never pass the type of private offer to the predictor.
            pending = None
            if reader.discard_sources:
                pending = ((offer >= reader.chi) & (offer <= reader.daiminkan)) | (
                    offer == KINDS.index("ron")
                )
            passage = passage_fields(t[:, PAD_HAND:], reader, pending=pending)
        current_safe = ()
        river_scale, yaku_scale, river_swap, call_scale = (
            (None,) * 4
            if self.latent_only
            else event_forecast.scales(self, state, t[:, PAD_HAND:])
        )
        actor_beliefs = actor_ready = None
        timer = latency.forward_timer()
        if timer:
            timer.mark(state)
        source = preview_reuse.consume(inputs, self, seat_memory)
        if source is not None and self.public_latent:
            # Shared previews have identical history, but the batch maxima
            # can differ. Resize only the trailing padding of the public rows.
            *outputs, cached = source.opponents
            history, *others = cached
            pad = 5 + t.size(1) - PAD_HAND - history.size(1)
            if pad:
                source.opponents = (*outputs, (F.pad(history, (0, 0, 0, pad)), *others))
        route = None
        if (
            self.decision_tokens
            and self.plans
            and not self.latent_only
            and _wu_visibility is None
            and source is None
            and wu_fast.enabled("COMPACT_VISIBILITY")
        ):
            route = wu_fast.Visibility(c, extra[1])
        if self.opponents is not None:
            if self.table_details:
                river_fields = river_features(
                    t[:, PAD_HAND:],
                    state[:, 8:12],
                    KINDS.index("discard"),
                    KINDS.index("riichi"),
                )
            observer_args = (
                state,
                t,
                h,
                previous,
                riichi_info,
                wait_codes,
                safety,
                seat_memory,
                actor_only,
                river_fields,
                passage,
                public_order,
                _wu_rollin,
                shape if self.opponent_style else None,
                response_forecast,
                response_settlement,
                targets,
            )
            estimates = (
                self._opponent_outputs(*observer_args)
                if source is None
                else preview_reuse.complete(
                    self._opponent_outputs,
                    observer_args,
                    inputs.links,
                    source,
                    same_choices=self.matchup_forecast,
                )
            )
            if _capture is not None:
                _capture.opponents = estimates
            output, public, targets, rank_context, allowed, meld, *latent = estimates
            extra_logits, tile_bias, value_bias, *memory = output
            if self.public_players:
                public_logits = memory.pop()
                if self.table_details:
                    public_ready = public_logits[:, :1, :1].detach().sigmoid()
                if self.wait_profiles:
                    seat_wait = memory.pop()
                    if self.opponent_style:
                        reply, personal, call_ids = self.opponents.responses(
                            memory[0],
                            state,
                            seat_wait.matchups,
                            c,
                            extra[1],
                            indices,
                            previews,
                            targets,
                            settlement=settlement,
                            branches=branches,
                        )
                        seat_wait = seat_wait._replace(
                            response_logits=reply,
                            matchups=None,
                            matchup_logits=personal,
                            call_ids=call_ids,
                        )
                    if not self.latent_only:
                        tile_wait = seat_wait.tiles(inventory[..., 1])
                if self.opponent_tiles:
                    counts = memory.pop()
        if self.actor_decoder is not None:
            if self.has_forecast:
                remaining = (state[:, 19] * 70).round()
                actor_ready = (
                    event_forecast.actor_ready(
                        extra_logits[..., :1], state, river_scale
                    )
                    if river_scale is not None
                    else None
                )
                if call_scale is not None:
                    actor_beliefs = event_forecast.hand_evidence(
                        memory[2], actor_ready, call_scale
                    )
                actor_memory, players = self.player_forecast(
                    memory[0],
                    extra_logits[..., :1],
                    state[:, 54:88],
                    remaining,
                    public=public,
                    rank_context=rank_context,
                    public_ready=public_ready,
                    yaku_mask=allowed,
                    seat_latent=self.actor_seat_latent,
                    meld=meld,
                    yaku_scale=yaku_scale,
                    actor_ready=actor_ready,
                    discard_order=public_order,
                )
                if self.opponent_style or self.public_interaction:
                    own_draw, rival_draw = calc.draw_chances(
                        state,
                        c,
                        extra[1],
                        extra_logits[..., 0].detach().sigmoid()
                        if actor_ready is None
                        else actor_ready[..., 0],
                        None if self.latent_only else seat_wait.local_ready_wait,
                        own=own_draw,
                    )
                if self.public_interaction and not self.latent_only:
                    interaction, released = wu_interaction.probabilities(
                        seat_wait.interaction
                    )
                    # Our own one-draw quote depends on the discard. It stays
                    # on the hand and action tokens below.
                    common = torch.cat(
                        (F.pad(rival_draw, (1, 0))[..., None], interaction.flatten(2)),
                        -1,
                    )
                    actor_memory = actor_memory + self.actor_interaction(common)
                if self.opponent_style:
                    modes = rival_model.Responses.discard_modes(
                        c,
                        extra[1],
                        safety,
                        state,
                        t[:, :PAD_HAND, 7] if self.action_outcomes else None,
                    )
                    response_fields, personal_fields = rival_model.Responses.evidence(
                        reply,
                        personal,
                        call_ids,
                        state,
                        t[:, PAD_HAND:],
                        tuple(
                            KINDS.index(k)
                            for k in ("chi", "pon", "daiminkan", "chakan")
                        ),
                        c,
                        modes,
                        targets[..., 0] > 0,
                    )
                    seat_update = self.actor_style(
                        torch.cat((response_fields, rival_draw[..., None]), -1)
                    )
                    fixed = rival_model.Responses.PERSONAL
                    if self.action_outcomes:
                        seat_update = seat_update + self.actor_outcome_seats(
                            personal_fields[:, :, :4, fixed:].flatten(2)
                        )
                    actor_memory = actor_memory + F.pad(seat_update, (0, 0, 1, 0))
                if self.latent_only:
                    meld = None
                if meld is not None:
                    if self.flush_profiles:
                        any_flush, pure, flush_suits = meld.flush_probs(yaku_scale)
                        if suits is not None:
                            flush_suits = wu_suits.gather(flush_suits, suits.order, 2)
                        profile = torch.cat(
                            (any_flush, any_flush * pure, any_flush * flush_suits), -1
                        )
                        actor_memory = actor_memory + self.actor_flush(profile)
                    if self.outside_profiles:
                        actor_memory = actor_memory + self.actor_outside(
                            meld.outside_probs(yaku_scale)
                        )
                    if self.concealed_profiles:
                        actor_memory = actor_memory + self.actor_concealed(
                            meld.concealed_probs(yaku_scale)
                        )
                    meld = meld.inputs(yaku_scale)
                    actor_memory = actor_memory + self.actor_yaku_families(meld.seats)
                if self.wait_profiles and not self.latent_only:
                    actor_memory = actor_memory + self.actor_wait_position(
                        seat_wait.positions
                    )
            visibility = None
            if self.actions is not None and not self.latent_only:
                if _wu_visibility is not None:
                    visibility = _wu_visibility
                elif self.plans:
                    args = state, t, c, previous, riichi_info, extra[1], seat_memory
                    visibility = (
                        self._visibility(*args, route=route)
                        if source is None
                        else preview_reuse.complete(
                            self._visibility,
                            args,
                            inputs.links,
                            source,
                            quote_width=extra[1].size(1),
                        )
                    )
                    if _capture is not None:
                        _capture.visibility = visibility
            if timer:
                timer.mark(state, "observer")
            if self.turn_forecasts:
                if not self.latent_only:
                    route_prob = turn_distribution(extra_logits.detach()).flatten(2)
                    if self.rival_shape:
                        ready = extra_logits[..., :1].detach().float().sigmoid()
                        ready = ready.masked_fill(state[:, 5:8, None] > 0, 1)
                        shape_probs = rs.evidence(
                            extra_logits[..., rival_model.SHAPE], ready
                        )
                        route_prob = torch.cat((route_prob, shape_probs), -1)
                visible = score_forecast.visible_fu(
                    t[:, PAD_HAND:], KINDS, include_self=True
                )
                scores = self.opponent_scores(
                    memory[0][:, 1:],
                    tuple(x[:, 1:] for x in visible),
                    state[:, 9:12],
                    state[:, 5:8],
                )
                players = players._replace(scores=scores)
                if self.whole_waits:
                    # New learned heads are measured before any policy injection.
                    players = players._replace(later_calls=seat_wait.later_calls)
                    window = self.opponents.tiles.window(state[:, 54:88])
                    pao_quotes = pao.unflatten(-1, (PAD_HAND, 3, 2))
                    decision_tiles = decision_risk.tiles(
                        window, inventory[..., 1], pao_quotes, memory[2][..., -9:]
                    )
                    actor_tiles = decision_tiles
                    if actor_beliefs is not None:
                        actor_tiles = decision_risk.tiles(
                            window, inventory[..., 1], pao_quotes, actor_beliefs[1]
                        )
                    if self.actor_later_calls and not self.latent_only:
                        later = event_forecast.later_call_fields(
                            inventory[..., 1],
                            extra_logits,
                            seat_wait.later_calls,
                            call_scale,
                        )
                        actor_tiles = torch.cat((actor_tiles, later), -1)
                if not self.latent_only:
                    if self.dora_profiles:
                        from . import dora_forecast

                        actor_memory = actor_memory + self.actor_dora(
                            dora_forecast.actor_inputs(
                                seat_wait.dora, t[:, :PAD_HAND, 1], scores, suits
                            )
                        )
                    score_features = scores.features()
                    actor_memory = actor_memory + F.pad(
                        self.actor_scores(score_features), (0, 0, 1, 0)
                    )
                frontier = tf.hand_summary(shape, c, unseen)
                if self.latent_only:
                    # Both towers replace the first five fields with exact
                    # draw odds on their own visible pool after suit sorting.
                    opportunities = F.pad(
                        extra[1][..., -draw_belief.RESERVES :] / 14, (5, 0)
                    )
                else:
                    opportunities = self.draw_belief(
                        state,
                        t[:, PAD_HAND:],
                        counts,
                        self.opponents.tiles,
                        extra[1][..., yaku_distance.EXTENDED_END :],
                        players.discards,
                    )
                if self.draw_recovery:
                    start = yaku_distance.EXTENDED_END + draw_belief.PACKED
                    packed = extra[1][..., start : start + recovery.FIELDS]
                    opportunities = torch.cat(
                        (opportunities, recovery.normalized(packed, unseen)), -1
                    )
                if self.score_routes:
                    if row_evidence is None:
                        row_evidence = overtake.waits(extra[1], targets)
                    opportunities = torch.cat(
                        (opportunities, row_evidence[0].flatten(2)), -1
                    )
                if self.compact_waits:
                    current_faces, change = wp.current_and_change(
                        reference, state, extra[1]
                    )
                    opportunities = torch.cat((opportunities, change), -1)
            wait_safety = board_faces = None
            if self.score_routes:
                near_safe, wait_safety, durable, *current_safe = durable_reads(
                    t[:, PAD_HAND:],
                    inventory[..., 1],
                    extra[1][..., yaku_distance.WAIT],
                    self.opponents.tiles.indices,
                    KINDS.index("discard"),
                    KINDS.index("riichi"),
                    current=self.opponents.river_risk is not None,
                    passage=passage,
                )
                near_safe = near_safe.to(state.dtype)
                wait_safety = wait_safety.to(state.dtype)
                if self.face_memory or self.hand_table:
                    board_faces = tc.face_fields(
                        state,
                        t[:, PAD_HAND:],
                        self.opponents.tiles,
                        durable,
                        counts,
                        public_logits,
                        extra_logits,
                        players.discards,
                        facts_only=self.latent_only,
                    )
                    # Direct risk ablation preserves own visibility, counts,
                    # future discards, calls and other behavior predictions.
                    if self.oracle_predictor and not self.oracle_risk:
                        start = board_faces.size(2) - players.discards.size(1) - 3
                        wait_slice = slice(start, start + 3)
                    if draw_faces is not None:
                        board_faces = torch.cat(
                            (board_faces, recovery.unpack(draw_faces, state.dtype)), -1
                        )
                    if self.compact_waits:
                        board_faces = torch.cat((board_faces, current_faces), -1)
                    if not self.oracle_predictor and not actor_only:
                        # Identity, visible counts and safety, followed only by
                        # calculated draw recovery and current hand shape.
                        selected = board_faces[:_wu_critic_rows]
                        critic_faces = (
                            selected
                            if self.latent_only
                            else torch.cat(
                                (
                                    selected[..., : tc.FACE_FACTS],
                                    selected[..., tc.FACE_FIELDS :],
                                ),
                                -1,
                            )
                        )
                    if self.ron_distribution and not self.latent_only:
                        prices, hand_prices = ron_prices.features(
                            seat_wait.ron_prices, seat_wait.ron_codes
                        )
                        board_faces = torch.cat(
                            (board_faces, prices.to(state.dtype)), -1
                        )
                    if self.oracle_predictor and not self.oracle_risk:
                        critic_faces = board_faces.clone()
                        critic_faces[..., wait_slice] = 0
                        if self.ron_distribution:
                            critic_faces[..., -ron_prices.FIELDS :] = 0
            if self.independent_hand and not self.calculated_hand:
                raw, options, summary, details = self.hand_observer(
                    state,
                    inventory,
                    token_mask,
                    shape,
                    evidence,
                    situation,
                    memory[0],
                    memory[2].masked_fill(mask[:, 1:, None], 0),
                    players,
                    counts,
                    c,
                    extra[0],
                    extra[1],
                    option_facts[..., 4:],
                    visibility,
                    unseen,
                    riichi_delta,
                    full_hand=layout,
                    board_faces=board_faces if self.hand_table else None,
                    wait_safety=wait_safety if self.hand_table else None,
                    wait_tiles=tile_wait,
                    decision_tiles=decision_tiles,
                    wait_seats=seat_wait.positions if self.wait_profiles else None,
                    opportunities=opportunities if self.turn_forecasts else None,
                )
                if self.action_payments:
                    own_scores = self.hand_observer.score_head(
                        options,
                        score_forecast.after_action(visible, c, extra[0][..., 0]),
                        state[:, 8:9].expand_as(c[..., 0]),
                        state[:, 4:5].bool() | (c[..., 1] == 1),
                    )
                    bills = self.hand_observer.payment_head(
                        options,
                        own_scores,
                        raw[..., 0],
                        players,
                        c,
                        memory[2],
                        pao.unflatten(-1, (PAD_HAND, 3, 2)),
                    )
                    details = details._replace(scores=own_scores, payments=bills)
                # Match placement is a separate task. Its labels cannot update
                # the hand observer, even when its input uses these prospects.
                rank_logits, ranks = self.placement_head(
                    options.detach() + self.placement_state(state[:, :20])[:, None],
                    quotes,
                    c[..., 0] != 0,
                )
                forecast = hand_prediction(
                    raw,
                    c,
                    extra[1],
                    remaining,
                    players,
                    rank_logits,
                    ranks,
                    scores=details.scores,
                )._replace(details=details)
                if self.score_routes:
                    forecast = forecast._replace(
                        overtake=overtake.candidate_features(
                            extra[1],
                            targets,
                            details.scores,
                            forecast.active,
                            c,
                            option_facts,
                            row_evidence=row_evidence,
                        )
                    )
                if self.compact_waits:
                    forecast = forecast._replace(
                        wait_profile=wp.compact_prospects(
                            details.wait_logits,
                            1 - forecast.features[..., hf.TIME.stop - 1],
                            summary_codes,
                            forecast.active,
                        )
                    )
                elif self.wait_profiles:
                    forecast = forecast._replace(
                        wait_profile=wp.prospects(
                            details.wait_logits,
                            forecast.features[..., WAIT],
                            wait_codes[:, 4:],
                            forecast.active,
                        )
                    )
                if observer_only:
                    return extra_logits, public_logits, counts, seat_wait, forecast
                face = extra[0][..., 0].long()
                # Pass uses the same offered face as the corresponding response.
                anchor = call_heads.marked(inventory) | (inventory[..., 7] == 1)
                offered = (inventory[..., 1] * anchor).amax(1, keepdim=True)
                face = torch.where(c[..., 0] == 2, offered, face)
                local = ForecastInput.local(
                    forecast, face, self.opponents.tiles.indices
                )
                open_logits, adjust = self.open_hand(
                    torch.cat((summary.expand_as(options), options), -1), c
                )
                opened = self.open_hand.evidence(open_logits, c)
                actor_early = self.actor_decoder.forecast(
                    forecast, opened, c, inventory, local
                )
                if not actor_only:
                    critic_early = self.critic_forecast.early(
                        forecast, opened, c, inventory, local
                    )
            elif self.calculated_hand:
                risk_args = (
                    pao.unflatten(-1, (PAD_HAND, 3, 2)),
                    players.conditional()[..., 0],
                    previews,
                )
                discard_risks = payments.discard_risks(c, memory[2], *risk_args)
                fields, active, cut, possible, han, points = calc.calculate(
                    state,
                    c,
                    extra[0],
                    extra[1],
                    summary_codes,
                    players,
                    discard_risks[..., 1:],
                    targets,
                    option_facts,
                    row_evidence,
                    resolved=self.decision_tokens,
                )
                raw = self.calibration(fields[..., : len(calc.SCALES)])
                prob = raw.detach().sigmoid() * cut[..., None]
                values = torch.cat((fields, prob), -1)
                rank_logits = hand_rank_logits = ranks = None
                if not self.actor_placement:
                    rank_inputs = values
                    if self.placement_outcomes:
                        rank_inputs = calc.placement_options(
                            values,
                            c,
                            option_facts,
                            riichi_delta,
                            own_draw,
                            response_forecast,
                            discard_risks,
                            settlement,
                            personal_fields if self.opponent_style else None,
                            modes if self.opponent_style else None,
                            call_ids if self.opponent_style else None,
                            public=interaction if self.public_interaction else None,
                        )
                    rank_logits, ranks = self.placement_head(
                        self.placement_option(rank_inputs)
                        + self.placement_state(state[:, :20])[:, None],
                        quotes,
                        c[..., 0] != 0,
                    )
                    if self.placement_outcomes:
                        rank_logits, hand_rank_logits = rank_logits.split(4, -1)
                # Keep the legacy probe offsets for win, han and quoted points.
                # WS never reports a learned time to win or a future yaku mix.
                summary = torch.stack(
                    (prob.squeeze(-1), han, torch.zeros_like(han), points), -1
                )
                forecast = hf.Prediction(
                    raw,
                    summary,
                    possible,
                    active,
                    remaining,
                    players,
                    rank_logits,
                    ranks,
                    calibration_mask=cut,
                    hand_rank_logits=hand_rank_logits,
                )
                if observer_only and not self.actor_placement:
                    return extra_logits, public_logits, counts, seat_wait, forecast
                open_logits, adjust = self.open_hand(values, c)
                opened = self.open_hand.evidence(open_logits, c)
                # The Actor sees the same ron and liability estimates on a tile
                # and its action. Never persist a noisy quote for another row.
                actor_values, actor_risks = values, discard_risks
                if actor_beliefs is not None:
                    actor_risks = payments.discard_risks(
                        c, torch.cat(actor_beliefs, -1), *risk_args
                    )
                    actor_values = values.detach().clone()
                    actor_values[..., calc.EXPOSURE] = actor_risks[..., 1:].flatten(2)
                actor_early = self.actor_decoder.forecast(
                    actor_values,
                    quotes if self.actor_placement else ranks,
                    opened,
                    c,
                    inventory,
                    settlement=settlement,
                )
                if self.opponent_style:
                    # Gate and call IDs are one-based. Unresolved previews
                    # and ordinary cuts have no associated action token.
                    comparison = self.actor_matchup(
                        rival_model.Responses.action_fields(
                            personal_fields[..., :fixed]
                        )
                    )
                    if self.action_outcomes:
                        comparison = comparison + self.actor_outcomes(
                            rival_model.Responses.action_fields(
                                personal_fields[..., fixed:]
                            )
                        )
                    # Only two extra projections for the whole hand. Ordinary
                    # cuts share their stance forecast but retain tile risk.
                    tile_modes = modes.new_zeros(len(c), PAD_HAND + 1)
                    tile_modes.scatter_add_(
                        1, c[..., 2].long().clamp(0, PAD_HAND), modes
                    )
                    style = comparison[:, 2:4]
                    if self.action_outcomes:
                        style = torch.cat((style, comparison[:, :1]), 1)
                    style = F.pad(style, (0, 0, 1, 0))
                    tile_style = style.gather(
                        1,
                        tile_modes[:, 1:]
                        .clamp_max(style.size(1) - 1)[..., None]
                        .expand(-1, -1, style.size(-1)),
                    )
                    comparison = torch.cat((comparison[:, :2], comparison[:, 4:]), 1)
                    valid_ids = torch.cat((branches, call_ids), 1)
                    gate_ids = (
                        (valid_ids.long() - 1)
                        .clamp_min(0)[..., None]
                        .expand_as(comparison)
                    )
                if self.opponent_style or self.public_interaction:
                    tile_draw = own_draw.new_zeros(len(c), PAD_HAND + 1)
                    tile_draw.scatter_add_(
                        1,
                        c[..., 2].long().clamp(0, PAD_HAND),
                        own_draw * ((c[..., 0] == 1) & (c[..., 1] != 1)),
                    )
                    draw = self.actor_fixed_draw(
                        torch.cat((tile_draw[:, 1:], own_draw), 1)[..., None]
                    )
                    held_draw, special = (
                        draw[:, :PAD_HAND],
                        actor_early[1] + draw[:, PAD_HAND:],
                    )
                    if self.opponent_style:
                        held_draw = tile_style + held_draw
                        special = special.scatter_add(
                            1,
                            gate_ids,
                            comparison.to(special.dtype) * (valid_ids > 0)[..., None],
                        )
                    actor_early = (
                        actor_early[0] + held_draw.to(actor_early[0].dtype),
                        special,
                    )
                if (
                    self.meld_visibility
                    and not self.latent_only
                    and previews.size(-1) >= 16
                ):
                    calls = (c[..., 0] == 3) | (c[..., 0] == 4)
                    seen = self.actor_meld_visibility(previews[..., 13:16].detach())
                    actor_early = (
                        actor_early[0],
                        actor_early[1] + seen * calls[..., None],
                    )
                if not actor_only and not self.oracle_predictor:
                    draw = None
                    critic_settlement = settlement
                    if self.oracle_draws and oracle_stock is not None:
                        # Only the live prefix has private hands in mixed PRISM batches.
                        n = len(oracle_stock)
                        mass = None
                        if self.rival_settlement:
                            critic_settlement, mass = calc.rival_settlement(
                                state[:n],
                                c[:n],
                                extra[1][:n],
                                row_evidence[0][:n],
                                hands=private_hands,
                            )
                            if n < len(c):
                                critic_settlement = F.pad(
                                    critic_settlement, (0, 0, 0, 0, 0, 0, 0, len(c) - n)
                                )
                        draw = calc.oracle_draw_chances(
                            state[:n],
                            c[:n],
                            extra[1][:n],
                            oracle_stock,
                            private_hands,
                            mass=mass,
                        )
                        if _wu_critic_rows is not None:
                            draw = F.pad(draw, (0, 0, 0, len(c) - n))
                    critic_early = self.critic_calculation(
                        values,
                        None,
                        None,
                        c,
                        inventory,
                        draw=draw,
                        settlement=critic_settlement,
                    )
                elif not actor_only:
                    critic_early = self.critic_forecast.early(
                        values, ranks, opened, c, inventory
                    )
            if self.independent_hand:
                if self.wait_profiles:

                    def attach_wait(early, wait, decision, tiles):
                        delta = wait(tile_wait)
                        hand = early[0] + delta
                        if self.whole_waits:
                            hand = hand + decision(tiles)
                        return hand, early[1]

                    if self.latent_only:
                        known = self.actor_decision(
                            decision_risk.known_tiles(decision_tiles)
                        )
                        actor_early = (actor_early[0] + known, actor_early[1])
                    else:
                        actor_early = attach_wait(
                            actor_early,
                            self.actor_wait,
                            getattr(self, "actor_decision", None),
                            actor_tiles if self.whole_waits else None,
                        )
                    if not actor_only and not self.oracle_predictor:
                        known = self.critic_decision(
                            decision_risk.known_tiles(decision_tiles)
                        )
                        critic_early = (critic_early[0] + known, critic_early[1])
                    elif not actor_only:
                        critic_early = attach_wait(
                            critic_early,
                            self.critic_wait,
                            getattr(self, "critic_decision", None),
                            decision_tiles,
                        )
                h = encode_hand(
                    self,
                    self.encoder,
                    inventory,
                    actor_mask,
                    self.actor_situation,
                    self.actor_safety,
                    actor_early,
                )
                if layout is not None:
                    if meld is not None:
                        # Read our exposed sets both in hand order and in public
                        # history, with the same detached probabilities and weights.
                        projected = F.linear(
                            meld.fields(layout.tokens),
                            self.actor_table.river.weight[
                                :, -event_forecast.MELD_FIELDS :
                            ],
                        )
                        h = h + F.pad(projected, (0, 0, 1, 0))
                    h, actor_fixed = layout.split(h)
            if self.self_visibility is not None:
                # Compute all local features once, using frozen public predictions.
                ids = t[:, :PAD_HAND, 1]
                fields = self.opponents.tiles.actor_fields(counts, extra_logits, ids)
                visibility_fields = fields[:, :, 2, :5]
                # Central opponents first. Keep four neighbor blocks contiguous
                # for diagnostics without duplicating the current hand estimate.
                context = torch.cat(
                    (
                        fields[:, :, 2, 5:],
                        fields[:, :, :2].flatten(2),
                        fields[:, :, 3:].flatten(2),
                    ),
                    -1,
                )
            if self.neighborhood is not None:
                neighbors = unseen_window(state, t)

            def add_local(hand, projections, safety_projection):
                pad = (0, 0, 1, hand.size(1) - PAD_HAND - 1)
                if self.score_routes:
                    hand = hand + F.pad(safety_projection(near_safe), pad)
                if self.self_visibility is not None and (
                    projections is self or self.oracle_predictor
                ):
                    belief = context
                    if not self.oracle_risk and projections is not self:
                        masked = fields.clone()
                        masked[..., -3:] = 0
                        belief = torch.cat(
                            (
                                masked[:, :, 2, 5:],
                                masked[:, :, :2].flatten(2),
                                masked[:, :, 3:].flatten(2),
                            ),
                            -1,
                        )
                    delta = projections.self_visibility(
                        visibility_fields
                    ) + projections.tile_beliefs(belief)
                    hand = hand + F.pad(delta, pad)
                if (
                    self.ron_distribution
                    and not self.latent_only
                    and (projections is self or self.oracle_risk)
                ):
                    hand = hand + F.pad(
                        projections.ron_hand(hand_prices.to(state.dtype)), pad
                    )
                if projections.neighborhood is not None:
                    hand = hand + F.pad(projections.neighborhood(neighbors), pad)
                return hand

            h = add_local(h, self, getattr(self, "actor_near_safe", None))
            face_passage = draw_passage = None
            if passage is not None:
                facts = passage[:, 1:].transpose(1, 2).flatten(2).to(state.dtype)
                if self.public_interaction and not self.latent_only:
                    facts = torch.cat(
                        (facts, released.permute(0, 3, 1, 2).flatten(2)), -1
                    )
                encoded = self.actor_passage(facts)
                face_passage, draw_passage = encoded.split(
                    (h.size(-1), self.actions.draw_encoder.face.size(-1)), -1
                )
                ids = t[:, :PAD_HAND, 1]
                held = face_passage.gather(
                    1, ((ids - 1) % 34)[..., None].expand(-1, -1, h.size(-1))
                ).masked_fill((ids == 0)[..., None], 0)
                h = h + F.pad(held, (0, 0, 1, h.size(1) - 1 - PAD_HAND))
            if self.opponents.points is not None and not self.latent_only:
                advice = memory[1]
                if actor_beliefs is not None:
                    risk, calls = actor_beliefs
                    advice = self.opponents.advice(risk) + self.opponents.calls.project(
                        calls
                    )
                if self.rank_changes:
                    change = extra_logits[..., RISK_COLUMNS].unflatten(
                        -1, (PAD_HAND, 2)
                    )
                    possible = (safety == 0) & (t[:, :PAD_HAND, 0, None] != 0)
                    raw_ron = extra_logits[..., SCORE_START - PAD_HAND : SCORE_START]

                    def rank_evidence(ready):
                        ron = raw_ron.sigmoid() * ready
                        joint = rank_risk.evidence(change, ron[..., None]).transpose(
                            1, 2
                        )
                        return joint.masked_fill(~possible[..., None], 0).flatten(2)

                    hand_risk = rank_evidence(extra_logits[..., :1].sigmoid())
                    actor_rank = (
                        hand_risk if actor_ready is None else rank_evidence(actor_ready)
                    )
                    advice = advice + self.actor_rank_risk.hand(actor_rank)
                if self.call_head == "incoming":
                    advice = advice.masked_fill(mask[:, 1 : PAD_HAND + 1, None], 0)
                h = h + F.pad(advice, (0, 0, 1, h.size(1) - 1 - PAD_HAND))
            if self.actions is not None:
                # Both towers project the very same candidate tables and masks.
                action_info, action_extra = extra[0], extra[1:]
                if suits is not None:
                    action_info, action_extra[0] = suits.actions(
                        action_info, action_extra[0]
                    )
                    opportunities = suits.draws(opportunities)
                    draw_passage = wu_suits.gather(draw_passage, suits.faces, 1)

                def encode_actions(tower, projection, features, early, **kwargs):
                    # Discard quotes and candidate projections dominate the
                    # extra work before the decoder on mixed collector batches.
                    prefix = _wu_critic_rows if tower is not self else None

                    def take(x):
                        return x if prefix is None or x is None else x[:prefix]

                    pure_oracle = tower is not self and not self.oracle_predictor
                    if (
                        self.decision_tokens
                        and not pure_oracle
                        and not self.latent_only
                    ):
                        # The regular hand tile already gets these three
                        # probabilities. Reuse each tower's own projection
                        # for the special rows, without a direct logit bias.
                        advice = (
                            self.opponents.advice
                            if tower is self
                            else self.critic_forecast.risk
                        )
                        signal = take(actor_risks if tower is self else discard_risks)[
                            ..., 0
                        ]
                        if tower is not self and not self.oracle_risk:
                            signal = torch.zeros_like(signal)
                        kwargs["special_risk"] = advice(F.pad(signal, (6, 6)))
                    if self.decision_tokens:
                        # Ippatsu is a quote-specific rule calculation. The 34
                        # future draw rows are read inside the joint tower.
                        kwargs["ippatsu_embedding"] = projection.draw_encoder.ippatsu(
                            take(ippatsu_quotes) / wu_fast.constant(state, (13, 80))
                        )
                    draws = take(opportunities) if self.turn_forecasts else None
                    if pure_oracle or self.latent_only:
                        left = (
                            4 * oracle_stock[..., 3]
                            if pure_oracle and oracle_stock is not None
                            else 4 * (1 - take(state)[:, 54:88])
                        )
                        draws = self.draw_belief.oracle(
                            left,
                            take(extra[1])[..., yaku_distance.EXTENDED_END :],
                            draws,
                        )
                    return projection(
                        take(features),
                        take(token_mask),
                        take(c),
                        take(action_info),
                        tower.face,
                        tower.source,
                        *(take(x) for x in action_extra),
                        visibility=None if pure_oracle else take(visibility),
                        unseen=take(unseen),
                        riichi_delta=take(riichi_delta),
                        option_input=take(early[1]) if early is not None else None,
                        opportunities=draws,
                        wait_safety=take(wait_safety),
                        route_details=take(route_details),
                        **kwargs,
                    )

                action_inputs = encode_actions(
                    self,
                    self.actions,
                    h,
                    actor_early,
                    return_memory=self.call_head == "followup",
                )
                h, actor_mask = action_inputs[:2]
            if self.has_forecast:
                if self.rank_changes and not self.latent_only:
                    raw = players.tsumo_logits
                    chance = raw[..., :1].detach().sigmoid()
                    seat_risk = torch.cat(
                        (chance, rank_risk.evidence(raw[..., 1:], chance)), -1
                    )
                    actor_memory = actor_memory + F.pad(
                        self.actor_rank_risk.seats(seat_risk), (0, 0, 1, 0)
                    )
                if self.opponent_tiles and not self.latent_only:
                    distribution = (
                        shanten_distribution
                        if self.opponent_shanten
                        else route_distribution
                    )
                    if not self.turn_forecasts:
                        route_prob = distribution(extra_logits.detach()).flatten(2)
                    actor_memory = actor_memory + F.pad(
                        self.actor_routes(route_prob), (0, 0, 1, 0)
                    )
                if self.rank_targets:
                    if self.extended_plans:
                        seats = situation[:, PRIVATE_FIELDS:].unflatten(
                            -1, (4, self.seat_fields)
                        )
                    if self.table_context:
                        events = t[:, PAD_HAND:]
                        board_details = None
                        table_targets = targets
                        if self.table_details:
                            board_details = tc.detail_fields(
                                state, events, self.opponents.tiles, river_fields
                            )
                            table_targets = tc.decision_targets(state, targets)

                        if self.decision_tokens:
                            tags = 1 + call_heads.incoming_columns(
                                c, option_facts[..., :4].long()
                            )
                            tags = tags.masked_fill(c[..., 0] <= 1, 0)

                        def read_table(hand, padding, estimates, fixed, *, critic):
                            # The sole table-to-decision path on both towers.
                            # Resolve modules from the active replica to avoid
                            # duplicate registration or aliases in checkpoints.
                            # PRISM and follow-ups share the actor pass. Only the
                            # live prefix needs an oracle board and decision tokens.
                            n = _wu_critic_rows if critic else None

                            def take(x):
                                return x if n is None or x is None else x[:n]

                            info, layout_view = board_details, layout
                            if n is not None:
                                from torch.utils._pytree import tree_map

                                hand, padding, estimates, fixed, info, layout_view = (
                                    tree_map(
                                        take,
                                        (
                                            hand,
                                            padding,
                                            estimates,
                                            fixed,
                                            board_details,
                                            layout,
                                        ),
                                    )
                                )
                            history = take(events)
                            if critic:
                                embed, table = self.critic_inputs, self.critic_table
                                seat, target = self.critic_seats, self.critic_targets
                                private = self.critic_situation(take(own))
                                if self.turn_forecasts:
                                    private = (
                                        private
                                        + self.critic_frontier(take(frontier))[:, None]
                                    )
                                decoder = self.critic_decoder
                                change = self.critic_features.change
                            else:
                                embed, table = self, self.actor_table
                                if current_safe or meld is not None:
                                    facts = [info.events]
                                    if current_safe:
                                        facts.append(
                                            event_forecast.river_fields(
                                                history,
                                                self.opponents.tiles,
                                                public_logits,
                                                extra_logits,
                                                current_safe[0],
                                                river_scale,
                                                river_swap,
                                                state[:, 54:88],
                                                actor_ready,
                                                facts_only=self.latent_only,
                                            )
                                        )
                                    if meld is not None:
                                        facts.append(meld.fields(history))
                                    info = info._replace(events=torch.cat(facts, -1))
                                seat, target = self.actor_seats, self.actor_targets
                                private = self.actor_situation(take(own))
                                if self.turn_forecasts:
                                    private = (
                                        private
                                        + self.actor_frontier(take(frontier))[:, None]
                                    )
                                decoder = self.actor_decoder.decoder
                                change = self.response_decoder.change
                            stock = oracle_stock if critic else None
                            seat_input = seat(take(seats)) + F.pad(
                                target(take(table_targets)), (0, 0, 1, 0)
                            )
                            concealed = private_hands
                            if suits is not None and critic and concealed is not None:
                                concealed = suits.codes(concealed)
                            if self.flush_profiles:
                                codes = take(model_tokens)[:, None, :PAD_HAND, 1]
                                if critic and concealed is not None:
                                    codes = torch.cat((codes, concealed), 1)
                                proj = self.critic_suits if critic else self.actor_suits
                                suit_input = proj(event_forecast.concealed_suits(codes))
                                seat_input = seat_input + F.pad(
                                    suit_input, (0, 0, 0, 4 - codes.size(1))
                                )
                            face_input = (
                                self.central.stock(stock) if stock is not None else None
                            )
                            if not critic:
                                face_input = face_passage
                            if critic and standing is not None:
                                seat_delta, face_delta, hand = self.central.forecast(
                                    standing,
                                    stock,
                                    hand,
                                    live=take(state)[:, 19:20] > 0
                                    if self.oracle_draws
                                    else None,
                                )
                                seat_input = seat_input + seat_delta
                                face_input = face_input + face_delta
                            faces = (
                                take(critic_faces)
                                if critic and not self.oracle_risk
                                else take(board_faces)
                            )
                            if suits is not None:
                                history = take(model_tokens)[:, PAD_HAND:]
                                faces = suits.board(
                                    faces,
                                    tc.FACE_FACTS
                                    if self.latent_only
                                    or (critic and not self.oracle_predictor)
                                    else tc.FACE_FIELDS,
                                )
                                stock = wu_suits.gather(stock, suits.faces, 1)
                                green = table.green(take(suits.green))
                                face_input = (
                                    green
                                    if face_input is None
                                    else green
                                    + wu_suits.gather(face_input, suits.faces, 1)
                                )
                            board = table(
                                embed,
                                take(model_state),
                                take(offer),
                                take(riichi_info),
                                history,
                                _tile_embeddings(embed, history),
                                private,
                                seat_input,
                                estimates,
                                faces=faces,
                                face_adjustment=face_input,
                                details=info,
                                hand=layout_view,
                            )
                            if critic and private_hands is not None:
                                board = self.central.board(
                                    board,
                                    history,
                                    embed,
                                    concealed,
                                    _tile_embeddings,
                                    table,
                                )
                            if not self.independent_hand and not critic:
                                # Older heads supply their forecasting callback later.
                                return board
                            inject = None
                            if not self.independent_hand:

                                def inject(rows):
                                    return self.critic_forecast.inject(
                                        rows,
                                        take(c),
                                        forecast,
                                        self.actor_decoder.forecast.scale,
                                    )

                            selection = None
                            if self.decision_tokens:
                                selection = decisions.Selection(
                                    take(indices),
                                    take(branches),
                                    take(c),
                                    take(tags),
                                    self.critic_encoder if critic else self.encoder,
                                    (
                                        self.critic_value_token
                                        + self.central.practice_tag
                                        if practice
                                        else self.critic_value_token
                                    )
                                    if critic
                                    else None,
                                    embed.hand_input,
                                    (
                                        self.critic_features.actions
                                        if critic
                                        else self.actions
                                    ).draw_encoder,
                                    take(plans),
                                    take(draw_slots),
                                    take(model_state),
                                    route_draws=take(route_draws),
                                    central=critic and self.central is not None,
                                    stock=stock[..., -1] if stock is not None else None,
                                    passage=None if critic else draw_passage,
                                    latent=self.actor_latent(latent[0], suits)
                                    if self.public_latent and not critic
                                    else None,
                                )
                            result = call_heads.read_with_players(
                                decoder,
                                hand,
                                padding,
                                board,
                                take(c),
                                change(take(option_facts)[..., 4:]),
                                inject,
                                fixed=fixed,
                                option_ids=selection,
                            )
                            return (
                                result
                                if critic and self.central is not None
                                else result[0]
                            )

                        if self.independent_hand:
                            h = read_table(
                                h, actor_mask, actor_memory, actor_fixed, critic=False
                            )
                        else:
                            actor_memory = read_table(
                                h, actor_mask, actor_memory, actor_fixed, critic=False
                            )
                    else:
                        if self.extended_plans:
                            actor_memory = actor_memory + self.actor_seats(seats)
                        actor_memory = actor_memory + F.pad(
                            self.actor_targets(targets), (0, 0, 1, 0)
                        )
                inputs = (c, extra[1], remaining, players, quotes)
                if actor_early is not None:
                    # The joint table already produced the final action rows.
                    if not self.table_context:
                        h, _ = call_heads.read_with_players(
                            self.actor_decoder.decoder,
                            h,
                            actor_mask,
                            actor_memory,
                            c,
                            self.response_decoder.change(option_facts[..., 4:]),
                            None,
                            fixed=actor_fixed,
                        )
                elif self.response_decoder is None:
                    h, forecast = self.actor_decoder(
                        h, actor_mask, actor_memory, forecast_inputs=inputs
                    )
                else:
                    h, forecast = self.response_decoder(
                        h,
                        actor_mask,
                        actor_memory,
                        self.actor_decoder,
                        inputs,
                        option_facts,
                        self,
                    )
            else:
                h = self.actor_decoder(
                    h, actor_mask, memory[0], return_gate=return_gate
                )
                if return_gate:
                    h, scores = h
            if self.actions is not None and not self.tile_heads:
                special = h[:, mask.size(1) :]
                if self.call_head == "incoming":
                    response = self.actions.readout(special).squeeze(-1)
                    declaration = call_heads.declaration_logits(
                        h, actor_t, c, self.actor_decoder, self.discard
                    )
                else:
                    response, declaration = self.actions.scores(special, c)
                if self.call_head:
                    response = self.response_decoder.score(
                        response,
                        self,
                        h,
                        actor_t,
                        c,
                        option_facts,
                        extra[1],
                        action_inputs[2] if self.call_head == "followup" else None,
                    )
        if self.actor_placement and (forecast_predictions or observer_only):
            # A leaf on the Actor graph. Rollouts without forecasts skip it.
            head = self.placement_head(
                decisions.action_rows(h, c), quotes, c[..., 0] != 0
            )
            logits_by_rank, ranks = head[:2]
            final, settled = logits_by_rank[..., :8].split(4, -1)
            forecast = forecast._replace(
                rank_logits=final,
                hand_rank_logits=settled,
                placement_features=ranks,
                rival_rank_logits=logits_by_rank[..., 8:].unflatten(-1, (3, 2, 4))
                if self.all_seat_ranks
                else None,
                rank_order_logits=head[2] if self.joint_ranks else None,
            )
            if observer_only:
                return extra_logits, public_logits, counts, seat_wait, forecast
        value = None
        if timer:
            timer.mark(state, "actor")
        if not actor_only:
            b = h
            aligned = self.critic_features
            details = None
            if self.critic_encoder is not None:
                if aligned is not None:
                    mask = token_mask
                b = encode_hand(
                    self.critic_inputs,
                    self.critic_encoder if self.critic_decoder is not None else None,
                    inventory if aligned is not None else t,
                    mask,
                    getattr(self, "critic_situation", None),
                    getattr(self, "critic_safety", None),
                    critic_early,
                )
                if self.actor_decoder is not None:
                    # Pass public evidence before strategy selection. No value
                    # gradients into A, including its input embeddings.
                    if layout is not None:
                        b, critic_fixed = layout.split(b)
                    u = None
                    if self.oracle_predictor:
                        base_seats = public if self.table_details else memory[0]
                        u = self.critic_opponents(base_seats.detach())
                    if self.critic_forecast is not None:
                        risk = memory[2]
                        if not self.oracle_risk:
                            risk = risk.clone()
                            risk[..., : self.critic_forecast.risk.in_features] = 0
                        if aligned is not None:
                            risk = risk.masked_fill(
                                (t[:, :PAD_HAND, 0] == 0)[..., None], 0
                            )
                        b, u = self.critic_forecast.condition(
                            b, u, players, risk, public_ready=public_ready
                        )
                        if self.turn_forecasts:
                            u = u + F.pad(
                                self.critic_scores(score_features), (0, 0, 1, 0)
                            )
                        if self.wait_profiles:
                            u = u + self.critic_wait_position(seat_wait.positions)
                        if self.rank_changes:
                            if self.oracle_risk:
                                b = b + F.pad(
                                    self.critic_rank_risk.hand(hand_risk),
                                    (0, 0, 1, b.size(1) - PAD_HAND - 1),
                                )
                            u = u + F.pad(
                                self.critic_rank_risk.seats(seat_risk), (0, 0, 1, 0)
                            )
                    if aligned is not None:
                        b = add_local(
                            b, aligned, getattr(self, "critic_near_safe", None)
                        )
                        candidates, candidate_pad = encode_actions(
                            self.critic_inputs, aligned.actions, b, critic_early
                        )
                        if self.critic_decoder is None:
                            b = candidates[:, : mask.size(1)]
                            special = candidates[:, mask.size(1) :]
                            discard = (c[..., 0] == 1) & (c[..., 1] != 1)
                            details = special.masked_fill(
                                discard[..., None], 0
                            ) + aligned.change(option_facts[..., 4:])
                    if self.opponent_tiles and self.oracle_predictor:
                        u = u + F.pad(self.critic_routes(route_prob), (0, 0, 1, 0))
                    if self.table_context:
                        b = read_table(
                            candidates, candidate_pad, u, critic_fixed, critic=True
                        )
                        if self.central is not None:
                            b, recipients = b
                    else:
                        if self.rank_targets:
                            u = u + F.pad(self.critic_targets(targets), (0, 0, 1, 0))
                        if self.extended_plans:
                            u = u + self.critic_seats(seats)
                    if self.critic_decoder is None:
                        b = torch.cat((b, u), 1)
                        mask = F.pad(mask, (0, u.size(1)), value=False)
                    elif not self.table_context:
                        b, _ = call_heads.read_with_players(
                            self.critic_decoder,
                            candidates,
                            candidate_pad,
                            u,
                            c,
                            aligned.change(option_facts[..., 4:]),
                            lambda rows: self.critic_forecast.inject(
                                rows, c, forecast, self.actor_decoder.forecast.scale
                            ),
                            fixed=critic_fixed,
                        )
                if self.critic_decoder is None:
                    b = self.critic_encoder(b, src_key_padding_mask=mask)
            # WU owns a critic-only query at row zero. WE/WF used the masked
            # mean here. Q always reads the individual action rows.
            summary = b[:, 0]
            if (
                self.critic_forecast is not None
                and self.critic_forecast.read is not None
            ):
                summary = self.critic_forecast(
                    b,
                    c,
                    forecast.features,
                    self.actor_decoder.forecast.scale,
                    forecast.placement_features,
                    details=details,
                    return_options=action_values and not self.tile_heads,
                )
                if action_values and not self.tile_heads:
                    summary, options = summary
                    joint = torch.cat(
                        (summary[:, None].expand_as(options), options), -1
                    )
                    q = aligned.q(joint).squeeze(-1).masked_fill(c[..., 0] == 0, 0)
            if self.central is not None:
                # The policy expectation needs the final normalized logits below.
                value = None
            elif self.value_head == "hlgauss":
                value, histogram = self.critic(
                    summary, value_bias if self.opponents is not None else None
                )
            else:
                value = self.critic(summary)
                if self.opponents is not None and value_bias is not None:
                    value = value + value_bias
                value = value.squeeze(-1)
            if timer:
                timer.mark(state, "critic")
        ids = c[..., 2:6]
        kind = c[..., 0]
        if self.tile_heads:
            discards, response = call_heads.tile_scores(
                h,
                actor_t,
                c,
                option_facts,
                self.discard,
                self.response_decoder.output,
                self.actions.readout,
                tile_bias,
                decisions=self.decision_tokens,
            )
            # Center actual response offers on pass. A declaration uses its
            # own decline token, which can be any legal discard index.
            baseline = response[:, :1]
            if self.decision_tokens:
                baseline = baseline * (kind[:, :1] == 2)
            response = response - baseline
            if action_values and self.central is None:
                heads = self.critic_features.q
                # Same nine detached opponent features as the actor shortcut.
                bias = (
                    heads.risk(memory[2][..., : heads.risk.in_features].detach())
                    if "risk" in heads
                    else None
                )
                throws, answers = call_heads.tile_scores(
                    b,
                    actor_t,
                    c,
                    option_facts,
                    heads.discard,
                    heads.response,
                    heads.readout,
                    bias,
                    decisions=self.decision_tokens,
                )
                # Absolute returns for both choices. Neither pass nor dama is
                # a fixed zero. No policy normalization enters the Q loss.
                q = torch.where(
                    kind == 1,
                    torch.where(c[..., 1] == 1, throws[..., 1], throws[..., 0]),
                    answers,
                )
        else:
            selected = selected_tiles(h, ids)
            discards = self.discard(selected)
            if self.call_head == "incoming":
                # Legacy conditional read over the remaining tiles.
                discards = torch.stack((discards[..., 0], declaration), -1)
        if self.opponents is not None and not self.tile_heads:
            # TODO(discard_bias): ablate only this learned 9 -> 2 shortcut.
            # Compare matched replays and games before changing the default.
            bias = F.pad(tile_bias, (0, 0, 1, 0))
            discards = (
                discards
                + bias[torch.arange(len(h), device=h.device)[:, None], ids[..., 0]]
            )
        throw, reach = discards.unbind(-1)
        if self.actions is not None and self.call_head != "incoming":
            reach = reach + declaration
        if self.decision_tokens:
            # No declaration pair during the one-step actor preview.
            throw = torch.where(c[..., 1] == 1, reach, throw)
        else:
            # Legacy discard-first factorization.
            throw = throw + torch.where(
                c[..., 1] != 0, F.logsigmoid(c[..., 1] * reach), 0.0
            )
        if self.actions is None or (
            self.open_hand is not None and not self.independent_hand
        ):
            selected = selected_tiles(h, ids) if self.tile_heads else selected
            features = torch.cat((h[:, :1].expand_as(selected), selected), -1)
        if self.actions is None:
            responses = self.response(features)
            response = responses.gather(
                -1, (kind - 3).clamp_min(0).unsqueeze(-1)
            ).squeeze(-1)
            response = torch.where(kind == 2, 0.0, response)
        logits = torch.where(kind == 1, throw, response)
        if self.open_hand is not None and not self.independent_hand:
            open_logits, adjust = self.open_hand(features, c)
        if self.open_hand is not None and adjust is not None:
            # The three open response kinds occupy indices 3..5. A prior
            # chi, pon or open kan makes our subsequent discards open too.
            already_open = (
                (t[..., 5] == 0)
                & (t[..., 0] >= KINDS.index("chi"))
                & (t[..., 0] <= KINDS.index("daiminkan"))
            ).any(1)
            call = (kind >= 3) & (kind <= 5)
            opened = (kind == 1) & already_open[:, None]
            logits = logits + adjust[..., 0] * call + adjust[..., 1] * opened
            if self.tile_heads and action_values and self.central is None:
                correction = heads.open_bias(self.open_hand.evidence(open_logits, c))
                q = q + correction[..., 0] * call + correction[..., 1] * opened
        if self.decision_tokens:
            logits = decisions.declare_first(logits, response, c, branches)
        if self.tile_heads and action_values and self.central is None:
            q = q.masked_fill(kind == 0, 0)
        if self.grouped_responses:
            logits = response_decoder.adjust_call_mass(logits, kind)
        logits = logits.masked_fill(kind == 0, -torch.inf)
        if self.central is not None and not actor_only:
            choices = c if _wu_critic_rows is None else c[:_wu_critic_rows]
            scores = logits if _wu_critic_rows is None else logits[:_wu_critic_rows]
            vectors = self.central(
                b, choices, recipients if vector_q else recipients[:, :1]
            )
            value = (scores.detach().float().softmax(-1) * vectors[..., 0].float()).sum(
                -1
            )
            q = vectors if vector_q else vectors[..., 0]
        result = logits, value
        if return_discard_risks:
            if _wu_preview:
                discard_risks = self.preview_choices(
                    preview_inputs,
                    logits,
                    discard_risks,
                    visibility if self.meld_visibility else None,
                    public_ready,
                )
            result = (*result, discard_risks)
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
        if count_predictions:
            result = (*result, counts)
        if wait_predictions:
            result = (*result, seat_wait)
        if call_predictions:
            if self.open_hand is None:
                raise ValueError("this policy has no open hand heads")
            result = (*result, open_logits)
        if forecast_predictions:
            result = (*result, forecast)
        if return_gate:
            result = (*result, scores)
        if action_values:
            result = (*result, q)
        return (*result, histogram) if value_logits else result
