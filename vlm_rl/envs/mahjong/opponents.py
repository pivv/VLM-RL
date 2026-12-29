"""Opponent predictions from public tokens. Hidden hands are targets during training only."""

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import discard_calls, rank_risk, ron_prices, wait_profiles
from . import table_context as tc
from . import turn_forecast as tf
from .constants import AKADORAS, PAD_HAND
from .hands import waits
from .history import FEATURES, WINDOW
from .opponent_tiles import BINS, COPIES, ROUTE_LOGITS, SHANTEN_BINS, route_targets
from .prospects import GOALS
from .response_decoder import CARDINALITY, token_faces
from .safety import face_safety
from .shape import distance

FACES = 34
TARGET_SHAPE = (3, 1 + FACES + PAD_HAND)


SCORE_START = TARGET_SHAPE[1]
POINT_TARGET_SHAPE = (3, SCORE_START + PAD_HAND)
CALL_START = POINT_TARGET_SHAPE[1]  # legacy offset. Call channels always come last.
COUNT_START = CALL_START
ROUTE_START = COUNT_START + FACES
TILE_TARGETS = FACES + len(GOALS)
SHANTEN_TARGETS = FACES + 1
# These training-only columns live before the existing risk and call suffix.
TURNS = slice(ROUTE_START, ROUTE_START + tf.HORIZON)
STAGE = TURNS.stop
SAFE = slice(STAGE + 1, STAGE + 1 + FACES)
TURN_TARGETS = SAFE.stop - COUNT_START


def has_turns(width):
    return width - CALL_START - discard_calls.SIZE in (
        TURN_TARGETS,
        TURN_TARGETS + rank_risk.RON_WIDTH,
    )


def turn_distribution(pred):
    return tf.probabilities(pred[..., CALL_START : CALL_START + tf.WIDTH])


RISK_COLUMNS = slice(-discard_calls.SIZE - rank_risk.RON_WIDTH, -discard_calls.SIZE)


def shanten_distribution(pred):
    """Per rival, P(shanten = 0,1,...,5,6+). Zero agrees with the wait predictor."""
    ready = pred[..., :1].sigmoid()
    future = pred[..., CALL_START : CALL_START + SHANTEN_BINS]
    return torch.cat((ready, (1 - ready) * future.softmax(-1)), -1)


def route_distribution(pred):
    logits = pred[..., CALL_START : CALL_START + ROUTE_LOGITS]
    return logits.unflatten(-1, (len(GOALS), BINS)).softmax(-1)


POINT_UNIT = 80.0  # 8,000 points in the engine's units of 100


def discard_targets(
    board,
    obs,
    *,
    points=False,
    public_players=False,
    calls=False,
    opponent_tiles=False,
    opponent_shanten=False,
    turn_forecasts=False,
    rank_changes=False,
):
    """Labels as of the current discard, before anyone reacts.

    Predict the availability of ron, not the opponent's decision to take it.
    A -1 is not a negative: an illegal tile or a duplicate physical copy is
    omitted. Waiting and ron losses are conditional on structural tenpai.
    """
    if obs.choices[0].kind != "discard":
        raise ValueError("need a discard decision")
    if calls and not points:
        raise ValueError("discard calls require the point prediction layout")
    if opponent_tiles and not (calls and public_players):
        raise ValueError("hand counts require the four-seat call layout")
    if rank_changes and not opponent_tiles:
        raise ValueError("rank risks require the tile and payment labels")
    if opponent_shanten and not opponent_tiles:
        raise ValueError("shanten requires the concealed hand labels")
    tile_width = SHANTEN_TARGETS if opponent_shanten else TILE_TARGETS
    if turn_forecasts:
        if not opponent_tiles or opponent_shanten:
            raise ValueError("turn forecasts replace shanten and need tile counts")
        tile_width = TURN_TARGETS
    width = tile_width * opponent_tiles + (
        SCORE_START + (PAD_HAND if points else 0) + (discard_calls.SIZE if calls else 0)
    )
    width += rank_changes * rank_risk.RON_WIDTH
    targets = np.full(
        (4 if public_players else 3, width),
        -1,
        dtype=np.int16 if points else np.int8,
    )
    if turn_forecasts:
        # Keep structural waits intact for shape supervision and diagnostics.
        targets[:, SAFE] = np.roll(face_safety(obs), -obs.seat - 1, axis=0)
    if public_players and obs.drawn:
        # Append self after the three legacy rows. The public observer sees
        # the standing hand before the hidden draw. No such target immediately
        # after chi/pon, and there is never a self-ron or payment target.
        standing = np.bincount([t // 4 for t in obs.hand[:-1]], minlength=FACES)
        if opponent_tiles:
            targets[3, CALL_START : CALL_START + FACES] = standing
        waiting = waits(standing)
        targets[3, 0] = bool(waiting)
        if waiting:
            targets[3, 1 : 1 + FACES] = 0
            targets[3, np.add(waiting, 1)] = 1
    legal = {}
    for c in obs.choices:
        if c.kind == "discard":
            tile = c.tiles[0]
            legal.setdefault(
                (tile // 4, points and tile in AKADORAS and not obs.game_type & 2), tile
            )
    for j, row in enumerate(targets[:3]):
        other = (obs.seat + j + 1) % 4
        player = board.players[other]
        if opponent_tiles:
            # Only concealed tiles. Open sets, even concealed kans, are public.
            row[CALL_START : CALL_START + FACES] = np.bincount(
                [int(tile) // 4 for tile in player.hand], minlength=FACES
            )
            concealed = tuple(row[COUNT_START:ROUTE_START].tolist())
            if opponent_shanten:
                row[ROUTE_START] = min(distance(concealed)[0], SHANTEN_BINS)
            elif not turn_forecasts:
                row[ROUTE_START : ROUTE_START + len(GOALS)] = route_targets(
                    obs, other, concealed
                )
        row[0] = board.check_player_is_tenpai(other)
        if not row[0]:
            continue
        row[1 : 1 + FACES] = 0
        for face in player.waiting_type:
            row[1 + face] = 1
        for tile in legal.values():
            offers = (
                []
                if player.is_furiten or player.is_temp_furiten
                else board.compute_agari_availables(other, obs.seat, tile, "ron")
            )
            index = obs.hand.index(tile)
            row[1 + FACES + index] = int(bool(offers))
            if points and offers:
                # Single-winner counterfactual at the current discard. Include
                # honba, exclude unrevealed ura and transfers to other winners.
                _, basic, _, _, kinds, values = offers[0]
                payment = board.win_payments(
                    other, obs.seat, basic, kinds, values, first=True
                )
                row[SCORE_START + index] = -payment[obs.seat]
                if rank_changes:
                    initial = (obs.dealer - obs.round_index) % 4
                    row[RISK_COLUMNS].reshape(PAD_HAND, -1)[index] = rank_risk.changes(
                        obs.scores, payment + obs.scores, obs.seat, other, initial
                    )
    return targets


def losses(
    logits,
    rows,
    *,
    weights=None,
    future_weights=None,
    public_logits=None,
    count_logits=None,
    profiles=None,
    safe_faces=None,
    ron_safety=None,
    ron_pair_weight=0.2,
    declared=None,
    defense_weight=1.0,
    linked=None,
):
    """Each task has its own denominator. Only legal ron offers supervise points."""
    y = (
        logits.new_tensor(np.stack(rows))
        if linked is None
        else linked[:, :820].reshape(-1, 4, 205).to(logits.dtype)
    )
    parts = {}
    if profiles is not None:
        parts.update(
            wait_profiles.seat_losses(
                profiles, rows, COUNT_START, weights, linked=linked
            )
        )
    # Preserve structural waits before the downstream legal-threat masking.
    local_labels = (
        y[:, :3, : 1 + FACES].clone()
        if profiles is not None and profiles.local_ready_wait is not None
        else None
    )

    turns = has_turns(y.size(-1))
    if turns:
        safe_faces = y[..., SAFE]
    if safe_faces is not None:
        # A known safe face is negative for *threatening* waits, even
        # when it would complete the hand. Never turn missing labels into zeros.
        waits = y[..., 1 : 1 + FACES]
        waits.masked_fill_((waits >= 0) & (safe_faces > 0), 0)

    if future_weights is None:
        future_weights = weights

    def reduce(name, costs, labels, *, sample_weights=weights, focus=None):
        mask = labels >= 0
        if focus is not None:
            # Reweight examples within a task without scaling the whole head.
            mask = mask * (1.0 + (defense_weight - 1.0) * focus)
        if sample_weights is not None:
            mask = mask * logits.new_tensor(sample_weights)[:, None, None]
        mass = mask.sum()
        parts[name] = (costs * mask).sum() / torch.where(mass > 0, mass, 1)

    if ron_safety is not None:
        # WU supplies the resident [batch, hand, rival] tensor directly.
        safety = (
            ron_safety
            if torch.is_tensor(ron_safety)
            else torch.as_tensor(np.stack(ron_safety), device=logits.device)
        )
        unknown_slots = safety.transpose(1, 2) == 0
    focused = {}
    if defense_weight != 1:
        if declared is None or safe_faces is None or ron_safety is None:
            raise ValueError("defense weighting requires declaration and safety masks")
        focused["wait"] = (~declared[..., None]) & (safe_faces[:, :3] == 0)
        focused["ron"] = unknown_slots
    if ron_safety is not None and ron_pair_weight:
        # Same opponent and decision, only legal and still-uncertain discards.
        sl = slice(1 + FACES, SCORE_START)
        targets = y[:, :3, sl]
        eligible = unknown_slots & (y[:, :3, :1] == 1)
        yes = eligible & (targets == 1)
        no = eligible & (targets == 0)
        pairs = yes[..., :, None] & no[..., None, :]
        scores = logits[..., sl].float()
        margin = scores[..., :, None] - scores[..., None, :]
        count = pairs.sum((-2, -1))
        average = (F.softplus(-margin) * pairs).sum((-2, -1)) / count.clamp_min(1)
        reduce("ron_pair", ron_pair_weight * average[..., None], (count - 1)[..., None])
    if local_labels is not None:
        costs = F.binary_cross_entropy_with_logits(
            profiles.local_ready_wait, local_labels.clamp_min(0), reduction="none"
        )
        reduce("local_tenpai", 0.25 * costs[..., :1], local_labels[..., :1])
        reduce("local_wait", 0.25 * costs[..., 1:], local_labels[..., 1:])
        truth = y[:, :3, COUNT_START:ROUTE_START]
        nll = F.cross_entropy(
            profiles.local_counts.flatten(0, 2),
            truth.long().flatten(),
            ignore_index=-1,
            reduction="none",
        )
        reduce("local_counts", 0.25 * nll.reshape_as(truth), truth)
    if public_logits is not None:
        # Public memory is ordered self, next, opposite, previous.
        labels = y[:, [3, 0, 1, 2], : 1 + FACES]
        costs = F.binary_cross_entropy_with_logits(
            public_logits, labels.clamp_min(0), reduction="none"
        )
        reduce("public_tenpai", costs[..., :1], labels[..., :1])
        reduce("public_wait", costs[..., 1:], labels[..., 1:])
    if count_logits is not None:
        # Logits are observer-first. Targets append self after the three rivals.
        counts = y[:, [3, 0, 1, 2], CALL_START : CALL_START + FACES]
        nll = F.cross_entropy(
            count_logits.reshape(-1, COPIES),
            counts.long().flatten(),
            ignore_index=-1,
            reduction="none",
        ).reshape_as(counts)
        reduce("concealed_counts", nll, counts)
        if safe_faces is not None:
            left, right = [0, 0, 1], [1, 2, 2]
            sizes = counts[:, 1:].sum(-1)

            def compare(name, z, truth, eligible):
                # One positive, one negative for the same face at the same instant.
                yes, no = truth[:, left], truth[:, right]
                mask = eligible & (yes >= 0) & (no >= 0) & (yes != no)
                gap = (z[:, left] - z[:, right]) * (yes - no)
                reduce(name, 0.2 * F.softplus(-gap), yes.masked_fill(~mask, -1))

            # Clamp impossible copies before logsumexp, including fully visible faces.
            count = count_logits[:, 1:].clamp(-50, 50)
            presence = count[..., 1:].logsumexp(-1) - count[..., 0]
            held = counts[:, 1:].clamp_max(1)
            compare(
                "holder_pair",
                presence,
                held,
                (sizes[:, left] == sizes[:, right])[..., None],
            )
            unknown = safe_faces[:, :3] == 0
            compare(
                "wait_pair",
                logits[..., 1 : 1 + FACES],
                y[:, :3, 1 : 1 + FACES],
                unknown[:, left] & unknown[:, right],
            )
        # Layout is determined by the checkpoint's target width.
        width = y.size(-1) - CALL_START - discard_calls.SIZE
        if turns:
            tile_width = TURN_TARGETS
            end = CALL_START + tf.WIDTH
            parts["opponent_turn_play"], parts["opponent_turn_ready"] = tf.losses(
                logits[..., CALL_START:end], y[:, :3, TURNS], future_weights
            )
        elif width in (SHANTEN_TARGETS, SHANTEN_TARGETS + rank_risk.RON_WIDTH):
            tile_width, bins, task = SHANTEN_TARGETS, SHANTEN_BINS, "opponent_shanten"
            # Tenpai already trains the shared binary head below.
            labels = (y[:, :3, ROUTE_START : ROUTE_START + 1] - 1).clamp_min(-1)
        else:
            tile_width, bins, task = TILE_TARGETS, BINS, "opponent_routes"
            labels = y[:, :3, ROUTE_START : ROUTE_START + len(GOALS)]
        risk_width = width - tile_width
        if not turns:
            end = CALL_START + labels.size(-1) * bins
        if (
            risk_width not in (0, rank_risk.RON_WIDTH)
            or logits.size(-1) != end + risk_width + discard_calls.SIZE
        ):
            raise ValueError("incompatible opponent targets and prediction layout")
        if not turns:
            scores = logits[..., CALL_START:end]
            ce = F.cross_entropy(
                scores.reshape(-1, bins),
                labels.long().flatten(),
                ignore_index=-1,
                reduction="none",
            ).reshape_as(labels)
            reduce(task, ce, labels)
        if risk_width:
            labels = y[:, :3, RISK_COLUMNS].unflatten(-1, (PAD_HAND, 2))
            pred = logits[..., RISK_COLUMNS].unflatten(-1, (PAD_HAND, 2))
            costs = F.binary_cross_entropy_with_logits(
                pred, labels.clamp_min(0), reduction="none"
            )
            for j, key in enumerate(("ron_overtaken", "ron_rank_drop")):
                reduce(key, costs[..., j], labels[..., j])
    y = y[:, :3]
    costs = F.binary_cross_entropy_with_logits(
        logits[..., :SCORE_START], y[..., :SCORE_START].clamp_min(0), reduction="none"
    )
    tasks = [
        ("tenpai", slice(0, 1)),
        ("wait", slice(1, 1 + FACES)),
        ("ron", slice(1 + FACES, SCORE_START)),
    ]
    if logits.size(-1) > SCORE_START:
        expected = F.softplus(logits[..., SCORE_START:CALL_START])
        payments = y[..., SCORE_START:CALL_START]
        price_cost = (expected - payments / POINT_UNIT).square()
        if profiles is not None and profiles.ron_prices is not None:
            # Labels in hundreds. Unknown offers, blocked ron and non-waits
            # are not examples of winning a zero-point hand.
            legal = (y[..., 1 + FACES : SCORE_START] == 1) & (payments > 0)
            price_cost = (
                ron_prices.cost(profiles.ron_prices, profiles.ron_codes, payments)
                + 0.1 * price_cost
            )
            reduce("ron_points", price_cost, payments.masked_fill(~legal, -1))
        else:
            reduce("ron_points", price_cost, payments)
    if logits.size(-1) > CALL_START:
        ce, labels = discard_calls.loss(
            logits[..., -discard_calls.SIZE :], y[..., -discard_calls.SIZE :]
        )
        reduce("discard_call", ce, labels, sample_weights=future_weights)
    for name, sl in tasks:
        reduce(name, costs[..., sl], y[..., sl], focus=focused.get(name))
    return parts


class PastHands(nn.Module):
    """One small shared encoder for each player's completed public hands."""

    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(FEATURES, width), nn.GELU(), nn.Linear(width, width)
        )
        self.score = nn.Linear(width, 1, bias=False)
        self.age = nn.Parameter(torch.zeros(WINDOW))
        self.register_buffer(
            "scale", torch.tensor([20, 20, 10, 6, 6, 10, 10, 20, 4, 4, 4, 20.0])
        )

    def forward(self, previous, cold):
        present = previous.any(-1).bool()
        rows = self.encode(previous / self.scale)
        scores = self.score(rows).squeeze(-1) + self.age
        # One prior of unit mass even when no hands are available. The model
        # can weigh individual hands and recency without a long event sequence.
        weights = F.pad(scores.masked_fill(~present, -torch.inf), (1, 0)).softmax(-1)
        return weights[..., :1] * cold + (weights[..., 1:, None] * rows).sum(-2)


class OpponentTokens(nn.Module):
    """Read all visible tokens, marking which moves belong to the queried seat."""

    def __init__(self, width, history, *, seats=3, riichi_context=False):
        super().__init__()
        self.cold = nn.Parameter(torch.randn(width) * 0.1)
        self.position = nn.Parameter(torch.randn(seats, width) * 0.1)
        self.past = PastHands(width) if history else None
        self.status = nn.Linear(2, width, bias=False)
        self.riichi = None
        if riichi_context:
            # Same seed gives the two public models identical shared tensors.
            with torch.random.fork_rng(devices=[]):
                self.riichi = nn.Linear(3, width, bias=False)
        self.query_norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.same_seat = nn.Parameter(torch.ones(self.read.num_heads))
        self.mix = nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, state, h, moves, padding, previous, riichi_info=None):
        # Relative bias favors the queried seat. The caller controls which
        # observations are visible in the memory.
        matches = F.pad(moves, (1, 0), value=False)
        bias = matches[:, None] * self.same_seat[None, :, None, None]
        bias = bias.masked_fill(padding[:, None, None], -torch.inf)
        n = len(self.position)
        status = torch.stack((state[:, 8 - n : 8], state[:, 12 - n : 12]), dim=-1)
        prior = self.cold if self.past is None else self.past(previous, self.cold)
        q = prior + self.position + self.status(status)
        if self.riichi is not None:
            # Double riichi, active ippatsu, elapsed turns on a 20-turn scale.
            flags = riichi_info.to(q.dtype)
            q = q + self.riichi(torch.cat((flags[..., :2], flags[..., 2:] / 20), -1))
        evidence = self.read(
            self.query_norm(q),
            h,
            h,
            attn_mask=bias.flatten(0, 1).to(h.dtype),
            need_weights=False,
        )[0]
        return self.norm(self.mix(q + evidence))


class PublicSeats(nn.Module):
    """Relative seat keys in the public encoder. No private hand features."""

    def __init__(self, original, width):
        super().__init__()
        self.past = original.past
        self.cold = original.cold
        self.position = original.position
        self.facts = nn.Linear(7, width)
        self.norm = original.query_norm

    def forward(self, state, previous, flags):
        prior = self.cold if self.past is None else self.past(previous, self.cold)
        return self.norm(
            prior + self.position + self.facts(tc.seat_fields(state, flags))
        )


class HandCorrection(nn.Module):
    """Condition the three public opponent queries on our concealed tiles."""

    def __init__(self, width):
        super().__init__()
        self.counts = nn.Linear(FACES, width)
        self.face = nn.Embedding(69, width, padding_idx=0)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, opponents, counts, faces):
        # Counts preserve multiplicity, face embeddings distinguish red fives.
        hand = torch.cat((self.counts(counts)[:, None], self.face(faces)), 1)
        padding = F.pad(faces == 0, (1, 0), value=False)
        delta = self.read(
            opponents, hand, hand, key_padding_mask=padding, need_weights=False
        )[0]
        return self.norm(opponents + delta)


class OpponentHeads(nn.Module):
    """One shared readout for each relative opponent, then each opponent/tile pair."""

    def __init__(
        self,
        width,
        structured=False,
        *,
        attention=False,
        history=False,
        points=False,
        public_players=False,
        riichi_context=False,
        calls=False,
        tile_reader=None,
        rank_changes=False,
    ):
        super().__init__()
        self.tiles = tile_reader
        self.wait_head = None
        self.structured = structured
        self.attention = attention
        self.target_shape = POINT_TARGET_SHAPE if points else TARGET_SHAPE
        self.correction = None
        if public_players:
            self.target_shape = (4, self.target_shape[1])
            self.correction = HandCorrection(width)
        extra = FACES * 2 if structured else 0
        if attention:
            self.player = OpponentTokens(
                width,
                history,
                seats=self.target_shape[0],
                riichi_context=riichi_context,
            )
            self.projection = nn.Linear(1 + FACES, width, bias=False)
            self.memory_norm = nn.LayerNorm(width)
        else:
            self.player = nn.Sequential(
                nn.Linear(2 * width + 5 + extra, width), nn.GELU()
            )
        self.ready_wait = nn.Linear(width, 1 + FACES)
        self.river_risk = None
        self.meld_yaku = None
        if structured:
            # Shared across faces and seats, with separate public counts per seat.
            self.wait_evidence = nn.Sequential(
                nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1)
            )
        self.ron = nn.Sequential(
            nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1)
        )
        # Initially preserve the exact base logits and V. The PPO path consumes
        # predictions, while the auxiliary labels train the heads and encoder.
        # TODO(discard_bias): measure the direct discard/riichi logit path
        # before removing it. Keep the richer per-tile advice path enabled.
        # See docs/mahjong-wr.md and mahjong_forecast_probe --modes discard_bias.
        self.actor = nn.Linear(9, 2, bias=False)
        self.value = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.value.weight)
        self.points = None
        if points:
            self.points = nn.Sequential(
                nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1)
            )
            self.advice = nn.Linear(15, width, bias=False)
        self.calls = None
        self.rank_changes = None
        if calls:
            if not (points and attention and public_players):
                raise ValueError("discard calls require public players and points")
            self.calls = discard_calls.DiscardCalls(width)
            width_labels = CALL_START + discard_calls.SIZE
            if self.tiles is not None:
                width_labels += (
                    TURN_TARGETS
                    if self.tiles.turn_forecasts
                    else SHANTEN_TARGETS
                    if self.tiles.opponent_shanten
                    else TILE_TARGETS
                )
            self.target_shape = (4, width_labels)
        if rank_changes:
            with torch.random.fork_rng(devices=[]):
                self.rank_changes = nn.Sequential(
                    nn.Linear(2 * width + 2 + 10 + 1, width),
                    nn.GELU(),
                    nn.Linear(width, 2),
                )
            self.target_shape = (4, self.target_shape[1] + rank_risk.RON_WIDTH)

    def use_table_seats(self, width):
        self.player = PublicSeats(self.player, width)
        self.correction = None
        self.tiles.use_private_read(width)

    def public_queries(self, state, t, public_h, previous, riichi_info):
        visible = t[:, PAD_HAND:]
        if isinstance(self.player, PublicSeats):
            queries = public_h[:, 1:5]
        else:
            seats = torch.arange(4, device=t.device)[None, :, None]
            events = (visible[:, None, :, 5] == seats) & (visible[:, None, :, 6] > 0)
            padding = F.pad(visible[..., 0] == 0, (1, 0), value=False)
            queries = self.player(
                state, public_h, events, padding, previous, riichi_info
            )
        if self.tiles is not None:
            size = 13 - self.tiles.meld_counts(visible) * 3
            queries = queries + self.tiles.size(size[..., None] / 13)
        return queries

    def forward(
        self,
        state,
        t,
        h,
        discard,
        riichi,
        previous=None,
        *,
        public=None,
        tile_inputs=None,
        passage=None,
        safety=None,
        return_tile_estimates=False,
        frozen_reader=False,
        rank_context=None,
        wait_codes=None,
    ):
        if return_tile_estimates and self.calls is None:
            raise ValueError("tile estimates require discard call predictions")
        role, face, seat, age = t[..., 0], t[..., 1], t[..., 5], t[..., 6]
        other = torch.arange(1, 4, device=t.device)[None, :, None]
        moves = (seat[:, None] == other) & (age[:, None] > 0)
        throw = moves & ((role[:, None] == discard) | (role[:, None] == riichi))
        face = (face - 1) % FACES
        idx_all = face[:, None, :].expand(-1, 3, -1)
        ref = state if h is None else h
        river = ref.new_zeros((len(t), 3, FACES)).scatter_add_(
            2, idx_all, throw.to(ref.dtype)
        )
        if self.structured:
            tiles = token_faces(t)
            meld_mask = (moves & ~throw)[..., None] & (tiles[:, None] > 0)
            meld = torch.zeros_like(river).scatter_add_(
                2,
                ((tiles - 1) % FACES).flatten(1)[:, None].expand(-1, 3, -1),
                meld_mask.flatten(2).to(ref.dtype),
            )
        if public is not None:
            public_logits = self.ready_wait(public)
            player = public[:, 1:]
            if self.correction is not None:
                player = self.correction(player, state[:, 20:54], t[:, :PAD_HAND, 1])
        elif self.attention:
            padding = F.pad(role == 0, (1, 0), value=False)
            player = self.player(state, h, moves, padding, previous)
        else:
            counts = torch.stack(
                (
                    throw.sum(-1) / 20,
                    (moves & ~throw).sum(-1) / 4,
                    state[:, 5:8],
                    state[:, 9:12],
                    state[:, 19:20].expand(-1, 3),
                ),
                -1,
            )
            if self.structured:
                counts = torch.cat((counts, river / 4, meld / 4), -1)
            history = moves.to(h.dtype) @ h[:, 1:] / 10
            player = self.player(
                torch.cat((h[:, :1].expand(-1, 3, -1), history, counts), -1)
            )
        count_logits = ron_delta = None
        if self.tiles is not None:
            # Keep trainable action projections below outside this scope.
            with torch.no_grad() if frozen_reader else nullcontext():
                count_logits, adjustment, estimate, *queries = self.tiles(
                    torch.cat((public[:, :1], player), 1),
                    state,
                    t,
                    *tile_inputs,
                    passage=passage,
                    return_queries=self.wait_head is not None
                    or self.tiles.face_key is not None,
                )
            if self.tiles.hand_ron is not None:
                ron_delta = queries.pop(0)
            player = player + estimate
        pred = self.ready_wait(player)
        if self.structured:
            visible = state[:, None, 54:88].expand_as(river)
            # For counts-only readers derive the blocker flag solely from
            # the number visible. Do not expose a separate private histogram.
            blocker = (
                visible == 1
                if self.tiles is not None and self.tiles.face_key is not None
                else state[:, None, 20:54].expand_as(river)
            )
            honor = (torch.arange(FACES, device=t.device) >= 27).expand_as(river)
            local = torch.stack((river, meld / 4, visible, blocker, honor), -1)
            evidence = self.wait_evidence(local).squeeze(-1)
            if count_logits is not None:
                evidence = evidence + adjustment
            if self.river_risk is not None:
                # Public table prefix = round and four players. Corrections
                # use public events, never the opponent's hidden hand.
                correction = self.river_risk(
                    tile_inputs[0][:, 5:], t[:, PAD_HAND:], self.tiles
                )
                evidence = evidence + correction[:, 1:]
                public_logits = public_logits + F.pad(correction, (1, 0))
            pred = torch.cat((pred[:, :, :1], pred[:, :, 1:] + evidence), -1)
        # Red and ordinary fives share the same structural wait. Own river
        # matches also make a discard safe against that particular opponent.
        hand = face[:, :PAD_HAND]
        idx = hand[:, None, :].expand(-1, 3, -1)
        safe = (
            river.gather(2, idx) > 0 if safety is None else safety.transpose(1, 2) != 0
        )
        wait = pred[:, :, 1:].gather(2, idx).sigmoid()
        if self.tiles is not None and self.tiles.turn_forecasts:
            wait = wait.masked_fill(safe, 0)
        if self.tiles is not None and self.tiles.face_key is not None:
            # Slot order is used only to look up a face. Red and plain fives
            # share a risk key; the separate price head still sees red codes.
            faces = queries[0][:, 1:]
            candidate = self.tiles.face_key(
                faces.gather(2, idx[..., None].expand(-1, -1, -1, faces.size(-1)))
            )
        else:
            candidate = h[:, None, 1 : 1 + PAD_HAND].expand(-1, 3, -1, -1)
        pair = torch.cat(
            (
                player[:, :, None].expand(-1, -1, PAD_HAND, -1),
                candidate,
                wait.unsqueeze(-1),
                safe.unsqueeze(-1),
            ),
            dim=-1,
        )
        ron = self.ron(pair).squeeze(-1)
        if ron_delta is not None:
            ron = ron + ron_delta
        ready = pred[:, :, :1].sigmoid()
        risk = ready * ron.sigmoid().masked_fill(safe, 0)
        features = torch.cat((ready.expand_as(wait), ready * wait, risk), 1).transpose(
            1, 2
        )
        result = (
            torch.cat((pred, ron), 2),
            self.actor(features.detach()) if self.actor is not None else None,
            self.value(ready.squeeze(-1).detach()) if self.value is not None else None,
        )
        if self.attention:
            # Keep absolute risk information available alongside the learned
            # seat vectors. The independent observer also stops gradients on
            # the seat vectors at the actor input in PlayerForecast.
            if public is not None:
                player = torch.cat((public[:, :1], player), 1)
                pred = torch.cat((public_logits[:, :1], pred), 1)
                ready = pred[:, :, :1].sigmoid()
            estimates = torch.cat((ready, ready * pred[:, :, 1:].sigmoid()), -1)
            memory = self.memory_norm(player + self.projection(estimates.detach()))
            if self.points is not None:
                if isinstance(self.points, ron_prices.RonPrices):
                    codes = t[:, :PAD_HAND, 1]
                    raw, price_logits = self.points(queries[0][:, 1:], codes)
                else:
                    raw = self.points(pair).squeeze(-1)
                amount = F.softplus(raw)
                # Keep absolute probabilities, conditional severities and their
                # products separate for each opponent and candidate hand tile.
                costs = torch.cat((amount, risk * amount), 1).transpose(1, 2)
                advice = self.advice(torch.cat((features, costs), -1).detach())
                predictions = torch.cat((result[0], raw), -1)
                if self.calls is not None:
                    # U marks one row per set, including an added fourth tile.
                    kans = (
                        (t[:, PAD_HAND:, CARDINALITY] == 4)
                        if t.size(-1) > CARDINALITY
                        else (t[:, PAD_HAND:, 4] != 0)
                    ).sum(1)
                    calls, influence = self.calls(
                        pair,
                        state,
                        t[:, :PAD_HAND, 1],
                        kans,
                        reader=self.tiles if self.river_risk is not None else None,
                    )
                    if self.tiles is not None:
                        predictions = torch.cat(
                            (predictions, self.tiles.routes(player[:, 1:])), -1
                        )
                    if self.rank_changes is not None:
                        context = rank_context[:, :, None].expand(-1, -1, PAD_HAND, -1)
                        change = self.rank_changes(
                            torch.cat(
                                (pair, context, amount.detach().unsqueeze(-1)), -1
                            )
                        )
                        predictions = torch.cat((predictions, change.flatten(2)), -1)
                    predictions = torch.cat((predictions, calls), -1)
                    advice = advice + influence
                result = (predictions, *result[1:], memory, advice)
                if return_tile_estimates:
                    # The critic has its own projection. Do not route its
                    # gradients into the actor's advice layer or classifiers.
                    tile_estimates = torch.cat(
                        (
                            features.detach(),
                            costs.detach(),
                            discard_calls.probabilities(calls.detach()),
                        ),
                        -1,
                    )
                    result = (*result, tile_estimates)
            else:
                result = (*result, memory)
            if public is not None:
                if count_logits is not None:
                    result = (*result, count_logits)
                if self.wait_head is not None:
                    profile = self.wait_head(
                        queries[0], pred, wait_codes, summary=queries[1]
                    )
                    if self.tiles.local_supervision:
                        local, initial = queries[2:]
                        pooled = (
                            local[:, :, FACES]
                            if queries[1] is not None
                            else local.mean(2)
                        )
                        local = local[:, :, :FACES]
                        seat = public[:, 1:] + self.tiles.summary(pooled)
                        raw = self.ready_wait(seat)
                        pre = torch.cat(
                            (
                                raw[..., :1],
                                raw[..., 1:] + self.tiles.adjust(local).squeeze(-1),
                            ),
                            -1,
                        )
                        profile = profile._replace(
                            local_ready_wait=pre, local_counts=initial
                        )
                    if isinstance(self.points, ron_prices.RonPrices):
                        profile = profile._replace(
                            ron_prices=price_logits, ron_codes=codes
                        )
                    result = (*result, profile)
                return (*result, public_logits)
        return result
