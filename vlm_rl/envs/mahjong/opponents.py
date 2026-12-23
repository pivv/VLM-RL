"""Opponent predictions from public tokens. Hidden hands are targets during training only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import discard_calls
from .constants import AKADORAS, PAD_HAND
from .hands import waits
from .history import FEATURES, WINDOW

FACES = 34
TARGET_SHAPE = (3, 1 + FACES + PAD_HAND)


SCORE_START = TARGET_SHAPE[1]
POINT_TARGET_SHAPE = (3, SCORE_START + PAD_HAND)
CALL_START = POINT_TARGET_SHAPE[1]
POINT_UNIT = 80.0  # 8,000 points in the engine's units of 100


def discard_targets(board, obs, *, points=False, public_players=False, calls=False):
    """Labels as of the current discard, before anyone reacts.

    Predict the availability of ron, not the opponent's decision to take it.
    A -1 is not a negative: an illegal tile or a duplicate physical copy is
    omitted. Waiting and ron losses are conditional on structural tenpai.
    """
    if obs.choices[0].kind != "discard":
        raise ValueError("need a discard decision")
    if calls and not points:
        raise ValueError("discard calls require the point prediction layout")
    width = (
        SCORE_START + (PAD_HAND if points else 0) + (discard_calls.SIZE if calls else 0)
    )
    targets = np.full(
        (4 if public_players else 3, width),
        -1,
        dtype=np.int16 if points else np.int8,
    )
    if public_players and obs.drawn:
        # Append self after the three legacy rows. The public observer sees
        # the standing hand before the hidden draw. No such target immediately
        # after chi/pon, and there is never a self-ron or payment target.
        standing = np.bincount([t // 4 for t in obs.hand[:-1]], minlength=FACES)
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
                liability = None
                if board.rules.split_liability and player.pao_who >= 0:
                    liability = 80 * sum(
                        int(v) // 13
                        for k, v in zip(kinds, values, strict=True)
                        if k in (39, 49)
                    )
                payment = board.compute_score(
                    other, obs.seat, basic, True, pao_base=liability
                )
                row[SCORE_START + index] = -payment[obs.seat]
    return targets


def losses(logits, rows, *, weights=None, public_logits=None):
    """Each task has its own denominator. Only legal ron offers supervise points."""
    y = logits.new_tensor(np.stack(rows))
    parts = {}

    def reduce(name, costs, labels):
        mask = labels >= 0
        if weights is not None:
            mask = mask * logits.new_tensor(weights)[:, None, None]
        mass = mask.sum()
        parts[name] = (costs * mask).sum() / torch.where(mass > 0, mass, 1)

    if public_logits is not None:
        # Public memory is ordered self, next, opposite, previous.
        labels = y[:, [3, 0, 1, 2], : 1 + FACES]
        costs = F.binary_cross_entropy_with_logits(
            public_logits, labels.clamp_min(0), reduction="none"
        )
        reduce("public_tenpai", costs[..., :1], labels[..., :1])
        reduce("public_wait", costs[..., 1:], labels[..., 1:])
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
        costs = torch.cat(
            (costs, (expected - y[..., SCORE_START:CALL_START] / POINT_UNIT).square()),
            -1,
        )
        tasks.append(("ron_points", slice(SCORE_START, CALL_START)))
    if logits.size(-1) > CALL_START:
        ce, labels = discard_calls.loss(logits[..., CALL_START:], y[..., CALL_START:])
        reduce("discard_call", ce, labels)
    for name, sl in tasks:
        reduce(name, costs[..., sl], y[..., sl])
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
    ):
        super().__init__()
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
        if calls:
            if not (points and attention and public_players):
                raise ValueError("discard calls require public players and points")
            self.calls = discard_calls.DiscardCalls(width)
            self.target_shape = (4, CALL_START + discard_calls.SIZE)

    def public_queries(self, state, t, public_h, previous, riichi_info):
        visible = t[:, PAD_HAND:]
        seats = torch.arange(4, device=t.device)[None, :, None]
        events = (visible[:, None, :, 5] == seats) & (visible[:, None, :, 6] > 0)
        padding = F.pad(visible[..., 0] == 0, (1, 0), value=False)
        return self.player(state, public_h, events, padding, previous, riichi_info)

    def forward(
        self,
        state,
        t,
        h,
        discard,
        riichi,
        previous=None,
        *,
        public_h=None,
        riichi_info=None,
        return_tile_estimates=False,
    ):
        if return_tile_estimates and self.calls is None:
            raise ValueError("tile estimates require discard call predictions")
        role, face, seat, age = t[..., 0], t[..., 1], t[..., 5], t[..., 6]
        other = torch.arange(1, 4, device=t.device)[None, :, None]
        moves = (seat[:, None] == other) & (age[:, None] > 0)
        throw = moves & ((role[:, None] == discard) | (role[:, None] == riichi))
        face = (face - 1) % FACES
        idx_all = face[:, None, :].expand(-1, 3, -1)
        river = h.new_zeros((len(t), 3, FACES)).scatter_add_(
            2, idx_all, throw.to(h.dtype)
        )
        if self.structured:
            tiles = t[..., 1:5]
            meld_mask = (moves & ~throw)[..., None] & (tiles[:, None] > 0)
            meld = torch.zeros_like(river).scatter_add_(
                2,
                ((tiles - 1) % FACES).flatten(1)[:, None].expand(-1, 3, -1),
                meld_mask.flatten(2).to(h.dtype),
            )
        if self.correction is not None:
            public = self.public_queries(state, t, public_h, previous, riichi_info)
            public_logits = self.ready_wait(public)
            player = self.correction(public[:, 1:], state[:, 20:54], t[:, :PAD_HAND, 1])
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
        pred = self.ready_wait(player)
        if self.structured:
            visible = state[:, None, 54:88].expand_as(river)
            own = state[:, None, 20:54].expand_as(river)
            honor = (torch.arange(FACES, device=h.device) >= 27).expand_as(river)
            local = torch.stack((river, meld / 4, visible, own, honor), -1)
            evidence = self.wait_evidence(local).squeeze(-1)
            pred = torch.cat((pred[:, :, :1], pred[:, :, 1:] + evidence), -1)
        # Red and ordinary fives share the same structural wait. Own river
        # matches also make a discard safe against that particular opponent.
        hand = face[:, :PAD_HAND]
        idx = hand[:, None, :].expand(-1, 3, -1)
        safe = river.gather(2, idx) > 0
        wait = pred[:, :, 1:].gather(2, idx).sigmoid()
        pair = torch.cat(
            (
                player[:, :, None].expand(-1, -1, PAD_HAND, -1),
                h[:, None, 1 : 1 + PAD_HAND].expand(-1, 3, -1, -1),
                wait.unsqueeze(-1),
                safe.unsqueeze(-1),
            ),
            dim=-1,
        )
        ron = self.ron(pair).squeeze(-1)
        ready = pred[:, :, :1].sigmoid()
        risk = ready * ron.sigmoid().masked_fill(safe, 0)
        features = torch.cat((ready.expand_as(wait), ready * wait, risk), 1).transpose(
            1, 2
        )
        result = (
            torch.cat((pred, ron), 2),
            self.actor(features.detach()),
            self.value(ready.squeeze(-1).detach()),
        )
        if self.attention:
            # Keep absolute risk information available alongside the learned
            # seat vectors. PPO can shape the vectors but not the classifiers.
            if self.correction is not None:
                player = torch.cat((public[:, :1], player), 1)
                pred = torch.cat((public_logits[:, :1], pred), 1)
                ready = pred[:, :, :1].sigmoid()
            estimates = torch.cat((ready, ready * pred[:, :, 1:].sigmoid()), -1)
            memory = self.memory_norm(player + self.projection(estimates.detach()))
            if self.points is not None:
                raw = self.points(pair).squeeze(-1)
                amount = F.softplus(raw)
                # Keep absolute probabilities, conditional severities and their
                # products separate for each opponent and candidate hand tile.
                costs = torch.cat((amount, risk * amount), 1).transpose(1, 2)
                advice = self.advice(torch.cat((features, costs), -1).detach())
                predictions = torch.cat((result[0], raw), -1)
                if self.calls is not None:
                    # Only a public kan has a fourth tile in its event row.
                    kans = (t[:, PAD_HAND:, 4] != 0).sum(1)
                    calls, influence = self.calls(pair, state, t[:, :PAD_HAND, 1], kans)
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
            if self.correction is not None:
                return (*result, public_logits)
        return result
