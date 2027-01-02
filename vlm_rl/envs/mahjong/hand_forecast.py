"""Forecasts from the acting seat's view and delayed supervision for one hand."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import (
    action_payments,
    dora_forecast,
    event_forecast,
    extra_routes,
    placement,
    rank_risk,
    score_forecast,
    wu_fast,
)
from . import turn_forecast as tf
from . import wait_profiles as wp
from . import yaku_distance as yd
from .action_tokens import selected_tiles
from .constants import YAKUS
from .open_yaku import CALLS
from .response_decoder import OFFSET

GOALS = yd.YAKU + yd.ROUTES
# WQ removes the last three composite tasks. Keep the stored Target layout
# compatible with earlier match caches and checkpoint diagnostics.
SINGLE_GOALS = (*yd.YAKU, "honitsu", "chinitsu")
COMPOSITES = len(GOALS) - len(SINGLE_GOALS)
# Extra settled families for WG, plus the type of win. Multiple flags may hold.
FINISH = (*extra_routes.FAMILIES, "tsumo")
FACES = 34
# Wall draws by all players. A call can reach tenpai later with zero new draws.
TIMES = ("now", "within_4", "5_to_8", "9_to_16", "over_16", "never")
NEVER = len(TIMES) - 1
RESOLVED = ("ron", "tsumo", "yao9")
WIN, HAN, DRAWS, POINTS = range(4)
YAKU = slice(4, 4 + len(GOALS))
TIME = slice(YAKU.stop, YAKU.stop + len(TIMES))
DELAY = TIME.stop
WAIT = slice(DELAY + 1, DELAY + 1 + FACES)
# Each opponent's next-discard mass on our immediate ron waits.
MATCH = slice(WAIT.stop, WAIT.stop + 3)
GROSS = MATCH.stop  # E[hand points received for winning], zero on other outcomes
# Raw logits omit the deterministic "now" category and derived features.
FUTURE_LOGITS = slice(YAKU.stop, YAKU.stop + NEVER)
DELAY_LOGIT = FUTURE_LOGITS.stop
WAIT_LOGITS = slice(DELAY_LOGIT + 1, DELAY_LOGIT + 1 + FACES)


def goals(win):
    """Read settled yaku, never an intended goal or predicted winning shape."""
    kinds = {k for k, _ in win["yaku"]}
    names = {YAKUS[i] for i in kinds}
    value = bool(kinds.intersection(range(10, 21)))
    pairs = "chiitoitsu" in names
    mixed, pure = (
        "honitsu" in names,
        bool(names.intersection(event_forecast.PURE_FLUSH)),
    )
    return (
        "tanyao" in names,
        value,
        "toitoi" in names,
        pairs,
        bool(names.intersection(("kokushi musou", "kokushi musou 13-wait"))),
        mixed,
        pure,
        mixed and pairs,
        pure and pairs,
        mixed and value,
    )


def finish(win):
    names = {YAKUS[k] for k, _ in win["yaku"]}
    return (
        "pinfu" in names,
        bool(names.intersection(event_forecast.OUTSIDE_YAKU)),
        "ittsu" in names,
        "sanshoku doujun" in names,
        "sanshoku doukou" in names,
        bool(names.intersection(("iipeiko", "ryanpeikou"))),
        "sanankou" in names,
        "shousangen" in names,
        bool(win["yakuman"]),
        win.get("kind") == "tsumo" if "kind" in win else -1,
    )


def timing(delay):
    if delay is None:
        return NEVER
    return 1 + (delay > 4) + (delay > 8) + (delay > 16)


class Target(NamedTuple):
    result: tuple  # won, capped han, draws to win, base points and yaku
    when: int
    delay: int
    waits: tuple
    discards: tuple
    opponents: tuple
    # For each relative opponent, win flag followed by yaku conditional on a win.
    opponent_results: tuple = ()
    tsumo_risks: tuple = ()
    finish: tuple = ()
    deal_in: tuple = ()
    released: tuple = ()  # three bitsets, from now to this hand's settlement
    offered: tuple = ()  # first observed waits, only discards after reaching them
    wait_profile: tuple = ()
    turns: tuple = ()
    opponent_scores: tuple = ()
    later_calls: tuple = ()
    own_score: tuple = ()
    payments: tuple = ()
    yaku_review: tuple = ()  # relative seat and goal from a natural near-route decision
    meld_goals: tuple = ()  # one settled yaku bitset per relative seat, self first
    concealed_yaku: tuple = ()
    hidden_dora: tuple = ()


class RoundLabels:
    """Record every move, including forced discards. Only train on stored decisions."""

    def __init__(self, *, turn_forecasts=False):
        self.hidden_dora = {}
        self.timeline = tf.Timeline() if turn_forecasts else None
        self.pending = []
        self.positions = {}
        self.wait_profiles = {}
        self.called_by = {}

    def note_call(self, caller):
        # Passes may separate the discard from the accepted response.
        for i in reversed(range(len(self.pending))):
            if self.pending[i][3] is not None:
                self.called_by[i] = caller
                break

    def record(self, obs, action, table, *, learn=True):
        view = table.observation
        choice = view.choices[action]
        if choice.kind in CALLS:
            self.note_call(view.seat)
        train = learn and len(view.choices) > 1 and choice.kind not in RESOLVED
        discard = choice.tiles[0] // 4 if choice.kind in ("discard", "riichi") else None
        rows = obs.outcomes
        immediate = rows[rows[:, yd.PARENT] == action + 1, yd.IMMEDIATE : yd.WAIT_END]
        waiting = tuple(np.flatnonzero((immediate & 1).any(0)).tolist())
        # Privileged information is used only here, never in the observation.
        ready = tuple(table.board.check_player_is_tenpai(i) for i in range(4))
        if self.timeline is not None:
            if not self.pending:
                self.timeline.start(table.board)
            if train:
                self.hidden_dora[id(obs)] = dora_forecast.target(table.board, view)
                self.timeline.record(id(obs), view.seat, discard is not None)
        if train:
            self.positions[id(obs)] = (
                view.scores,
                (view.dealer - view.round_index) % 4,
            )
        if waiting and obs.wait_codes is not None:
            self.wait_profiles[len(self.pending)] = tuple(
                obs.wait_codes[4 + action].tolist()
            )
        self.pending.append(
            (
                id(obs) if train else None,
                view.seat,
                view.remaining,
                discard,
                waiting,
                ready,
            )
        )

    def settle(self, winners, remaining, supervision, *, final_scores=None, board=None):
        by_seat = {win["seat"]: win for win in winners}
        outcomes = [
            (1, *goals(by_seat[s])) if s in by_seat else (0,) + (-1,) * len(GOALS)
            for s in range(4)
        ]
        meld_goals = tuple(
            event_forecast.settled(by_seat.get(s), outcomes[s][1:], board)
            for s in range(4)
        )
        concealed = tuple(
            event_forecast.concealed_code(by_seat.get(s)) for s in range(4)
        )
        released = [0] * 4
        offered = [()] * 4
        following = [FACES] * 4  # no more discard this hand
        first = [None] * 4
        tsumo = next((w["seat"] for w in winners if w.get("kind") == "tsumo"), None)
        # Row zero is exposure. Caller rows are relative to the discarder.
        later = [[0] * 4 for _ in range(4)]
        for i in reversed(range(len(self.pending))):
            key, seat, start, discard, waiting, ready = self.pending[i]
            future = tuple(later[seat])
            if discard is not None:
                later[seat][0] |= 1 << int(discard)
                if i in self.called_by:
                    later[seat][(self.called_by[i] - seat) % 4] |= 1 << int(discard)
                following[seat] = discard
                released[seat] |= 1 << int(discard)
            if waiting:
                first[seat] = (start, waiting, self.wait_profiles.get(i, ()))
                wait_mask = sum(1 << int(face) for face in waiting)
                offered[seat] = tuple(
                    bool(wait_mask & released[(seat + i) % 4]) for i in (1, 2, 3)
                )
            if key is None:
                continue
            if final_scores is not None:
                before, initial = self.positions[key]
            turns = ()
            if self.timeline is not None:
                from . import opponents as op

                turns = self.timeline.future(key, seat)
                if key in supervision:
                    labels = supervision[key]
                    if len(labels) == 4:
                        labels[3, op.STAGE] = self.timeline.offsets[key][1][seat]
                    for row in range(3):
                        other = (seat + row + 1) % 4
                        labels[row, op.TURNS] = self.timeline.future(key, other)
                        labels[row, op.STAGE] = self.timeline.offsets[key][1][other]
            win = by_seat.get(seat)
            if win is None:
                result = (0,) + (-1,) * (YAKU.stop - 1)
            else:
                han = 13 if win["yakuman"] else min(win["han"], 13)
                result = (
                    1,
                    han,
                    start - remaining,
                    win["hand_points"],
                    *outcomes[seat][1:],
                )

            delay = [None if event is None else start - event[0] for event in first]
            others = [(seat + i) % 4 for i in (1, 2, 3)]
            faces = () if first[seat] is None else first[seat][1]
            supervision["forecast", key] = Target(
                result,
                0 if waiting else timing(delay[seat]),
                delay[seat] or 0,
                tuple(i in faces for i in range(FACES)),
                tuple(following[i] for i in others),
                tuple(0 if ready[i] else timing(delay[i]) for i in others),
                tuple(outcomes[i] for i in others),
                rank_risk.tsumo_targets(before, final_scores, seat, tsumo, initial)
                if final_scores is not None
                else (),
                finish(win) if win is not None else (),
                tuple(by_seat.get(i, {}).get("from") == seat for i in others)
                if self.timeline is None
                else (),
                tuple(released[i] for i in others),
                offered[seat],
                () if first[seat] is None else first[seat][2],
                turns,
                tuple(score_forecast.target(by_seat.get(i)) for i in others)
                if self.timeline is not None
                else (),
                future if self.timeline is not None else (),
                score_forecast.target(win) if self.timeline is not None and win else (),
                action_payments.target(by_seat, seat, others)
                if self.timeline is not None
                else (),
                meld_goals=meld_goals[seat:] + meld_goals[:seat],
                hidden_dora=self.hidden_dora.pop(key, ()),
                concealed_yaku=concealed[seat:] + concealed[:seat],
            )
        self.called_by.clear()
        self.pending.clear()
        self.positions.clear()
        self.wait_profiles.clear()
        if self.timeline is not None:
            self.timeline = tf.Timeline()


def possible_yaku(events, *, include_self=False):
    """Rule out only contradictions with fixed tiles in expanded public events."""
    # OFFSET marks actual meld pieces, unlike GROUP which links claimed discards too.
    seat = events[..., 5]
    offset = events[..., OFFSET]
    fixed = (offset > 0)[..., None] & (
        seat[..., None] == torch.arange(0 if include_self else 1, 4, device=seat.device)
    )
    suit = ((events[..., 1] - 1) % FACES) // 9
    has = (
        fixed[..., None]
        & (suit[..., None, None] == torch.arange(4, device=seat.device))
    ).any(1)
    single_suit = has[..., :3].sum(-1) <= 1
    no_sets = ~has.any(-1)
    no_chi = ~(fixed & (offset != 3)[..., None]).any(1)
    allowed = {
        "toitoi": no_chi,
        "chiitoitsu": no_sets,
        "kokushi": no_sets,
        "honitsu": single_suit,
        "chinitsu": single_suit & ~has[..., 3],
        "honitsu_chiitoitsu": no_sets,
        "chinitsu_chiitoitsu": no_sets,
        "honitsu_yakuhai": single_suit,
    }
    any_hand = torch.ones_like(no_sets)
    return torch.stack([any_hand, *(allowed.get(goal, any_hand) for goal in GOALS)], -1)


class Players(NamedTuple):
    discard_logits: torch.Tensor
    time_logits: torch.Tensor
    discards: torch.Tensor
    times: torch.Tensor
    yaku_logits: torch.Tensor | None = None
    tsumo_logits: torch.Tensor | None = None
    yaku_mask: torch.Tensor | None = None
    scores: score_forecast.Scores | None = None
    later_calls: torch.Tensor | None = None
    meld: event_forecast.MeldPrediction | None = None

    def evidence(self):
        # WJ keeps P(win) separate from the yaku mix among winners.
        return self.conditional() if self.yaku_mask is not None else self.outcomes()

    def conditional(self):
        p = self.yaku_logits.detach().sigmoid()
        return p if self.yaku_mask is None else p.masked_fill(~self.yaku_mask, 0)

    def outcomes(self):
        # Conditional yaku may coexist. Their joint probabilities with winning
        # are bounded by the player's probability of winning this hand.
        p = self.conditional()
        return torch.cat((p[..., :1], p[..., :1] * p[..., 1:]), -1)


def time_distribution(now, future):
    return torch.cat((now, (1 - now) * future.softmax(-1)), -1)


def mask_time(logits, remaining):
    # After calling, the next discard can happen before another wall draw.
    lower = wu_fast.constant(remaining, (0, 5, 9, 17, 0))
    return logits.masked_fill(remaining[:, None, None] < lower, -torch.inf)


def seat_future(discards, times, face_memory):
    # The three per-face distributions live in the shared table keys.
    # Keep the probability of no further discard and timing on the seat.
    return torch.cat((discards[..., FACES:] if face_memory else discards, times), -1)


def seat_projection(project, discards, times, face_memory, public_ready):
    x = seat_future(discards, times, face_memory).detach()
    if public_ready is None:
        return F.pad(project(x), (0, 0, 1, 0))
    # Self = how ready we look publicly. Only other seats have future timing.
    own = F.pad(public_ready.detach(), (1, len(TIMES) - 1))
    return project(torch.cat((own, x), 1))


class PlayerForecast(nn.Module):
    """Shared across seats. Condition on the existing player/history encoder."""

    def __init__(
        self,
        width,
        *,
        separate_public=False,
        opponent_yaku=False,
        rank_changes=False,
        goals=GOALS,
    ):
        super().__init__()
        self.separate_public = separate_public
        self.face_memory = False
        self.discard = nn.Linear(width, FACES + 1)
        self.future = nn.Linear(width, NEVER)
        self.project = nn.Linear(FACES + 1 + len(TIMES), width, bias=False)
        nn.init.zeros_(self.project.weight)
        self.yaku = self.yaku_project = None
        if opponent_yaku:
            self.yaku = nn.Linear(width, 1 + len(goals))
            self.yaku_project = nn.Linear(1 + len(goals), width, bias=False)
            nn.init.zeros_(self.yaku_project.weight)

        self.tsumo = None
        if rank_changes:
            with torch.random.fork_rng(devices=[]):
                self.tsumo = nn.Sequential(
                    nn.Linear(width + 11, width), nn.GELU(), nn.Linear(width, 3)
                )

    def forward(
        self,
        memory,
        ready_logits,
        seen,
        remaining,
        *,
        public=None,
        rank_context=None,
        yaku_mask=None,
        public_ready=None,
        seat_latent=True,
        meld=None,
        yaku_scale=None,
        actor_ready=None,
        discard_order=None,
    ):
        others = memory[:, 1:]
        raw = self.discard(others)
        if discard_order is not None:
            from .wu_suits import face_ids, replace_axis

            raw = replace_axis(raw, 0, face_ids(discard_order.argsort(1)))
        # Copies in our hand or already revealed cannot be discarded by another seat.
        unavailable = F.pad(seen >= 1, (0, 1), value=False)
        raw = raw.masked_fill(unavailable[:, None], -torch.inf)
        future = mask_time(self.future(others), remaining)
        p = raw.detach().softmax(-1)
        times = time_distribution(ready_logits.detach().sigmoid(), future.detach())
        actor_times = (
            times
            if actor_ready is None
            else time_distribution(actor_ready, future.detach())
        )
        evidence = (
            seat_projection(
                self.project, p, actor_times, self.face_memory, public_ready
            )
            if self.project is not None
            else None
        )
        # Read before private hand correction. Only the training targets know
        # how this hand will actually end, including multiple ron winners.
        yaku = self.yaku(public[:, 1:]) if self.yaku is not None else None
        profiles = meld is not None and meld.flush is not None
        if profiles:
            fixed_value = meld.allowed[:, 1:, :, 1].any(-1)
            yaku = yaku.float()
            yaku[..., 2] = yaku[..., 2].masked_fill(fixed_value, 30.0)
            flush = event_forecast.flush_marginals(meld.flush[:, 1:])
            yaku = torch.cat((yaku, torch.logit(flush.clamp(1e-12, 1 - 1e-7))), -1)
        if yaku_mask is not None:
            yaku_mask = yaku_mask[..., : yaku.size(-1)]
            yaku = yaku.masked_fill(~yaku_mask, -30.0)
        tsumo = None
        if self.tsumo is not None:
            left = remaining[:, None, None].expand(-1, 3, 1) / 70
            tsumo = self.tsumo(torch.cat((others, rank_context, left), -1))
        players = Players(raw, future, p, times, yaku, tsumo, yaku_mask, meld=meld)
        if evidence is None:
            return None, players
        if yaku is not None:
            signals = players.evidence()
            if yaku_scale is not None:
                signals = torch.cat(
                    (
                        signals[..., :1],
                        event_forecast.adjust(signals[..., 1:], yaku_scale[:, 1:]),
                    ),
                    -1,
                )
            if profiles:
                signals[..., 2].masked_fill_(fixed_value, 1)
                signals[..., 6:8] = event_forecast.flush_marginals(
                    meld.flush[:, 1:], None if yaku_scale is None else yaku_scale[:, 1:]
                )
            evidence = evidence + F.pad(self.yaku_project(signals), (0, 0, 1, 0))
        # Prediction losses still train the observer. Policy gradients can
        # train the projections and decoder, without changing the observer.
        if not seat_latent:
            return evidence, players
        base = memory.detach() if self.separate_public else memory
        if public_ready is not None:
            # The shared face keys carry the individual wait and count distributions.
            base = public.detach()
        return base + evidence, players


class HandDetails(NamedTuple):
    finish: torch.Tensor
    deal_in: torch.Tensor | None
    released: torch.Tensor
    offered: torch.Tensor
    possible: torch.Tensor
    wait_logits: torch.Tensor | None = None
    turn_logits: torch.Tensor | None = None
    whole_logits: torch.Tensor | None = None
    scores: score_forecast.Scores | None = None
    payments: action_payments.Payments | None = None


class Prediction(NamedTuple):
    logits: torch.Tensor
    features: torch.Tensor
    possible: torch.Tensor
    active: torch.Tensor
    remaining: torch.Tensor
    players: Players
    rank_logits: torch.Tensor | None = None
    placement_features: torch.Tensor | None = None
    details: HandDetails | None = None
    wait_profile: torch.Tensor | None = None
    overtake: torch.Tensor | None = None
    calibration_mask: torch.Tensor | None = None
    hand_rank_logits: torch.Tensor | None = None
    # Clockwise from the acting seat, then final/hand-end, then 1st through 4th.
    rival_rank_logits: torch.Tensor | None = None
    # Optional 24-way joint training logits for each action and horizon.
    rank_order_logits: torch.Tensor | None = None


def evidence(rows, candidates):
    """Union over follow-ups. Unresolved calls cannot claim an immediate wait."""
    known = rows[..., yd.KNOWN : yd.KNOWN + 1]
    basic = rows[..., yd.POSSIBLE : yd.SHAPE]
    suits = rows[..., yd.WIDTH + 1 : yd.IMPROVING : 2].unflatten(
        -1, (3, len(yd.ROUTES))
    )
    immediate = rows[..., yd.IMMEDIATE : yd.WAIT_END] & 1
    # Deduplicate red/ordinary quotes. The opponent model predicts one face.
    ron = (rows[..., yd.MODE] == yd.RON) & (rows[..., yd.FOLLOWUP] == 0)
    face = (rows[..., yd.WAIT] - 1) % FACES
    valid = torch.zeros_like(immediate).scatter_(
        -1, face[..., None], ron.long()[..., None]
    )
    flags = torch.cat((known, basic, suits.amax(-2), immediate, valid), -1)
    combined = rows.new_zeros((len(rows), candidates + 1, flags.size(-1)))
    combined.scatter_add_(
        1, rows[..., yd.PARENT : yd.PARENT + 1].expand_as(flags), flags
    )
    return (combined[:, 1:] > 0).split((1, len(GOALS), FACES, FACES), -1)


def option_indices(h, choices):
    """Map ordinary discards to hand slots and all other actions to option rows."""
    n = choices.size(1)
    discard = (choices[..., 0] == 1) & (choices[..., 1] != 1)
    special = torch.arange(h.size(1) - n, h.size(1), device=h.device)
    ids = torch.where(discard, choices[..., 2], special)
    return ids[..., None].expand(-1, -1, h.size(-1))


def hand_prediction(
    raw,
    choices,
    outcomes,
    remaining,
    players,
    rank_logits,
    rank_features,
    *,
    scores=None,
):
    """Return trainable logits and detached evidence for both decision towers."""
    known, possible, immediate, ron = evidence(outcomes, choices.size(1))
    if raw.size(-1) == WAIT_LOGITS.stop - COMPOSITES:
        # Restore the legacy indices only for the shared time/wait/metric
        # code. There are no trainable logits for the removed entries.
        end = YAKU.stop - COMPOSITES
        raw = torch.cat(
            (
                raw[..., :end],
                raw.new_zeros((*raw.shape[:-1], COMPOSITES)),
                raw[..., end:],
            ),
            -1,
        )
        possible[..., -COMPOSITES:] = False
    active = known.squeeze(-1) & (choices[..., 0] != 0)
    # Only the supervised loss trains the readouts. The actor learns how
    # strongly to use predictions, alongside the unmodified rule features.
    pred = raw.detach()
    p = pred.sigmoid()
    win = p[..., :1]
    horizon = remaining[:, None, None]
    now = immediate.any(-1, keepdim=True)
    times = time_distribution(
        now.to(p.dtype), mask_time(pred[..., FUTURE_LOGITS], remaining)
    )
    delay = (~now) * p[..., DELAY_LOGIT, None] * horizon
    waits = torch.where(now, immediate, (1 - times[..., -1:]) * p[..., WAIT_LOGITS])
    if scores is None:
        points = 8000 * F.softplus(pred[..., POINTS, None])
        han = 1 + 12 * p[..., HAN : HAN + 1]
    else:
        points = scores.expected_points()[..., None]
        han = scores.expected_han()[..., None]
    # This overlap is not a ron probability. Another player could win first.
    match = ron.to(p.dtype) @ players.discards[..., :FACES].transpose(1, 2)
    features = torch.cat(
        (
            win,
            han,
            p[..., DRAWS : DRAWS + 1] * horizon,
            points,
            win * p[..., YAKU] * possible,
            times,
            delay,
            waits,
            match,
            win * points,
        ),
        -1,
    ).masked_fill(~active[..., None], 0)
    return Prediction(
        raw, features, possible, active, remaining, players, rank_logits, rank_features
    )


class HandForecast(nn.Module):
    """Read one action token per candidate, then write only to that same token."""

    def __init__(self, width, rank_forecast=False, rank_utility=placement.BONUS):
        super().__init__()
        # Immediate readiness is computed. The network predicts the five future bins only.
        self.predict = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, WAIT_LOGITS.stop),
        )
        self.project = nn.Linear(GROSS + 1, width, bias=False)
        nn.init.zeros_(self.project.weight)
        scale = torch.ones(GROSS + 1)
        scale[GROSS] = 8000
        scale[HAN], scale[DRAWS], scale[POINTS], scale[DELAY] = 13, 70, 8000, 70
        self.register_buffer("scale", scale)
        self.ranks = None
        # Keep the initial weights of all common layers identical across runs.
        if rank_forecast:
            with torch.random.fork_rng(devices=[]):
                self.ranks = placement.RankForecast(width, rank_utility)
                self.rank_project = nn.Linear(placement.FEATURES, width, bias=False)
                nn.init.zeros_(self.rank_project.weight)

    def forward(self, h, choices, outcomes, remaining, players, quotes=None):
        # Riichi and ordinary discard of the same tile have different tokens.
        index = option_indices(h, choices)
        tokens = h.gather(1, index)
        raw = self.predict(tokens)
        rank_logits = rank_features = None
        if self.ranks is not None:
            # A known win has no future hand forecast, but its placement
            # evidence still belongs to the win candidate, never the pass.
            rank_logits, rank_features = self.ranks(
                tokens, quotes, choices[..., 0] != 0
            )
        prediction = hand_prediction(
            raw, choices, outcomes, remaining, players, rank_logits, rank_features
        )
        update = self.project(prediction.features / self.scale)
        if self.ranks is not None:
            update = update + self.rank_project(rank_features)
        return h.scatter_add(1, index, update), prediction


class CriticForecast(nn.Module):
    """Estimate V(s) using a set of prospects available *before* sampling."""

    def __init__(
        self, width, riichi, *, opponent_yaku=False, rank_forecast=False, goals=GOALS
    ):
        super().__init__()
        self.riichi = riichi
        self.players = nn.Linear(FACES + 1 + len(TIMES), width, bias=False)
        self.face_memory = False
        # Per opponent: tenpai, wait, ron, points, expected loss, and call types.
        self.risk = nn.Linear(3 * (5 + len(CALLS)), width, bias=False)
        self.call_risk = None
        self.kind = nn.Embedding(riichi + 1, width, padding_idx=0)
        self.prospects = nn.Linear(GROSS + 1, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        # Preserve the original V and PPO advantages at initialization.
        for layer in (self.players, self.risk, self.read.out_proj):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.read.out_proj.bias)
        self.yaku_project = None
        if opponent_yaku:
            self.yaku_project = nn.Linear(1 + len(goals), width, bias=False)
            nn.init.zeros_(self.yaku_project.weight)
        self.rank_project = None
        if rank_forecast:
            with torch.random.fork_rng(devices=[]):
                self.rank_project = nn.Linear(placement.FEATURES, width, bias=False)

    def condition(self, state, memory, players, risk, *, public_ready=None):
        evidence = seat_projection(
            self.players,
            players.discards,
            players.times,
            self.face_memory,
            public_ready,
        )
        if self.yaku_project is not None:
            evidence = evidence + F.pad(
                self.yaku_project(players.evidence()), (0, 0, 1, 0)
            )
        memory = memory + evidence
        if self.call_risk is None:
            advice = self.risk(risk.detach())
        else:
            loss, calls = risk.detach().split(
                (self.risk.in_features, self.call_risk.in_features), -1
            )
            advice = self.risk(loss) + self.call_risk(calls)
        state = state + F.pad(advice, (0, 0, 1, state.size(1) - risk.size(1) - 1))
        return state, memory

    def inject(self, h, choices, prediction, scale):
        # Same scatter as HandForecast. The forecaster runs only once.
        delta = self.prospects(prediction.features.detach() / scale)
        if self.rank_project is not None:
            delta = delta + self.rank_project(prediction.placement_features.detach())
        return h.scatter_add(1, option_indices(h, choices), delta), None

    def forward(
        self,
        encoded,
        choices,
        features,
        scale,
        rank_features=None,
        *,
        details=None,
        return_options=False,
    ):
        # Only critic embeddings link each prospective hand to its tile(s).
        # Include pass and immediate wins by type. No selected action or logits.
        kind = torch.where(choices[..., 1] == 1, self.riichi, choices[..., 0])
        if self.kind is None:
            # Mirrored backbone already injected both deterministic outcomes
            # and estimated forecasts. Gather the updated options exactly once.
            options = encoded.gather(1, option_indices(encoded, choices))
        else:
            hand = selected_tiles(encoded, choices[..., 2:6])
            options = self.kind(kind) + hand + self.prospects(features.detach() / scale)
            if self.rank_project is not None:
                options = options + self.rank_project(rank_features.detach())
            if details is not None:
                options = options + details
        options = self.norm(options)
        # The encoder already normalizes CLS. Duplicate copies and padding
        # have kind 0, and each live observation has at least one legal choice.
        query = encoded[:, :1]
        change = self.read(
            query, options, options, key_padding_mask=kind == 0, need_weights=False
        )[0]
        summary = (query + change).squeeze(1)
        return (summary, options) if return_options else summary


def later_targets(labels, like):
    """Future calls conditional on a later discard by us. Never label unoffered faces."""
    masks = torch.tensor(
        [t.later_calls or (0,) * 4 for t in labels],
        device=like.device,
        dtype=torch.long,
    )
    bits = (masks[..., None] >> torch.arange(FACES, device=like.device)) & 1
    return bits[:, 1:].to(like.dtype), bits[:, :1].bool().expand(-1, 3, -1)


def losses(pred, actions, targets, *, rare_yaku_weight=1.0, linked=None):
    """Only actual actions. Conditional estimates have separate denominators."""
    raw, _, possible, active, remaining, players = pred[:6]
    index = (
        torch.arange(len(actions), device=raw.device),
        torch.as_tensor(actions, device=raw.device),
    )
    chosen = raw[index]
    if linked is not None:
        if pred.calibration_mask is None or pred.details is not None:
            raise ValueError("unexpected WU prediction schema")
        observed = linked[:, 1199].bool()
        known = active[index] & observed
        y = linked[:, 1102:1103].to(raw.dtype)
        other = linked[:, 963:966].long()
        discard = linked[:, 960:963].long()
    else:
        empty = Target((0,) * YAKU.stop, 0, 0, (0,) * FACES, (FACES,) * 3, (0,) * 3)
        labels = [t if t is not None else empty for t in targets]
        y = chosen.new_tensor([t.result for t in labels])
        when = torch.tensor([t.when for t in labels], device=raw.device)
        known = active[index] & torch.tensor(
            [t is not None for t in targets], device=raw.device
        )
        # A draw or a rival win is a negative example for our win probability.
        # It cannot tell us which yaku, han or payout our winning hand would have
        # had. Tenpai timing and observed waits have their own observation masks.
        won = known & (y[:, WIN] == 1)
        future = known & (when > 0)
        reached = future & (when != NEVER)

    def mean(cost, mask):
        return cost.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    def binary(logits, target, mask):
        return mean(
            F.binary_cross_entropy_with_logits(
                logits, target.clamp_min(0), reduction="none"
            ),
            mask,
        )

    def yaku_loss(logits, target, mask, review=()):
        if players.yaku_logits is not None:
            n = players.yaku_logits.size(-1) - 1
            logits, target, mask = logits[..., :n], target[..., :n], mask[..., :n]
        if rare_yaku_weight == 1 and not torch.is_tensor(review) and not review:
            return binary(logits, target, mask)
        # Weight families, not positive examples. This preserves the target
        # prevalence within each task. Keep the scale stable across batches.
        rare = {
            "chiitoitsu",
            "kokushi",
            "honitsu",
            "chinitsu",
            "honitsu_chiitoitsu",
            "chinitsu_chiitoitsu",
            "honitsu_yakuhai",
        }
        scale = wu_fast.constant(
            logits,
            [
                rare_yaku_weight if name in rare else 1.0
                for name in GOALS[: logits.size(-1)]
            ],
        )
        cost = F.binary_cross_entropy_with_logits(
            logits, target.clamp_min(0), reduction="none"
        )
        if torch.is_tensor(review):
            scale = scale * (1 + review[..., : logits.size(-1)].to(scale.dtype))
        elif review:
            # One extra copy per matched real observer/seat/task. The sign
            # still comes from settlement, never from a branch or distance.
            scale = scale.expand_as(cost).clone()
            scale[tuple(zip(*review, strict=True))] *= 2
        return mean(cost * (scale / scale.mean()), mask)

    def category(logits, target, mask):
        return mean(
            F.cross_entropy(logits.movedim(-1, 1), target, reduction="none"), mask
        )

    if linked is None:
        other = torch.tensor([t.opponents for t in labels], device=raw.device)
        discard = torch.tensor([t.discards for t in labels], device=raw.device)
        waits = chosen.new_tensor([t.waits for t in labels])
        delays = chosen.new_tensor([t.delay for t in labels])
    if pred.calibration_mask is not None:
        valid = known & pred.calibration_mask[index]
        parts = {"forecast_win": binary(chosen[:, WIN], y[:, WIN], valid)}
    else:
        parts = {
            "forecast_win": binary(chosen[:, WIN], y[:, WIN], known),
            "forecast_goal": yaku_loss(
                chosen[:, YAKU],
                y[:, YAKU],
                won[:, None] & possible[index] & (y[:, YAKU] >= 0),
            ),
            "forecast_han": mean(
                (chosen[:, HAN].sigmoid() - (y[:, HAN] - 1) / 12).square(), won
            ),
            "forecast_points": mean(
                (F.softplus(chosen[:, POINTS]) - y[:, POINTS] / 8000).square(), won
            ),
            "forecast_draws": mean(
                (
                    chosen[:, DRAWS].sigmoid() - y[:, DRAWS] / remaining.clamp_min(1)
                ).square(),
                won & (remaining > 0),
            ),
            "forecast_time": category(
                mask_time(raw[..., FUTURE_LOGITS], remaining)[index],
                (when - 1).clamp_min(0),
                future,
            ),
            "forecast_delay": mean(
                (
                    chosen[:, DELAY_LOGIT].sigmoid() - delays / remaining.clamp_min(1)
                ).square(),
                reached & (remaining > 0),
            ),
            "forecast_wait": binary(
                chosen[:, WAIT_LOGITS], waits, reached[:, None].expand_as(waits)
            ),
        }
    parts.update(
        {
            "forecast_opponent_time": category(
                players.time_logits,
                (other - 1).clamp_min(0),
                known[:, None] & (other > 0),
            ),
            "forecast_discard": category(
                players.discard_logits, discard, known[:, None].expand_as(other)
            ),
        }
    )
    if players.later_calls is not None:
        if linked is not None:
            future_calls = linked[:, 966:1102].reshape(-1, 4, 34)
            later = future_calls[:, 1:].to(raw.dtype)
            exposed = future_calls[:, :1].bool().expand_as(later)
        else:
            later, exposed = later_targets(labels, raw)
        parts["forecast_later_calls"] = binary(
            players.later_calls, later, known[:, None, None] & exposed
        )
    if pred.details is not None:
        detail = pred.details
        if detail.scores is not None:
            # Replace the earlier scalar targets. Only the actual winning
            # option receives a conditional score or yaku label.
            parts.pop("forecast_han")
            parts.pop("forecast_points")
            scores = score_forecast.Scores(*(x[index] for x in detail.scores))
            values = chosen.new_tensor(
                [t.own_score or score_forecast.MISSING for t in labels],
                dtype=torch.float32,
            )
            parts.update(
                score_forecast.distribution_losses(
                    scores, values.masked_fill(~won[:, None], -1), "own"
                )
            )
            parts.update(action_payments.losses(detail.payments, index, labels, known))
        if detail.turn_logits is not None:
            turns = chosen.new_tensor([t.turns or (-1,) * tf.HORIZON for t in labels])
            # Measure our shape only at observed turns. A rival ending
            # the hand before turn h gives no evidence for this particular head.
            parts["forecast_turn_ready"] = binary(
                detail.turn_logits[index],
                (turns == 1).float(),
                known[:, None] & (turns >= 0) & (turns != tf.ENDED),
            )
        if detail.wait_logits is not None:
            logits = detail.wait_logits[index]
            codes = np.asarray(
                [t.wait_profile or (0,) * FACES for t in labels], dtype=np.int16
            )
            if logits.ndim == 2:
                # Multi-label union over a single hand, not one example per wait.
                codes = torch.as_tensor(
                    np.bitwise_or.reduce(codes, axis=-1), device=raw.device
                )
                observed = reached & (codes != 0)
            else:
                codes = torch.as_tensor(codes, device=raw.device)
                observed = reached[:, None] & waits.bool() & (codes != 0)
            truth = wp.unpack(codes, raw.dtype)
            if detail.whole_logits is not None:
                whole = truth[..., : wp.S].amax(-2)
                parts["forecast_wait_whole"] = binary(
                    detail.whole_logits[index],
                    whole,
                    observed.any(-1, keepdim=True).expand_as(whole),
                )
            for task, span in (
                ("shape", slice(None, wp.S)),
                ("position", slice(wp.S, None)),
            ):
                target = truth[..., span]
                parts["forecast_wait_" + task] = binary(
                    logits[..., span], target, observed[..., None].expand_as(target)
                )
        # Gather before reducing. No counterfactual labels on unplayed actions.
        result = chosen.new_tensor([t.finish or (-1,) * len(FINISH) for t in labels])
        if detail.deal_in is not None:
            deal_in = chosen.new_tensor([t.deal_in or (-1,) * 3 for t in labels])
            parts["forecast_deal_in"] = binary(
                detail.deal_in[index], deal_in, known[:, None] & (deal_in >= 0)
            )
        offered = chosen.new_tensor([t.offered or (-1,) * 3 for t in labels])
        bits = torch.tensor(
            [t.released or (-1,) * 3 for t in labels], device=raw.device
        )
        actual = (bits[..., None] >> torch.arange(FACES, device=raw.device)) & 1
        parts.update(
            forecast_finish=binary(
                detail.finish[index], result, won[:, None] & (result >= 0)
            ),
            forecast_released=binary(
                detail.released[index],
                actual.float(),
                known[:, None, None]
                & (bits[..., None] >= 0)
                & detail.possible[:, None],
            ),
            forecast_offered=binary(
                detail.offered[index], offered, known[:, None] & (offered >= 0)
            ),
        )
    if players.scores is not None:
        if linked is not None:
            price = (
                linked[:, 1145:1196]
                .reshape(-1, 3, 17)
                .float()
                .masked_fill(~observed[:, None, None], -1)
            )
            price[:, :, 2] = torch.where(price[:, :, 2] < 0, -1, price[:, :, 2] * 100)
            parts.update(
                score_forecast.distribution_losses(players.scores, price, "opponent")
            )
        else:
            parts.update(score_forecast.losses(players.scores, labels))
    if players.tsumo_logits is not None:
        missing = ((-1, -1, -1),) * 3
        y_tsumo = (
            linked[:, 1103:1112]
            .reshape(-1, 3, 3)
            .to(raw.dtype)
            .masked_fill(~observed[:, None, None], -1)
            if linked is not None
            else chosen.new_tensor([t.tsumo_risks or missing for t in labels])
        )
        for j, name in enumerate(("tsumo", "tsumo_overtaken", "tsumo_rank_drop")):
            parts["forecast_opponent_" + name] = binary(
                players.tsumo_logits[..., j], y_tsumo[..., j], y_tsumo[..., j] >= 0
            )
    if players.yaku_logits is not None:
        missing = ((-1,) * (1 + len(GOALS)),) * 3
        results = (
            linked[:, 1112:1145]
            .reshape(-1, 3, 11)
            .to(raw.dtype)
            .masked_fill(~observed[:, None, None], -1)
            if linked is not None
            else chosen.new_tensor([t.opponent_results or missing for t in labels])
        )
        raw_yaku = players.yaku_logits
        results = results[..., : raw_yaku.size(-1)]
        if players.meld is not None:
            if linked is None:
                codes = chosen.new_tensor(
                    [t.meld_goals or (-1,) * 4 for t in labels], dtype=torch.long
                )
            elif linked.size(1) >= event_forecast.LABELS.stop:
                codes = linked[:, event_forecast.LABELS].masked_fill(
                    ~observed[:, None], -1
                )
            else:
                codes = linked.new_full((len(linked), 4), -1)
            labels_meld, family, pattern = players.meld.targets(codes)
            if players.meld.outside is not None:
                outside = players.meld.outside
                kind = event_forecast.outside_targets(codes)
                parts["forecast_outside_yaku"] = binary(
                    outside[..., 0],
                    (kind > 0).float(),
                    (kind >= 0) & (outside[..., 0] != -1e4),
                )
                parts["forecast_outside_type_yaku"] = category(
                    outside[..., 1:],
                    (kind - 1).clamp_min(0),
                    (kind > 0) & ((outside[..., 1:] != -1e4).sum(-1) > 1),
                )
            if players.meld.concealed is not None:
                from . import wu_link

                kind = (
                    chosen.new_tensor(
                        [t.concealed_yaku or (-1,) * 4 for t in labels],
                        dtype=torch.long,
                    )
                    if linked is None
                    else wu_link.concealed_targets(linked).masked_fill(
                        ~observed[:, None], -1
                    )
                )
                san, pair, double = players.meld.concealed.unbind(-1)
                parts["forecast_sanankou_yaku"] = binary(
                    san, (kind == 1).float(), (kind >= 0) & (san != -1e4)
                )
                parts["forecast_peikou_yaku"] = binary(
                    pair, (kind >= 2).float(), (kind >= 0) & (pair != -1e4)
                )
                parts["forecast_ryanpeikou_yaku"] = binary(
                    double, (kind == 3).float(), (kind >= 2) & (double != -1e4)
                )
            learned = labels_meld >= 0
            flush = players.meld.flush
            if flush is not None:
                # Value sets are public facts. A flush has one label per
                # winning seat, even when that seat has four fixed groups.
                learned[..., 1] = False
                learned[..., 3:] = False
                either, pure, suit = event_forecast.flush_targets(codes)
                parts["forecast_flush_yaku"] = binary(
                    flush[..., 0],
                    either.float(),
                    (either >= 0) & (flush[..., 0] != -1e4),
                )
                parts["forecast_purity_yaku"] = binary(
                    flush[..., 1], pure.float(), (pure >= 0) & (flush[..., 1] != -1e4)
                )
                # A fixed numbered set already reveals the only possible suit.
                parts["forecast_suit_yaku"] = category(
                    flush[..., 2:],
                    suit.clamp_min(0),
                    (suit >= 0) & (flush[..., 2:] != -1e4).all(-1),
                )
            parts["forecast_meld_yaku"] = binary(
                players.meld.logits, labels_meld, learned
            )
            parts["forecast_pattern_yaku"] = category(
                players.meld.pattern, pattern.clamp_min(0), pattern >= 0
            )
            honors = players.meld.honors
            if flush is None:
                parts["forecast_honor_yaku"] = category(
                    honors, family.clamp_min(0), family >= 0
                )
            else:
                parts["forecast_honor_yaku"] = binary(
                    honors[..., 0],
                    (family > 0).float(),
                    (family >= 0) & (honors[..., 0].abs() != 1e4),
                )
                parts["forecast_honor_type_yaku"] = binary(
                    honors[..., 1],
                    (family == 2).float(),
                    (family > 0) & (honors[..., 1].abs() != 1e4),
                )
        parts["forecast_opponent_win"] = binary(
            raw_yaku[..., 0], results[..., 0], results[..., 0] >= 0
        )
        observed = results[..., 1:] >= 0
        if players.yaku_mask is not None:
            observed &= players.yaku_mask[..., 1:]
        if players.meld is not None and players.meld.flush is not None:
            observed[..., 1] &= ~players.meld.allowed[:, 1:, :, 1].any(-1)
            observed[..., 5:7] = False
        parts["forecast_opponent_yaku"] = yaku_loss(
            raw_yaku[..., 1:],
            results[..., 1:],
            observed,
            targets
            if torch.is_tensor(targets)
            else [
                (i, seat, k)
                for i, t in enumerate(targets)
                if t is not None
                for seat, k in (t if linked is not None else t.yaku_review)
            ],
        )
    return parts


def selected_tensor(pred, obs, actions):
    """Keep only pre-update probabilities for the chosen actions."""
    index = torch.arange(len(obs), device=actions.device), actions
    features = pred.features[index]
    if pred.calibration_mask is not None:
        features = torch.stack((features[:, WIN], pred.calibration_mask[index]), -1)
    packed = torch.cat(
        (features, pred.players.discards.flatten(1), pred.players.times.flatten(1)), -1
    )
    if pred.players.yaku_logits is not None:
        packed = torch.cat((packed, pred.players.outcomes().flatten(1)), -1)
    if pred.details is not None:
        d = pred.details
        # Log joint probabilities for scoring across all chosen decisions.
        # The corresponding losses on finish/offer remain conditional.
        packed = torch.cat(
            (
                packed,
                d.finish[index].sigmoid() * features[:, :1],
                *((d.deal_in[index].sigmoid(),) if d.deal_in is not None else ()),
                *(
                    (d.payments.pay[index].sigmoid(), d.payments.expected()[index])
                    if d.payments is not None
                    else ()
                ),
                d.offered[index].sigmoid()
                * (1 - features[:, TIME.stop - 1 : TIME.stop]),
                (d.released[index].sigmoid() * d.possible[:, None]).flatten(1),
            ),
            -1,
        )
    return packed


def selected(pred, obs, actions):
    packed = selected_tensor(pred, obs, actions)
    return {
        id(o): row
        for o, row in zip(obs, packed.cpu().numpy(), strict=True)
        if len(o.choices) > 1
    }


def calibrated_yaku(row):
    """Recover P(yaku | win) from the calibrated selected() diagnostic layout."""
    start = 2 + 3 * (FACES + 1 + len(TIMES))
    joint = row[start:].reshape(3, 1 + len(SINGLE_GOALS))
    return joint[:, 1:] / joint[:, :1].clip(min=1e-12)


def metrics(before, supervision, *, goals=GOALS, calibrated=False):
    """Score before learning. Exclude deterministic immediate waits from accuracy."""
    rows = [
        (p, supervision["forecast", key])
        for key, p in before.items()
        if ("forecast", key) in supervision
    ]
    if not rows:
        return {"forecast_samples": 0}
    values, labels = zip(*rows, strict=True)
    opponents = 3 * (FACES + 1 + len(TIMES))
    # WS logs only a calibrated discard probability and an eligibility bit.
    own = 2 if calibrated else GROSS + 1
    start = own + 3 * (FACES + 1)
    pred, thrown, times, public = np.split(
        np.stack(values), [own, start, own + opponents], axis=1
    )
    y = np.asarray([t.result for t in labels])
    won = y[:, WIN] == 1
    keep = pred[:, 1].astype(bool) if calibrated else np.ones(len(rows), dtype=bool)
    out = {"forecast_samples": len(rows), "forecast_win_samples": int(won[keep].sum())}
    if calibrated:
        out["forecast_calibration_samples"] = int(keep.sum())
    if keep.any():
        out.update(
            forecast_win_mean=float(pred[keep, WIN].mean()),
            forecast_win_rate=float(won[keep].mean()),
            forecast_win_brier=float(np.square(pred[keep, WIN] - won[keep]).mean()),
        )
    if not calibrated:
        if won.any():
            for k, name in ((HAN, "han"), (DRAWS, "draws"), (POINTS, "points")):
                out[f"forecast_{name}_mae"] = float(
                    np.abs(pred[won, k] - y[won, k]).mean()
                )
        for k, name in enumerate(goals, YAKU.start):
            hit = y[:, k] == 1
            out[f"forecast.{name}.hits"] = int(hit.sum())
            out[f"forecast.{name}.mean"] = float(pred[:, k].mean())
            out[f"forecast.{name}.brier"] = float(np.square(pred[:, k] - hit).mean())
    if public.shape[1] > 3 * (1 + len(goals)):
        public, finish_p, deal, offered, release = np.split(
            public,
            [
                3 * (1 + len(goals)),
                3 * (1 + len(goals)) + len(FINISH),
                -3 - 3 * FACES,
                -3 * FACES,
            ],
            axis=1,
        )
        finish_y = np.asarray([t.finish or (0,) * len(FINISH) for t in labels])
        # Six fields replace the old three "future deal-in" fields in WO.
        if deal.shape[1] == 6:
            chance, bill = np.split(deal, 2, axis=1)
            paid = np.asarray([t.payments or (-1,) * 3 for t in labels])
            keep = (paid >= 0).all(axis=1)
            if keep.any():
                actual = paid[keep].sum(-1)
                expected = bill[keep].sum(-1)
                out["forecast_payment_samples"] = int(keep.sum())
                out["forecast_payment_brier"] = float(
                    np.square(chance[keep] - (paid[keep] > 0)).mean()
                )
                out["forecast_payment_observed"] = float(actual.mean())
                out["forecast_payment_estimate"] = float(expected.mean())
                out["forecast_payment_mse"] = float(np.square(actual - expected).mean())
            deal = deal[:, :0]
        deal_y = np.asarray([t.deal_in for t in labels])
        offer_y = np.asarray([t.offered or (0, 0, 0) for t in labels])
        bits = np.asarray([t.released for t in labels])
        release_y = ((bits[..., None] >> np.arange(FACES)) & 1).reshape(len(bits), -1)
        for name, p, target in (
            *((("future_deal_in", deal, deal_y),) if deal.shape[1] else ()),
            ("future_offer", offered, offer_y),
            ("future_release", release, release_y),
            *((key, finish_p[:, i], finish_y[:, i]) for i, key in enumerate(FINISH)),
        ):
            prefix = "forecast." + name
            out[prefix + ".hits"] = int(target.sum())
            out[prefix + ".mean"] = float(p.mean())
            out[prefix + ".brier"] = float(np.square(p - target).mean())
    if public.size:
        prob = public.reshape(-1, 1 + len(goals))
        truth = np.asarray([t.opponent_results for t in labels])[
            ..., : prob.shape[-1]
        ].reshape(prob.shape)
        for k, name in enumerate(("win", *goals)):
            # Joint event evaluated on every decision and opponent, including
            # hands where a different seat won or no one won.
            prefix = f"forecast.opponent.{name}"
            hit = truth[:, k] == 1
            out[prefix + ".hits"] = int(hit.sum())
            out[prefix + ".mean"] = float(prob[:, k].mean())
            out[prefix + ".brier"] = float(np.square(prob[:, k] - hit).mean())

    def nll(p, target):
        return float(
            -np.log(np.maximum(p[np.arange(len(target)), target], 1e-12)).mean()
        )

    if not calibrated:
        when = np.array([t.when for t in labels])
        future = when > 0
        reached = future & (when != NEVER)
        out["forecast_future_samples"] = int(future.sum())
        out["forecast_ready_samples"] = int(reached.sum())
        if future.any():
            out["forecast_time_nll"] = nll(pred[future, TIME], when[future])
            out["forecast_ready_brier"] = float(
                np.square(pred[future, TIME.stop - 1] - (when[future] == NEVER)).mean()
            )
        if reached.any():
            delays = np.array([t.delay for t in labels])
            waits = np.array([t.waits for t in labels])
            out["forecast_delay_mae"] = float(
                np.abs(pred[reached, DELAY] - delays[reached]).mean()
            )
            top = pred[reached, WAIT].argmax(-1)
            out["forecast_wait_hit"] = float(waits[reached, top].mean())
    other = np.array([t.opponents for t in labels]).ravel()
    out["forecast_opponent_time_nll"] = nll(times.reshape(-1, len(TIMES)), other)
    targets = np.array([t.discards for t in labels]).ravel()
    thrown = thrown.reshape(-1, FACES + 1)
    out["forecast_discard_nll"] = nll(thrown, targets)
    actual = targets != FACES
    out["forecast_discard_samples"] = int(actual.sum())
    if actual.any():
        out["forecast_discard_hit"] = float(
            (thrown[actual, :FACES].argmax(-1) == targets[actual]).mean()
        )
    return out
