"""Forecasts from the acting seat's view and delayed supervision for one hand."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import yaku_distance as yd
from .action_tokens import selected_tiles
from .constants import YAKUS
from .open_yaku import CALLS

GOALS = yd.YAKU + yd.ROUTES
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
    mixed, pure = "honitsu" in names, "chinitsu" in names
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


class RoundLabels:
    """Record every move, including forced discards. Only train on stored decisions."""

    def __init__(self):
        self.pending = []

    def record(self, obs, action, table, *, learn=True):
        view = table.observation
        choice = view.choices[action]
        train = learn and len(view.choices) > 1 and choice.kind not in RESOLVED
        discard = choice.tiles[0] // 4 if choice.kind in ("discard", "riichi") else None
        rows = obs.outcomes
        immediate = rows[rows[:, yd.PARENT] == action + 1, yd.IMMEDIATE :]
        waiting = tuple(np.flatnonzero(immediate.any(0)).tolist())
        # Privileged information is used only here, never in the observation.
        ready = tuple(table.board.check_player_is_tenpai(i) for i in range(4))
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

    def settle(self, winners, remaining, supervision):
        by_seat = {win["seat"]: win for win in winners}
        following = [FACES] * 4  # no more discard this hand
        first = [None] * 4
        for key, seat, start, discard, waiting, ready in reversed(self.pending):
            if discard is not None:
                following[seat] = discard
            if waiting:
                first[seat] = (start, waiting)
            if key is None:
                continue
            win = by_seat.get(seat)
            if win is None:
                result = (0,) + (-1,) * (YAKU.stop - 1)
            else:
                han = 13 if win["yakuman"] else min(win["han"], 13)
                result = (1, han, start - remaining, win["hand_points"], *goals(win))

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
            )
        self.pending.clear()


class Players(NamedTuple):
    discard_logits: torch.Tensor
    time_logits: torch.Tensor
    discards: torch.Tensor
    times: torch.Tensor


def time_distribution(now, future):
    return torch.cat((now, (1 - now) * future.softmax(-1)), -1)


def mask_time(logits, remaining):
    # After calling, the next discard can happen before another wall draw.
    lower = remaining.new_tensor([0, 5, 9, 17, 0])
    return logits.masked_fill(remaining[:, None, None] < lower, -torch.inf)


class PlayerForecast(nn.Module):
    """Shared across seats. Condition on the existing player/history encoder."""

    def __init__(self, width):
        super().__init__()
        self.discard = nn.Linear(width, FACES + 1)
        self.future = nn.Linear(width, NEVER)
        self.project = nn.Linear(FACES + 1 + len(TIMES), width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, memory, ready_logits, seen, remaining):
        others = memory[:, 1:]
        raw = self.discard(others)
        # Copies in our hand or already revealed cannot be discarded by another seat.
        unavailable = F.pad(seen >= 1, (0, 1), value=False)
        raw = raw.masked_fill(unavailable[:, None], -torch.inf)
        future = mask_time(self.future(others), remaining)
        p = raw.detach().softmax(-1)
        times = time_distribution(ready_logits.detach().sigmoid(), future.detach())
        evidence = self.project(torch.cat((p, times), -1))
        return memory + F.pad(evidence, (0, 0, 1, 0)), Players(raw, future, p, times)


class Prediction(NamedTuple):
    logits: torch.Tensor
    features: torch.Tensor
    possible: torch.Tensor
    active: torch.Tensor
    remaining: torch.Tensor
    players: Players


def evidence(rows, candidates):
    """Union over follow-ups. Unresolved calls cannot claim an immediate wait."""
    known = rows[..., yd.KNOWN : yd.KNOWN + 1]
    basic = rows[..., yd.POSSIBLE : yd.SHAPE]
    suits = rows[..., yd.WIDTH + 1 : yd.IMPROVING : 2].unflatten(
        -1, (3, len(yd.ROUTES))
    )
    immediate = rows[..., yd.IMMEDIATE :]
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


class HandForecast(nn.Module):
    """Read one action token per candidate, then write only to that same token."""

    def __init__(self, width):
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

    def forward(self, h, choices, outcomes, remaining, players):
        n = choices.size(1)
        # Riichi and ordinary discard of the same tile have different tokens.
        discard = (choices[..., 0] == 1) & (choices[..., 1] != 1)
        special = torch.arange(h.size(1) - n, h.size(1), device=h.device)
        ids = torch.where(discard, choices[..., 2], special)
        index = ids[..., None].expand(-1, -1, h.size(-1))
        raw = self.predict(h.gather(1, index))
        known, possible, immediate, ron = evidence(outcomes, n)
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
        points = 8000 * F.softplus(pred[..., POINTS, None])
        # This overlap is not a ron probability. Another player could win first.
        match = ron.to(p.dtype) @ players.discards[..., :FACES].transpose(1, 2)
        features = torch.cat(
            (
                win,
                1 + 12 * p[..., HAN : HAN + 1],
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
        update = self.project(features / self.scale)
        return h.scatter_add(1, index, update), Prediction(
            raw, features, possible, active, remaining, players
        )


class CriticForecast(nn.Module):
    """Estimate V(s) using a set of prospects available *before* sampling."""

    def __init__(self, width, riichi):
        super().__init__()
        self.riichi = riichi
        self.players = nn.Linear(FACES + 1 + len(TIMES), width, bias=False)
        # Per opponent: tenpai, wait, ron, points, expected loss, and call types.
        self.risk = nn.Linear(3 * (5 + len(CALLS)), width, bias=False)
        self.kind = nn.Embedding(riichi + 1, width, padding_idx=0)
        self.prospects = nn.Linear(GROSS + 1, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        # Preserve the original V and PPO advantages at initialization.
        for layer in (self.players, self.risk, self.read.out_proj):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.read.out_proj.bias)

    def condition(self, state, memory, players, risk):
        future = torch.cat((players.discards, players.times), -1).detach()
        memory = memory + F.pad(self.players(future), (0, 0, 1, 0))
        state = state + F.pad(
            self.risk(risk.detach()), (0, 0, 1, state.size(1) - risk.size(1) - 1)
        )
        return state, memory

    def forward(self, encoded, choices, features, scale):
        # Only critic embeddings link each prospective hand to its tile(s).
        # Include pass and immediate wins by type. No selected action or logits.
        kind = torch.where(choices[..., 1] == 1, self.riichi, choices[..., 0])
        hand = selected_tiles(encoded, choices[..., 2:6])
        options = self.norm(
            self.kind(kind) + hand + self.prospects(features.detach() / scale)
        )
        # The encoder already normalizes CLS. Duplicate copies and padding
        # have kind 0, and each live observation has at least one legal choice.
        query = encoded[:, :1]
        change = self.read(
            query, options, options, key_padding_mask=kind == 0, need_weights=False
        )[0]
        return (query + change).squeeze(1)


def losses(pred, actions, targets):
    """Only actual actions. Conditional estimates have separate denominators."""
    raw, _, possible, active, remaining, players = pred
    index = (
        torch.arange(len(actions), device=raw.device),
        torch.as_tensor(actions, device=raw.device),
    )
    chosen = raw[index]
    empty = Target((0,) * YAKU.stop, 0, 0, (0,) * FACES, (FACES,) * 3, (0,) * 3)
    labels = [t if t is not None else empty for t in targets]
    y = chosen.new_tensor([t.result for t in labels])
    when = torch.tensor([t.when for t in labels], device=raw.device)
    known = active[index] & torch.tensor(
        [t is not None for t in targets], device=raw.device
    )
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

    def category(logits, target, mask):
        return mean(
            F.cross_entropy(logits.movedim(-1, 1), target, reduction="none"), mask
        )

    other = torch.tensor([t.opponents for t in labels], device=raw.device)
    discard = torch.tensor([t.discards for t in labels], device=raw.device)
    waits = chosen.new_tensor([t.waits for t in labels])
    delays = chosen.new_tensor([t.delay for t in labels])
    return {
        "forecast_win": binary(chosen[:, WIN], y[:, WIN], known),
        "forecast_goal": binary(
            chosen[:, YAKU], y[:, YAKU], won[:, None] & possible[index]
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
        "forecast_opponent_time": category(
            players.time_logits, (other - 1).clamp_min(0), known[:, None] & (other > 0)
        ),
        "forecast_discard": category(
            players.discard_logits, discard, known[:, None].expand_as(other)
        ),
    }


def selected(pred, obs, actions):
    """Keep only pre-update probabilities for the chosen actions."""
    features = pred.features[torch.arange(len(obs), device=actions.device), actions]
    packed = torch.cat(
        (features, pred.players.discards.flatten(1), pred.players.times.flatten(1)), -1
    )
    return {
        id(o): row
        for o, row in zip(obs, packed.cpu().numpy(), strict=True)
        if len(o.choices) > 1
    }


def metrics(before, supervision):
    """Score before learning. Exclude deterministic immediate waits from accuracy."""
    rows = [
        (p, supervision["forecast", key])
        for key, p in before.items()
        if ("forecast", key) in supervision
    ]
    if not rows:
        return {"forecast_samples": 0}
    values, labels = zip(*rows, strict=True)
    pred, thrown, times = np.split(
        np.stack(values), [GROSS + 1, GROSS + 1 + 3 * (FACES + 1)], axis=1
    )
    y = np.asarray([t.result for t in labels])
    won = y[:, WIN] == 1
    out = {
        "forecast_samples": len(rows),
        "forecast_win_samples": int(won.sum()),
        "forecast_win_mean": float(pred[:, WIN].mean()),
        "forecast_win_rate": float(won.mean()),
        "forecast_win_brier": float(np.square(pred[:, WIN] - won).mean()),
    }
    if won.any():
        for k, name in ((HAN, "han"), (DRAWS, "draws"), (POINTS, "points")):
            out[f"forecast_{name}_mae"] = float(np.abs(pred[won, k] - y[won, k]).mean())
    for k, name in enumerate(GOALS, YAKU.start):
        hit = y[:, k] == 1
        out[f"forecast.{name}.hits"] = int(hit.sum())
        out[f"forecast.{name}.mean"] = float(pred[:, k].mean())
        out[f"forecast.{name}.brier"] = float(np.square(pred[:, k] - hit).mean())

    def nll(p, target):
        return float(
            -np.log(np.maximum(p[np.arange(len(target)), target], 1e-12)).mean()
        )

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
