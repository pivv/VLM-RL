"""Training labels for open hands. No future draws or opponent hands are inspected."""

from copy import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calls import chi_forbidden
from .constants import AKADORAS
from .hands import waits

CALLS = ("chi", "pon", "daiminkan")
CALL_FEATURES = 5


def public_features(obs, choice):
    """Structural readiness, then four public features of the proposed meld.

    Only inspect the local seat view. The scorer's yaku verdict is not an input.
    """
    ready = False
    for hand in after_call(obs, choice):
        counts = [0] * 34
        for tile in hand:
            counts[tile // 4] += 1
        if waits(counts, multiple_return=False):
            ready = True
            break
    face = choice.tiles[0] // 4
    return (
        ready,
        face == 27 + (obs.seat - obs.dealer) % 4,
        face == 27 + obs.round_index // 4,
        face >= 31,
        all(t // 4 < 27 and t // 4 % 9 not in (0, 8) for t in choice.tiles),
    )


def after_call(player, choice, *, split_red=False):
    """Return possible concealed hands immediately after completing this call."""
    remaining = [t for t in player.hand if t not in choice.tiles]
    if choice.kind == "daiminkan":
        # Before the replacement draw. Never reveal the rinshan tile.
        yield remaining
        return
    called = next(i for i, t in enumerate(choice.tiles) if t not in player.hand)
    base = choice.tiles[called] // 4
    forbidden = chi_forbidden(base, called) if choice.kind == "chi" else (base,)
    seen = set()
    for tile in remaining:
        key = (tile // 4, split_red and tile in AKADORAS)
        if tile // 4 not in forbidden and key not in seen:
            seen.add(key)
            yield [t for t in remaining if t != tile]


def _judge(board, seat, hands, visible):
    """Does any legal continuation reach tenpai with an unseen regular yaku draw?

    A hand still far from tenpai, or with exhausted waits only, gives no
    negative yaku label. A normal tsumo can qualify even when ron cannot.
    """
    player = board.players[seat]
    ready, has_yaku = 0, -1
    for hand in hands:
        counts = [0] * 34
        for tile in hand:
            counts[tile // 4] += 1
        for face in waits(counts):
            ready = 1
            tile = next(
                (t for t in range(4 * face, 4 * face + 4) if t not in visible), None
            )
            if tile is None:
                continue
            player.hand = hand + [tile]
            if board.compute_best_agari(seat, tile, "tsumo")[0] > 0:
                return 1, 1
            has_yaku = 0
    return ready, has_yaku


def targets(board, obs, encoded):
    """One [ready, yaku given ready] target per distinct legal call or open discard."""
    seat = obs.seat
    thrown = obs.choices[0].kind == "discard"
    if thrown:
        if board.check_player_is_menzen(seat):
            return None
    elif obs.choices[1].kind not in CALLS:
        return None
    visible = set(obs.hand) | set(obs.indicators)
    for move in obs.history:
        visible.update(move.tiles)
    original = board.players[seat]
    proxy = copy(board)
    proxy.players = list(board.players)
    proxy.remain_tile_num = 1  # exclude last-tile yaku
    proxy.uradoras = []
    out = np.full((len(obs.choices), 2), -1, dtype=np.int8)
    for i, c in enumerate(obs.choices):
        if c.kind == "pass" or not encoded.choices[i, 0]:
            continue
        if (
            thrown
            and encoded.shape is not None
            and not encoded.shape[obs.hand.index(c.tiles[0]), 2]
        ):
            out[i, 0] = 0
            continue
        p = proxy.players[seat] = copy(original)
        p.is_first = p.is_reached = p.is_double_reached = p.is_ippatsu = False
        if thrown:
            hands = [[t for t in obs.hand if t != c.tiles[0]]]
        else:
            key = c.kind + "s"
            setattr(p, key, [*getattr(original, key), list(c.tiles)])
            hands = after_call(original, c)
        out[i] = _judge(proxy, seat, hands, visible)
    return out


def losses(
    logits, labels, *, weights=None, future_weights=None, linked=None, actions=None
):
    if linked is not None:
        y = logits.new_full(logits.shape, -1)
        y[torch.arange(len(logits), device=logits.device), actions] = linked[
            :, 820:823
        ].to(y.dtype)
    else:
        y = np.full(tuple(logits.shape), -1, dtype=np.int8)
        for i, row in enumerate(labels):
            if row is not None:
                y[i, : len(row), : row.shape[1]] = row
        y = logits.new_tensor(y)
    mask = y >= 0
    if weights is not None:
        mask = mask * logits.new_tensor(weights)[:, None, None]
    if future_weights is not None and logits.size(-1) == 3:
        # The first two tasks check the position. Only the last depends on
        # what the policy actually does for the rest of the hand.
        mask = mask.to(logits.dtype)
        mask[..., 2] = (y[..., 2] >= 0) * logits.new_tensor(future_weights)[:, None]
    cost = F.binary_cross_entropy_with_logits(logits, y.clamp_min(0), reduction="none")
    mass = mask.sum((0, 1))
    value = (cost * mask).sum((0, 1)) / torch.where(mass > 0, mass, 1)
    result = {"open_ready": value[0], "open_yaku": value[1]}
    if logits.size(-1) == 3:
        result["open_later"] = value[2]
    return result


class LaterYaku:
    """Link executed calls to a later yaku wait or win within one seat and hand."""

    def __init__(self):
        self.pending = []

    def observe(self, choice, index, labels):
        if choice.kind in CALLS and labels[index, 1] != 1:
            # Supervise only executed calls lacking an immediate confirmed yaku.
            # The remaining calls and all unchosen actions keep the -1 mask.
            labels[index, 2] = 0
            self.pending.append((labels, index))
        elif choice.kind == "discard" and labels[index, 1] == 1:
            self.success()

    def success(self):
        for labels, idx in self.pending:
            labels[idx, 2] = 1
        self.pending.clear()


class OpenHandHeads(nn.Module):
    def __init__(self, width, structured=False):
        super().__init__()
        self.structured = structured
        # Keep the structural bit out of the learned readiness prediction.
        extra = CALL_FEATURES - 1 if structured else 0
        self.predict = nn.Sequential(
            nn.Linear(width * 2 + extra, width),
            nn.GELU(),
            nn.Linear(width, 2 + int(structured)),
        )
        self.bias = nn.Linear(2 + int(structured), 2, bias=False)
        nn.init.zeros_(self.bias.weight)

    def forward(self, features, choices):
        if self.structured:
            features = torch.cat((features, choices[..., 7:].to(features.dtype)), -1)
        logits = self.predict(features)
        if self.bias is None:
            return logits, None
        return logits, self.bias(self.evidence(logits, choices))

    def evidence(self, logits, choices):
        """Detached call prospects for independently learned score adjustments."""
        ready, yaku, *later = logits.detach().sigmoid().unbind(-1)
        if self.structured:
            call = (choices[..., 0] >= 3) & (choices[..., 0] <= 5)
            ready = torch.where(call, choices[..., 6].to(ready.dtype), ready)
            later = [later[0] * call * (1 - ready * yaku)]
        return torch.stack((ready, ready * yaku, *later), -1)
