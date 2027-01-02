"""Pre-action concealed bonuses from public evidence, in observer seat order."""

import torch
from torch import nn
from torch.nn import functional as F

from . import score_forecast, wu_fast, wu_suits
from .response_decoder import token_faces
from .scoring import Scoring

BINS = 21  # four copies times up to five identical indicators
RED_CODES = (39, 48, 57)
DORA = tuple(Scoring.compute_dora_tile_type(4 * f) for f in range(34))
WIN_GROUPS = tuple(score_forecast.GROUPS.index((k,)) for k in (52, 54))
WIN_LIMITS = tuple(score_forecast.LIMITS[i] for i in WIN_GROUPS)
ACTOR = 7
MASK = -1e4


def target(board, view):
    """Same packing as wu_link::Truth. Low five bits count indicator bonuses."""
    faces = [DORA[int(t) // 4] for t in view.indicators]
    result = []
    for j in range(4):
        hand = board.players[(view.seat + j) % 4].hand
        bonus = sum(faces.count(int(t) // 4) for t in hand)
        red = (
            8
            if view.game_type & 2
            else sum(1 << i for i, t in enumerate((16, 52, 88)) if t in hand)
        )
        result.append(bonus | (red << 5))
    return tuple(result)


class DoraHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.bonus = nn.Linear(2 * width, BINS)
        self.red = nn.Linear(width, 1)
        with torch.no_grad():
            self.bonus.bias.copy_(-torch.arange(BINS))
            self.red.bias.fill_(-2)

    def forward(self, faces, summaries, dora, seen, events):
        # Share the count reader's tile queries, keeping a separate distribution.
        # Batched dot products avoid a full-size [batch,4,34,width] product.
        weights = dora.to(faces.dtype)[:, None, :].expand(-1, 4, -1)
        focus = torch.bmm(weights.reshape(-1, 1, 34), faces.flatten(0, 1)).reshape_as(
            summaries
        )
        bonus = self.bonus(torch.cat((summaries, focus), -1)).float()
        available = ((4 - 4 * seen) * dora).sum(-1)
        bins = torch.arange(BINS, device=faces.device)
        bonus = bonus.masked_fill(bins > available[:, None, None], MASK)
        red = self.red(faces[:, :, 4:27:9]).squeeze(-1).float()
        exposed = (
            token_faces(events).flatten(1)[..., None]
            == wu_fast.constant(events, RED_CODES)
        ).any(1)
        return torch.cat((bonus, red.masked_fill(exposed[:, None], MASK)), -1)


def labels(codes):
    x = codes.long()
    return x & 31, (x[..., None] >> wu_fast.constant(x, (5, 6, 7))) & 1


def red_valid(raw, codes):
    return ((codes >= 0) & (codes < 256)).all(1, keepdim=True) & (
        raw[:, 0, BINS:] != MASK
    )


def losses(raw, codes):
    bonus, reds = labels(codes)

    def mean(cost, valid):
        return (cost * valid).sum() / valid.sum().clamp_min(1)

    valid = codes >= 0
    d = F.cross_entropy(
        raw[..., :BINS].transpose(1, 2), bonus.masked_fill(~valid, 0), reduction="none"
    )
    # A single physical red five is held by at most one seat. Last class is unheld.
    owner = torch.where(reds.any(1), reds.argmax(1), 4)
    r = F.cross_entropy(F.pad(raw[..., BINS:], (0, 0, 0, 1)), owner, reduction="none")
    return {"hidden_dora": mean(d, valid), "red_owner": mean(r, red_valid(raw, codes))}


@torch.no_grad()
def estimates(raw):
    bonus = (
        raw[..., :BINS].float().softmax(-1) * wu_fast.constant(raw, range(BINS))
    ).sum(-1)
    red = F.pad(raw[..., BINS:].float(), (0, 0, 0, 1)).softmax(1)[:, :4]
    return bonus, red


@torch.no_grad()
def from_counts(count_logits, events):
    return from_expected(expected_counts(count_logits.float().softmax(-1)), events)


def expected_counts(prob):
    return (prob * wu_fast.constant(prob, range(5))).sum(-1)


def from_expected(counts, events):
    ids = wu_fast.constant(events, DORA, dtype=torch.long)[
        (events[..., 1].long() - 1) % 34
    ]
    weights = counts.new_zeros((len(events), 34)).scatter_add_(
        1, ids, (events[..., 0] == 2).float()
    )
    return (counts * weights[:, None]).sum(-1)


@torch.no_grad()
def winning(scores):
    x = wu_fast.columns(scores.contribution, *WIN_GROUPS).float().sigmoid()
    return x * wu_fast.constant(x, WIN_LIMITS)


@torch.no_grad()
def actor_inputs(raw, hand_ids, scores, suits):
    bonus, red = estimates(raw)
    # Only the policy knows its own blockers. Keep the public view of self.
    owned = (hand_ids[..., None] == wu_fast.constant(hand_ids, RED_CODES)).any(1)
    red = torch.cat((red[:, :1], red[:, 1:].masked_fill(owned[:, None], 0)), 1)
    if suits is not None:
        red = wu_suits.gather(red, suits.order, 2)
    win = wu_fast.columns(scores.contribution, *WIN_GROUPS).float().sigmoid()
    return torch.cat(
        (
            bonus[..., None] / (BINS - 1),
            red,
            red.sum(-1, keepdim=True) / 3,
            F.pad(win, (0, 0, 1, 0)),
        ),
        -1,
    )
