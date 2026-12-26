"""Action-conditioned payments to winners. Amounts are in points, not rank utility."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import score_forecast as sf

# Tsumo shares start below the cheapest ron. The high end covers stacked yakuman.
AMOUNTS = (100, 300, 500, 700, *sf.POINTS)
FEATURES = 3 * 2 + 2 + 3 * 3


def target(winners, seat, others):
    # Board records a separate transfer vector for each winner, including
    # honba and split liability. Old records with no ledger are unknown.
    return tuple(
        winners[i].get("payments", (-1,) * 4)[seat] if i in winners else 0
        for i in others
    )


@torch.no_grad()
def discard_risks(choices, estimates, quotes, wins, previews=None):
    """[B, action, rival, 4] legal ron probability, expected loss and two pao risks.

    Amounts use units of 8000 points. A forced pass on our own draw changes
    no visible state, so it can use the current predictor at the exact slot.
    For a meld we must use the post-call prediction, even for a forced cut.
    """
    batch = torch.arange(len(choices), device=choices.device)[:, None]
    discard = choices[..., 0] == 1
    slot = choices[..., 2]
    if previews is not None:
        forced = previews[..., 0].long()
        slot = torch.where(discard, slot, forced)
        discard = discard | (forced > 0)
    slot = (slot - 1).clamp_min(0)
    by_tile = estimates[batch, slot]
    # Costs already include readiness and conditional legal ron probability.
    immediate = by_tile[..., 12:15]
    pon_kan = by_tile[..., -9:].unflatten(-1, (3, 3))[..., 1:].sum(-1)
    # Stress scenarios only. P(win now) approximates the unknown P(win | call).
    # After completing the exposed sets the yakuman family itself is certain
    # on winning. Multiplying by another yaku probability would count it twice.
    pao = quotes[batch, slot] * (pon_kan * wins[:, None])[..., None]
    live = torch.stack((by_tile[..., 6:9], immediate), -1)
    risks = torch.cat((live, pao), -1)
    if previews is None:
        return risks.masked_fill(~discard[..., None, None], 0)
    return torch.where(
        discard[..., None, None], risks, previews[..., 1:].unflatten(-1, (3, 4))
    )


def exposures(choices, estimates, quotes, wins):
    """Historical payment inputs exclude the separate legal ron probability."""
    return discard_risks(choices, estimates, quotes, wins)[..., 1:]


class Payments(NamedTuple):
    pay: torch.Tensor
    amount: torch.Tensor
    exposure: torch.Tensor

    @torch.no_grad()
    def expected(self):
        values = self.amount.new_tensor(AMOUNTS, dtype=torch.float32)
        return self.pay.sigmoid() * (self.amount.softmax(-1) * values).sum(-1)

    @torch.no_grad()
    def features(self, gross):
        # Do not add exposures to the empirical bill. They describe
        # overlapping events and the two liability scenarios are alternatives.
        cost = self.expected() / 8000
        total = cost.sum(-1, keepdim=True)
        return torch.cat(
            (
                self.pay.sigmoid(),
                cost,
                total,
                gross[..., None] / 8000 - total,
                self.exposure.flatten(2),
            ),
            -1,
        )


class PaymentHead(nn.Module):
    """One shared readout for each rival, given our option and both forecasts."""

    def __init__(self, width):
        super().__init__()
        self.option = nn.Linear(width, 32)
        self.rival = nn.Linear(sf.FEATURES + 2, 32, bias=False)
        self.context = nn.Linear(5, 32, bias=False)
        self.read = nn.Linear(32, 1 + len(AMOUNTS))
        with torch.no_grad():
            self.read.bias[0] = -2
            self.read.bias[1:] = -torch.tensor(AMOUNTS) / 4000

    def forward(self, options, own, win, players, choices, estimates, quotes):
        wins = players.conditional()[..., 0]
        rival = torch.cat(
            (
                players.scores.features(),
                wins[..., None],
                players.scores.expected_points()[..., None] / 8000,
            ),
            -1,
        )
        risk = exposures(choices, estimates, quotes, wins)
        mine = torch.stack((win.detach().sigmoid(), own.expected_points() / 8000), -1)
        context = torch.cat((risk, mine.unsqueeze(2).expand(-1, -1, 3, -1)), -1)
        x = (
            self.option(options)[:, :, None]
            + self.rival(rival)[:, None]
            + self.context(context)
        )
        logits = self.read(F.gelu(x))
        return Payments(logits[..., 0], logits[..., 1:], risk)


def losses(pred, index, labels, known):
    pay, amount = pred.pay[index], pred.amount[index]
    y = pay.new_tensor([t.payments or (-1,) * 3 for t in labels], dtype=torch.float32)
    observed = known[:, None] & (y >= 0)
    paid = observed & (y > 0)
    classification = F.binary_cross_entropy_with_logits(
        pay, (y > 0).float(), reduction="none"
    )
    price = -(sf.point_distribution(y, AMOUNTS) * amount.log_softmax(-1)).sum(-1)
    return {
        "forecast_payment": classification.masked_fill(~observed, 0).sum()
        / observed.sum().clamp_min(1),
        "forecast_payment_amount": price.masked_fill(~paid, 0).sum()
        / paid.sum().clamp_min(1),
    }
