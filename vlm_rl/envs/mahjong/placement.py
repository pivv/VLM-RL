"""Public win quotes and a per-action distribution over the four final ranks."""

import numpy as np
import torch
from torch import nn

from .board import MahjongBoard

# Tenhou-style placement utility relative to 25,000, excluding raw score delta.
# This is a training objective. The engine always settles the actual match.
BONUS = (35000, 5000, -15000, -25000)
SCALE = 50000
CURRENT, AFTER, CHANGE, RECEIVED, ENDS, URA, MULTI, EXACT, QUOTED = range(9)
WIDTH = QUOTED + 1
FEATURES = WIDTH + 6  # quote, four probabilities, mean and variance
# A shared Actor now receives this loss too. Scale the existing auxiliary
# coefficient, leaving the unscaled NLL available for comparisons.
ACTOR_LOSS_FACTOR = 0.1


def index(scores, seat, initial_dealer=0):
    """Zero-based rank with initial dealer order breaking ties."""
    return sorted(range(4), key=lambda s: (-scores[s], (s - initial_dealer) % 4)).index(
        seat
    )


def quotes(obs, utility=BONUS):
    """[legal offers, WIDTH] from the acting seat. Zero rows mean no win quote."""
    rows = np.zeros((len(obs.choices), WIDTH), dtype=np.float32)
    win = obs.win
    if win is None or not win.payments:
        return rows
    initial = (obs.dealer - obs.round_index) % 4
    current = index(obs.scores, obs.seat, initial)
    after = index(
        [s + d for s, d in zip(obs.scores, win.payments, strict=True)],
        obs.seat,
        initial,
    )
    for j, choice in enumerate(obs.choices):
        if choice.kind not in ("ron", "tsumo"):
            continue
        # Another ron can change payments and the end condition. Do not read
        # pending engine offers. A prior public discard proves own-discard furiten.
        multi = choice.kind == "ron" and any(
            all(t // 4 != choice.tiles[0] // 4 for t in p.discards)
            for k, p in enumerate(obs.seats)
            if k not in (obs.seat, win.source)
        )
        exact = win.ends and not multi and not win.ura_possible
        rows[j] = (
            current + 1,
            after + 1,
            current - after,
            win.payments[obs.seat] / 80,
            win.ends,
            win.ura_possible,
            multi,
            exact,
            utility[after] / SCALE if win.ends else 0,
        )
    return rows


class RankForecast(nn.Module):
    """One shared per-option projection for final and optionally hand-end ranks."""

    def __init__(
        self, width, utility=BONUS, *, hand_end=False, actor=False, all_seats=False
    ):
        super().__init__()
        self.actor = actor
        self.predict = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()
        )
        if all_seats and not (actor and hand_end):
            raise ValueError("four-seat ranks require the dual Actor head")
        self.readout = nn.Linear(
            width if actor else width + WIDTH, 32 if all_seats else 8 if hand_end else 4
        )
        self.register_buffer(
            "utility", torch.tensor(utility, dtype=torch.float32) / SCALE
        )

    def forward(self, tokens, quote, valid):
        q = quote.to(tokens.dtype)
        hidden = self.predict(tokens)
        logits = self.readout(hidden if self.actor else torch.cat((hidden, q), dim=-1))
        # Separate gradients from the PPO and critic readouts. Exact terminal
        # decisions have a point mass. Zero variance is never a missing value.
        known = q[..., EXACT].bool()
        rank = (q[..., AFTER].long() - 1).clamp_min(0)
        exact = (rank[..., None] == torch.arange(4, device=rank.device)).to(
            tokens.dtype
        )
        # Keep the quote and the two own-rank distributions at legacy offsets.
        # A known own win does not determine the order of all rivals.
        scores = logits[..., :8].detach().unflatten(-1, (-1, 4)).softmax(-1)
        probs = torch.where(known[..., None, None], exact[..., None, :], scores)
        prob = probs[..., 0, :]
        mean = (prob * self.utility).sum(-1, keepdim=True)
        var = (prob * (self.utility - mean).square()).sum(-1, keepdim=True)
        features = torch.cat((q, prob, mean, var), dim=-1)
        if logits.size(-1) >= 8:
            # Keep the archived final-rank probabilities and moments at their old offsets.
            features = torch.cat((features, probs[..., 1, :]), -1)
        return logits, features.masked_fill(~valid[..., None], 0)


def trial_code(scores, seat, initial, terminal, all_seats):
    """One int16 per wall. Retain the legacy low two rank bits and terminal bit."""
    code = index(scores, seat, initial) + 4 * terminal
    if all_seats:
        for j in (1, 2, 3):
            code |= index(scores, (seat + j) % 4, initial) << (2 * j + 1)
    return code


def rank_loss(logits, chosen, targets, alternatives=None, *, final=False):
    """NLL per seat, or a scalar for a legacy own-seat head.

    Each real decision contributes once. Split its weight equally between
    the played action and the mean of valid alternative trials when present.
    No outcome of an unfinished match stands in for its final placement.
    """
    single = logits.ndim == 3
    if single:
        logits, targets = logits.unsqueeze(2), targets[:, None]
    actions, labels = chosen[:, None], targets[:, None]
    if alternatives is not None:
        options, code = alternatives.long().unbind(-1)
        valid = (code >= 0) & (options >= 0) & (options != actions)
        if final:
            valid &= (code & 4) != 0
        actions = torch.cat((actions, options.clamp_min(0)), 1)
        trial = (code & 3).masked_fill(~valid, -1).unsqueeze(-1)
        if not single:
            # Three different ranks cannot all be zero. Codes 0..7 are
            # historical trials with no rival information.
            other = torch.stack([code >> n for n in (3, 5, 7)], -1) & 3
            other = other.masked_fill(~(valid & (code >= 8))[..., None], -1)
            trial = torch.cat((trial, other), -1)
        labels = torch.cat((labels, trial), 1)
    valid = labels >= 0
    batch = torch.arange(len(logits), device=logits.device)[:, None]
    scores = logits[batch, actions].float()
    loss = (
        nn.functional.cross_entropy(
            scores.reshape(-1, 4), labels.flatten().clamp_min(0), reduction="none"
        ).view_as(labels)
        * valid
    )
    count = valid[:, 1:].sum(1)
    alt = loss[:, 1:].sum(1) / count.clamp_min(1)
    per_step = (loss[:, 0] + alt) / (valid[:, 0].long() + (count > 0)).clamp_min(1)
    nll = per_step.sum(0) / valid.any(1).sum(0).clamp_min(1)
    return nll[0] if single else nll


def dual_loss(estimates, selected, ranks, hand_ranks, trials, linked, supervision, obs):
    """Keep the old own-seat metrics comparable and cap the combined weight."""
    from . import wu_link

    rivals = estimates.rival_rank_logits
    losses = []
    metrics = {}
    for i, (name, scores, own, columns) in enumerate(
        (
            ("final", estimates.rank_logits, ranks, wu_link.RIVAL_FINAL),
            ("hand", estimates.hand_rank_logits, hand_ranks, wu_link.RIVAL_HAND),
        )
    ):
        if rivals is not None:
            targets = (
                linked[:, columns].long()
                if linked is not None
                else torch.tensor(
                    [supervision.get(("rival_" + name, id(o)), (-1,) * 3) for o in obs],
                    device=scores.device,
                )
            )
            own = torch.cat((own[:, None], targets), 1)
            scores = torch.cat((scores.unsqueeze(2), rivals[..., i, :]), 2)
        nll = rank_loss(scores, selected, own, trials, final=i == 0).view(-1)
        metrics[name + "_rank_nll"] = nll[0]
        if rivals is None:
            losses.append(nll[0])
        else:
            other = nll[1:].mean()
            metrics["rival_" + name + "_rank_nll"] = other
            for seat in (1, 2, 3):
                metrics[f"seat{seat}_{name}_rank_nll"] = nll[seat]
            losses.append((nll[0] + other) * 0.5)
    return (losses[0] + losses[1]) * 0.5, metrics


def defense_ladder():
    """Minimum gross win at a scoring tier for each required swing in hundreds.

    Index by dealer (0 = us, 1 = winner, 2 = neither), ron/tsumo and gap.
    Used only at model construction. A four-player deal starts with 100,000
    points and a tie can require one extra unit. No hidden tiles are consulted.
    """
    board = MahjongBoard()
    bases = sorted(
        {
            board.compute_basic_score(han, fu)[0]
            for han in (1, 2, 3, 4, 5, 6, 8, 11, 13, 26, 39)
            for fu in range(30 if han == 1 else 20, 111, 10)
        }
    )
    # 25 fu starts at two han and gives the same base as 50 fu one han lower.
    tiers = np.empty((3, 2, 1002), dtype=np.float32)
    for dealer in range(3):
        board.oya = dealer
        for source in (0, 1):  # seat 1 wins, from us or by self-draw
            delta = np.stack([board.compute_score(1, source, b, False) for b in bases])
            swing = delta[:, 1] - delta[:, 0]
            tiers[dealer, source] = delta[
                np.searchsorted(swing, np.arange(tiers.shape[-1])), 1
            ]
    return torch.from_numpy(tiers)


def overtake_thresholds(state, defense=None):
    """[B, 3, 4 or 6] clockwise rivals, expressed in 8,000-point units.

    Remaining gap (ties included), direct ron, third-party ron and gross
    tsumo before deposits/honba. Ordinary single winner without liability.
    T appends rival's direct ron and tsumo at the first sufficient scoring
    tier, zero if already ahead. Neither direction predicts an actual hand.
    """
    scores = (250 * state[:, :4]).round()
    dealer = state[:, 8:12].argmax(-1, keepdim=True)
    initial_order = ((12 * state[:, 16:17]).round() - dealer) % 4
    other = torch.arange(1, 4, device=state.device)
    loses_tie = initial_order > ((initial_order + other) % 4)
    gap = (scores[:, 1:] - scores[:, :1] + loses_tie).clamp_min(0)
    honba = (5 * state[:, 17:18]).round()
    sticks = (4 * state[:, 18:19]).round() * 10
    direct = ((gap - sticks) / 2).ceil() - 3 * honba
    side = gap - sticks - 3 * honba
    need = (gap - sticks - 4 * honba).clamp_min(0)
    # When a child wins, the dealer's rounded share is either 2x or
    # 2x-1 for a child share x (hundreds). Minimize gross payment over both.
    divisor = 5 + (other == dealer).float()
    child = torch.minimum(
        4 * (need / divisor).ceil(), 4 * ((need + divisor - 4) / divisor).ceil() - 1
    )
    total = torch.where(dealer == 0, 3 * (need / 4).ceil(), child)
    targets = torch.stack((gap, direct, side, total), -1).clamp_min(0)
    if defense is not None:
        # A rival loses the tie exactly when we win it. Ron moves 300 per
        # honba twice across the gap. Tsumo moves 300 in and 100 out.
        reverse = scores[:, :1] - scores[:, 1:] + (~loses_tie)
        required = (
            torch.stack(
                (reverse - sticks - 6 * honba, reverse - sticks - 4 * honba), -1
            )
            .long()
            .clamp(0, defense.size(-1) - 1)
        )
        role = torch.where(dealer == 0, 0, torch.where(dealer == other, 1, 2))
        amounts = defense[
            role[..., None], torch.arange(2, device=state.device), required
        ]
        targets = torch.cat((targets, amounts * (reverse > 0).unsqueeze(-1)), -1)
    return targets / 80


# Per win method: probability of ending given a win, placement change now,
# terminal placement contribution and net receipt. Only a declaration has a delta.
RIICHI_DELTA = 8


def riichi_deltas(obs, choices, outcomes, utility):
    """Compare riichi and dama for the SAME physical discard.

    Hypothetical single wins with visible dora only. Weight by unseen copies,
    averaging ron over three payers. This is not a win forecast. Each win
    recovers our own newly paid riichi stick, so only prior deposits are added.
    """
    from . import yaku_distance as yd

    out = np.zeros((len(choices), RIICHI_DELTA), dtype=np.float32)
    declares = np.flatnonzero(choices[:, 1] == 1)
    if not len(declares):
        return out
    board = MahjongBoard(obs.game_type, rules=obs.rules)
    seat, dealer = obs.seat, obs.dealer
    initial = (dealer - obs.round_index) % 4
    current = utility[index(obs.scores, seat, initial)]
    next_round = obs.round_index + int(seat != dealer)
    next_honba = obs.honba + 1 if seat == dealer else 0
    cache = {}

    def settlement(mode, gross):
        key = mode, gross
        if key not in cache:
            sums = np.zeros(4, dtype=np.float32)
            payers = [i for i in range(4) if i != seat] if mode == yd.RON else [seat]
            for payer in payers:
                scores = np.array(obs.scores)
                if mode == yd.RON:
                    scores[payer] -= gross + 3 * obs.honba
                else:
                    # Child tsumo totals are 4*k or 4*k-1 after rounding.
                    share = gross // 3 if seat == dealer else (gross + 3) // 4
                    scores -= share + obs.honba
                    if seat != dealer:
                        scores[dealer] -= gross - 3 * share
                received = gross + 3 * obs.honba + 10 * obs.sticks
                scores[seat] = obs.scores[seat] + received
                ends = board.ends_after_win(scores, next_round, next_honba, dealer)
                after = utility[index(scores, seat, initial)]
                sums += (
                    ends,
                    (after - current) / SCALE,
                    after / SCALE if ends else 0,
                    received / 80,
                )
            cache[key] = sums / len(payers)
        return cache[key]

    def project(action):
        sums = np.zeros((2, 4), dtype=np.float32)
        weights = np.zeros((2, 1), dtype=np.float32)
        for row in outcomes[outcomes[:, yd.PARENT] == action + 1]:
            mode = row[yd.MODE]
            if mode not in (yd.RON, yd.TSUMO):
                continue
            i = int(mode == yd.TSUMO)
            n = int(row[yd.UNSEEN])
            sums[i] += n * settlement(mode, int(row[yd.POINTS]))
            weights[i] += n
        return (sums / np.maximum(weights, 1)).ravel()

    dama = {choices[i, 2]: i for i in np.flatnonzero(choices[:, 1] == -1)}
    for i in declares:
        out[i] = project(i) - project(dama[choices[i, 2]])
    return out
