"""Evaluation-only initial decisions under the standard simulator rules."""

import argparse
import csv
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import fmean

import torch

from vlm_rl.envs.blackjack import (
    DECLINE,
    DOUBLE,
    HIT,
    INSURE,
    NAMES,
    SPLIT,
    STAND,
    SURRENDER,
    RoundView,
    score,
)

from .codebook import CARDS, draw, stand_outcome
from .policy import WagerTransformer


@cache
def stand(total, up):
    if total > 21:
        return -1.0
    # All normal decisions follow a failed peek if one was required.
    return fmean(
        stand_outcome(total, *score((up, c)))[1]
        for c in CARDS
        if (up, c) not in ((1, 10), (10, 1))
    )


@cache
def hit(total, soft, up):
    def after(new, usable):
        if new >= 21:
            return stand(new, up)
        return max(stand(new, up), hit(new, usable, up))

    return fmean(after(*draw(total, soft, c)) for c in CARDS)


@cache
def nonsplit(a, b, up):
    total, soft = score((a, b))
    return {
        STAND: stand(total, up),
        HIT: hit(total, soft, up),
        DOUBLE: 2 * fmean(stand(draw(total, soft, c)[0], up) for c in CARDS),
    }


@cache
def pending(card, up, hands, remaining_splits):
    """EV of all pending same-rank hands, sharing the four-hand cap.

    Linearity of net profit allows summing expectations against one dealer.
    A resplit consumes one slot and replaces this hand by two pending hands.
    """
    if not hands:
        return 0.0
    rest = pending(card, up, hands - 1, remaining_splits)

    def after(c):
        total, _ = score((card, c))
        if card == 1 or total == 21:
            return stand(total, up) + rest
        finish = max(nonsplit(card, c, up).values()) + rest
        if card == c and remaining_splits:
            return max(finish, pending(card, up, hands + 1, remaining_splits - 1))
        return finish

    return fmean(after(c) for c in CARDS)


def initial_values(a, b, up):
    if score((a, b))[0] == 21:
        raise ValueError("natural is automatically settled")
    values = {**nonsplit(a, b, up), SURRENDER: -0.5}
    if a == b:
        values[SPLIT] = pending(a, up, 2, 2)
    return values


def cases():
    for a, b in combinations_with_replacement(range(1, 11), 2):
        # Insurance is evaluated by incremental profit relative to declining.
        yield (
            RoundView(1, ((a, b),), (1,), 0, False, (INSURE, DECLINE)),
            {INSURE: (4 - 9 * 0.5) / 13, DECLINE: 0.0},
        )
        if score((a, b))[0] == 21:
            continue
        for up in range(1, 11):
            values = initial_values(a, b, up)
            yield (
                RoundView(up, ((a, b),), (1,), 0, False, tuple(sorted(values))),
                values,
            )


@torch.no_grad()
def compare(policy, output):
    states = list(cases())
    logits, _ = policy(policy._inputs([obs for obs, _ in states]))
    probs = logits.softmax(-1).tolist()
    counts, correct = Counter(), Counter()
    rows = []
    for (obs, values), p in zip(states, probs, strict=True):
        best = max(values, key=values.get)
        chosen = max(values, key=p.__getitem__)
        counts[NAMES[best]] += 1
        correct[NAMES[best]] += int(values[chosen] >= values[best] - 1e-10)
        rows.append(
            {
                "card1": obs.hands[0][0],
                "card2": obs.hands[0][1],
                "up": obs.upcard,
                "phase": "insurance" if INSURE in values else "play",
                "optimal": NAMES[best],
                "policy": NAMES[chosen],
                **{f"ev_{name}": values.get(i) for i, name in enumerate(NAMES)},
                **{f"p_{name}": p[i] for i, name in enumerate(NAMES)},
            }
        )
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {name: (correct[name], count) for name, count in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--output", default="runs/initial_actions.csv")
    args = parser.parse_args()
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if data.get("rules") != "standard":
        parser.error("expected a standard blackjack checkpoint")
    policy = WagerTransformer(causal=data["architecture"] == "causal")
    policy.load_state_dict(data["state"])
    print(compare(policy.eval(), args.output))
