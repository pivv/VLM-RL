"""Cold-start diagnostics. Compare the same decisions as more public hands are revealed."""

import argparse
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_decisions import decisions
from experiments.mahjong_style_fit import (
    BATCH,
    Data,
    equal_players,
    fit_base,
    interval,
    train_head,
)
from experiments.mahjong_tenhou_archive import public_events
from vlm_rl.envs.mahjong.history import EMPTY, FEATURES, WINDOW, finish_hand

LENGTHS = (1, 4, 8, 16, 32, 64, 128)


def live_profiles(directory, test, fraction):
    """Forget everyone at each match start. Check row alignment before evaluation."""
    rng = Random(1222)
    rows, profiles = [], []
    with gzip.open(directory / "test.jsonl.gz", "rt") as f:
        for game, line in enumerate(f):
            if game == len(test.users):
                break
            record = json.loads(line)
            if not record["probe_only"] or not np.array_equal(
                record["users"], test.users[game]
            ):
                raise ValueError("unexpected profile source")
            past = EMPTY
            for events in record["rounds"]:
                start = len(profiles)
                for hands in past:
                    data = np.zeros((WINDOW, FEATURES), np.uint8)
                    if hands:
                        data[: len(hands)] = hands
                    profiles.append(data)
                for seat, rel, y in decisions(events, rng, fraction, labels_only=True):
                    other = (seat + (-2 if rel == 3 else 1)) % 4
                    rows.append(
                        (
                            game * 4 + seat,
                            game * 4 + other,
                            y,
                            start + seat,
                            start + other,
                            len(past[seat]),
                        )
                    )
                past = finish_hand(past, [m for _, m in public_events(events) if m])
    who, other, labels, idx, swap, counts = torch.tensor(rows).T
    if not (
        torch.equal(who, test.true)
        and torch.equal(other, test.other)
        and torch.equal(labels, test.y)
    ):
        raise ValueError("held-out decisions differ, check --test-fraction")
    return torch.from_numpy(np.stack(profiles)), idx, swap, counts.numpy()


@torch.no_grad()
def pooled(head, history, length):
    # Each match-seat needs one cached read, regardless of the number of decisions.
    if head.query is not None:
        raise ValueError("cache requires a context-independent reader")
    result = []
    for h in history.split(BATCH):
        x = h.new_zeros((len(h), head.window, h.size(-1)))
        x[:, :length] = h[:, :length]
        result.append(head(x, None))
    return torch.cat(result)


def score(test, mask, empty, actual, other):
    y = test.y.numpy()[mask]
    ids = test.ids[mask]
    base, p, rotate = (x[mask].astype(float) for x in (empty, actual, other))
    err = (p - y) ** 2
    result = dict(
        opportunities=len(y),
        people=len(np.unique(ids)),
        calls=int(y.sum()),
        base_auc=round(auc(y, base), 6),
        auc=round(auc(y, p), 6),
        base_brier=round(float(((base - y) ** 2).mean()), 7),
        brier=round(float(err.mean()), 7),
    )
    for key, ref in (("vs_empty", base), ("vs_rotate", rotate)):
        diff = (ref - y) ** 2 - err
        result[key] = dict(
            brier_reduction=round(float(diff.mean()), 7),
            person_ci=interval(diff, ids),
            equal_players=equal_players(diff, ids),
        )
    return result


def style_groups(test, fixed, estimates):
    """Fix the evaluation groups by past public calls, never by test labels."""
    # Feature 11 records the first open meld turn, or zero if none occurred.
    # Count each eligible seat once per match to set the two quartile cutoffs.
    rates = (test.history[:, :, 11] > 0).float().mean(-1).numpy()
    seats = test.true.numpy()
    low, high = np.quantile(rates[np.unique(seats[fixed])], [0.25, 0.75])
    freq = rates[seats]
    result = dict(low_max=float(low), high_min=float(high))
    for name, group in (("low", freq <= low), ("high", freq >= high)):
        mask = group & fixed
        result[name] = dict(
            offers=int(mask.sum()),
            people=len(np.unique(test.ids[mask])),
            actual=float(test.y.numpy()[mask].mean()),
            predicted={
                k: float(estimates[k][mask].mean())
                for k in ("empty", *LENGTHS, "offset_128", "rate_128")
            },
        )
    return result


def rate_control(train, test, length=128, *, online=None):
    """Diagnostic logistic offsets. Fit only to the training players' decisions."""

    def design(history):
        recent = history[:, :length]
        opened = recent[:, :, 11] > 0
        n = recent.any(-1).bool().sum(-1)
        rate = opened.sum(-1) / n.clamp_min(1)
        return torch.stack((torch.ones_like(rate), rate), -1).double()

    x = design(train.history)
    eligible = train.history[:, 127].any(-1).bool()[train.true]
    x = x[train.true[eligible]]
    y = train.y[eligible].double()
    logits = train.logits[eligible].double()
    profiles = design(test.history)
    outputs = {}
    for name, width in (("offset", 1), ("rate", 2)):
        # Logistic regression with the current-hand logit as a fixed offset.
        a = x[:, :width]
        coef = torch.zeros(width, dtype=a.dtype)
        for _ in range(10):
            p = (logits + a @ coef).sigmoid()
            hess = a.T @ ((p * (1 - p))[:, None] * a)
            coef -= torch.linalg.solve(hess, a.T @ (p - y))
        delta = profiles[:, :width] @ coef
        outputs[name] = (test.logits + delta[test.true]).sigmoid().numpy()
        outputs[name + "_rotate"] = (test.logits + delta[test.other]).sigmoid().numpy()
        if online is not None and name == "rate":
            outputs["online"] = design(online) @ coef
    return outputs


def run(directory, epochs=5, seeds=3, test_fraction=1.0):
    train = Data(directory / "fit.npz")
    test = Data(directory / "test.npz")
    if np.intersect1d(train.users, test.users).size:
        raise ValueError("person shared between fit and test")
    live, rows, others, counts = live_profiles(directory, test, test_fraction)
    has_full = test.history[:, 127].any(-1).bool()
    fixed = (has_full[test.true] & has_full[test.other]).numpy()
    estimates = {}
    for seed in range(1222, 1222 + seeds):
        fit_base(train, test, epochs, seed)
        # Match the calibration to the amount observed. A single open hand
        # out of one should not count as strongly as 128 out of 128.
        online_delta = torch.zeros(len(live), dtype=torch.float64)
        seen = live.any(-1).bool().sum(-1)
        for n in sorted(set(LENGTHS) | set(range(1, WINDOW + 1))):
            results = rate_control(train, test, n, online=live)
            use = seen == n
            online_delta[use] = results["online"][use]
            if n in LENGTHS:
                for name in ("rate", "rate_rotate", "offset"):
                    key = f"{name}_{n}"
                    estimates[key] = estimates.get(key, 0) + results[name] / seeds
        head = train_head(train, "pool128", epochs, seed, lengths=torch.tensor(LENGTHS))

        def record(k, delta):
            p = (test.logits + delta).sigmoid().numpy()
            estimates[k] = estimates.get(k, 0) + p / seeds

        record("empty", 0.0)
        for length in LENGTHS:
            change = pooled(head, test.history, length)
            record(length, change[test.true])
            record(-length, change[test.other])
        current = pooled(head, live, WINDOW)
        record("live", current[rows])
        record("swap", current[others])
        record("rate_live", online_delta[rows])
        record("rate_swap", online_delta[others])
    baseline = estimates["empty"]
    controlled = {
        n: score(test, fixed, baseline, estimates[n], estimates[-n]) for n in LENGTHS
    }
    rates = {
        n: score(
            test, fixed, baseline, estimates[f"rate_{n}"], estimates[f"rate_rotate_{n}"]
        )
        for n in LENGTHS
    }
    within, live_rates = {}, {}
    for start, end in ((0, 0), (1, 1), (2, 3), (4, 7), (8, WINDOW), (1, WINDOW)):
        mask = (counts >= start) & (counts <= end)
        if mask.any():
            within[f"{start}-{end}"] = score(
                test, mask, baseline, estimates["live"], estimates["swap"]
            )
            live_rates[f"{start}-{end}"] = score(
                test, mask, baseline, estimates["rate_live"], estimates["rate_swap"]
            )
    return dict(
        epochs=epochs,
        seeds=list(range(1222, 1222 + seeds)),
        test_fraction=test_fraction,
        controlled=controlled,
        frequency_curve=rates,
        frequency_within_match=live_rates,
        frequency_vs_offset=score(
            test,
            fixed,
            estimates["offset_128"],
            estimates["rate_128"],
            estimates["rate_rotate_128"],
        ),
        frequency_vs_pool=score(
            test,
            fixed,
            estimates[128],
            estimates["rate_128"],
            estimates["rate_rotate_128"],
        ),
        past_call_groups=style_groups(test, fixed, estimates),
        within_match=within,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--test-fraction", type=float, default=1.0)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
