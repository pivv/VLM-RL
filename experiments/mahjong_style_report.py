"""History audit: training rates, swapped profiles, downstream call transfer and anonymous clusters."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_fit import Data, fit_base
from experiments.mahjong_style_pretrain import Matches, select_games
from experiments.mahjong_style_prior import groups
from experiments.mahjong_style_targets import FACE_START, INDEX, TASKS

REPORT = (
    "open",
    "accept",
    "chi",
    "pon",
    "daiminkan",
    "riichi",
    "push",
    "early_open",
    "later_open",
    "dama",
    "ever_ready",
    "ready_0",
    "ready_3",
    "win",
    "ron",
    "tsumo",
    "deal_in",
    "win_8000",
    "flush_win",
    "wait_ryanmen",
    "wait_tanki",
    "wait_full_suji",
    "yaku_22_chiitoitsu",
)
PROFILE = (
    "open",
    "accept",
    "riichi",
    "chi",
    "pon",
    "push",
    "early_open",
    "ever_ready",
    "win",
    "deal_in",
    "win_8000",
    "flush_win",
    "dama",
)


def swap(p):
    return np.roll(p.reshape(-1, 4, *p.shape[1:]), -1, axis=1).reshape(p.shape)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def brier_sum(y, n, p):
    return p * p * n + (1 - 2 * p) * y


def paired(gain, n, ids):
    """Paired bootstrap resampling whole players and their opportunity counts."""
    _, inverse = np.unique(ids, return_inverse=True)
    hits = np.bincount(inverse, weights=gain)
    trials = np.bincount(inverse, weights=n)
    keep = trials > 0
    hits, trials = hits[keep], trials[keep]
    if len(trials) < 2:
        return None
    rng = np.random.default_rng(1222)
    ix = rng.integers(len(trials), size=(2000, len(trials)))
    values = hits[ix].sum(1) / trials[ix].sum(1)
    return {
        "brier_gain": float(hits.sum() / trials.sum()),
        "ci": np.quantile(values, [0.025, 0.975]).tolist(),
        "equal_player_gain": float((hits / trials).mean()),
    }


def measure(test, base, prob):
    y, n = test.counts.numpy().astype(float).transpose(1, 0, 2)
    actual = brier_sum(y, n, prob)
    other = brier_sum(y, n, swap(prob))
    prior = brier_sum(y, n, base)
    table = {}
    for i, key in enumerate(TASKS):
        mass = n[:, i].sum()
        if not mass:
            continue
        d = {
            "events": int(y[:, i].sum()),
            "trials": int(mass),
            "baseline": prior[:, i].sum() / mass,
            "correct": actual[:, i].sum() / mass,
            "swap": other[:, i].sum() / mass,
        }
        if key in REPORT:
            for name, ref in (("vs_base", prior), ("vs_swap", other)):
                d[name] = paired(ref[:, i] - actual[:, i], n[:, i], test.ids)
        table[key] = d
    for i in range(FACE_START, len(TASKS), 34):
        s = slice(i, i + 34)
        mass = n[:, s].sum()
        table[TASKS[i][:-2] + "_all"] = {
            k: float(m[:, s].sum() / mass)
            for k, m in (("baseline", prior), ("correct", actual), ("swap", other))
        }
    return table


def nearest(z, c):
    return ((z[:, None] - c) ** 2).sum(2).argmin(1)


def cluster(x, k):
    """Euclidean k-means. Fit exclusively on one prior per training player."""
    best = np.inf
    rng = np.random.default_rng(1222)
    centers = None
    for _ in range(20):
        c = x[rng.choice(len(x), k, replace=False)]
        for _ in range(60):
            part = nearest(x, c)
            if len(np.unique(part)) != k:
                break
            updated = np.stack([x[part == j].mean(0) for j in range(k)])
            if np.array_equal(updated, c):
                cost = ((x - c[part]) ** 2).sum()
                if cost < best:
                    best, centers = cost, c
                break
            c = updated
    if centers is None:
        raise ValueError("degenerate history vectors")
    return centers


def adjusted_rand(a, b):
    _, left = np.unique(a, return_inverse=True)
    _, right = np.unique(b, return_inverse=True)
    cols = right.max() + 1
    grid = np.bincount(left * cols + right, minlength=(left.max() + 1) * cols).reshape(
        -1, cols
    )

    def pairs(x):
        return (x * (x - 1)).sum() / 2

    x, y = pairs(grid.sum(0)), pairs(grid.sum(1))
    expected = x * y / (len(a) * (len(a) - 1) / 2)
    denom = (x + y) / 2 - expected
    return (pairs(grid) - expected) / denom if denom else 1.0


def profiles(test, vectors, k):
    # Freeze the first available test profile *before* seeing the person's next match.
    _, first, rev = np.unique(test.ids, return_index=True, return_inverse=True)
    active = vectors[0]["lengths"][first] > 0
    refs = []
    samples = []
    parts = []
    for v in vectors:
        raw = v["reference"].astype(float)
        avg = raw.mean(0)
        sd = raw.std(0).clip(min=1e-6)
        ref = (raw - avg) / sd
        sample = (v["z64"][first] - avg) / sd
        refs.append(ref)
        samples.append(sample)
        parts.append(nearest(sample[active], cluster(ref, k)))
    x = np.concatenate(refs, 1)
    q = np.concatenate(samples, 1)
    centers = cluster(x, k)
    train_part = nearest(x, centers)
    part = nearest(q, centers)
    pred = np.mean([v["reference"] @ v["weight"][INDEX["open"]] for v in vectors], 0)
    ordered = np.argsort([pred[train_part == i].mean() for i in range(k)])
    y, n = test.counts.numpy().astype(float).transpose(1, 0, 2)
    rows = []
    for i in ordered:
        chosen = (part == i) & active
        mask = chosen[rev]
        row = {
            "players": int(chosen.sum()),
            "training_players": int((train_part == i).sum()),
            "seats": int(mask.sum()),
        }
        for name in PROFILE:
            j = INDEX[name]
            human = np.bincount(rev, weights=y[:, j])
            exposure = np.bincount(rev, weights=n[:, j])
            observed = chosen & (exposure > 0)
            row[name] = {
                "rate": float(human[chosen].sum() / exposure[chosen].sum())
                if exposure[chosen].sum() > 0
                else None,
                "equal_player": float((human[observed] / exposure[observed]).mean())
                if observed.any()
                else None,
            }
        rows.append(row)
    return {
        "adjusted_rand": [adjusted_rand(a, b) for a, b in combinations(parts, 2)],
        "no_history": int((~active).sum()),
        "groups": rows,
    }


def call_context(directory, test, seeds):
    train = Data(directory / "fit.npz")
    held = Data(directory / "test.npz")
    users = held.users.flatten()
    if (
        len(users) != len(test.ids)
        or len(np.unique(users)) != len(np.unique(test.ids))
        or len(set(zip(users, test.ids, strict=True))) != len(np.unique(users))
        or np.intersect1d(train.users, held.users).size
    ):
        raise ValueError("unmatched decision corpus")
    pos = held.true.numpy()
    y = held.y.numpy().astype(float)
    for j, w in enumerate((y, np.ones_like(y))):
        totals = np.bincount(pos, weights=w, minlength=len(users))
        if not np.array_equal(totals, test.counts[:, j, INDEX["accept"]].numpy()):
            raise ValueError("call trials do not match")
    logits = []
    for seed in seeds:
        fit_base(train, held, 5, seed)
        logits.append(held.logits.numpy().astype(float))
    return y, pos, held.other.numpy(), np.stack(logits)


def call_scores(context, test, delta):
    # No coefficient fit on the held-out outcomes. The log-odds offset is added once.
    y, pos, other, logits = context
    pred = {
        "empty": sigmoid(logits).mean(0),
        "correct": sigmoid(logits + delta[:, pos]).mean(0),
        "swap": sigmoid(logits + delta[:, other]).mean(0),
    }
    err = {k: (p - y) ** 2 for k, p in pred.items()}
    scores = {k: {"auc": auc(y, p), "brier": err[k].mean()} for k, p in pred.items()}
    for k in ("empty", "swap"):
        scores["vs_" + k] = paired(
            err[k] - err["correct"], np.ones_like(y), test.ids[pos]
        )
    scores["opportunities"] = len(y)
    return scores


def prior_open(data):
    """A deliberately simple competitor: public calls per observed hand."""
    cols = []
    for i in range(len(data.paths)):
        x, _ = data.read(i)
        kind = x["actions"][:, 0]
        ends = np.r_[0, x["sizes"].cumsum()]
        calls = np.diff(np.r_[0, ((kind >= 3) & (kind <= 5)).cumsum()][ends]) > 0
        per_seat = np.diff(np.r_[0, calls.cumsum()][np.r_[0, x["lengths"].cumsum()]])
        cols.append(np.stack([per_seat, x["lengths"]], 1))
    return np.concatenate(cols)


def simple_adjustment(train, test_history, train_history, rows):
    """Binomial intercept and slope, fit on the very same next-match endpoints."""
    y, n = train.counts[rows, :, INDEX["accept"]].numpy().astype(float).T
    a, b = train_history[rows].T
    mean = a.sum() / b.sum()

    def design(h):
        wins, count = h.T
        return np.stack([np.ones_like(count), (wins - mean * count) / (count + 8)], 1)

    x = design(train_history[rows])
    coef = np.zeros(2)
    for _ in range(10):
        p = sigmoid(x @ coef)
        hessian = (x.T * (n * p * (1 - p))) @ x
        coef += np.linalg.solve(hessian + np.eye(2) * 1e-8, x.T @ (y - n * p))
    # Respect the same cold start as the learned offset.
    return design(test_history)[:, 1] * coef[1]


def report(directory, runs, output, context_dir, seeds, sizes):
    torch.set_num_threads(1)
    splits, meta = groups(directory)
    test = Matches(directory, "test", splits["test"], meta["window"])
    context = call_context(context_dir, test, seeds) if context_dir else None
    if context:
        train = Matches(directory, "fit", splits["fit"], meta["window"])
        train_history, test_history = prior_open(train), prior_open(test)
    result = {
        "source": meta,
        "test_people": len(set(test.ids)),
        "seeds": seeds,
        "sizes": {},
    }
    for size in sizes:
        vectors = []
        configs = []
        for seed in seeds:
            root = runs / f"s{size}-{seed}"
            config = json.loads((root / "config.json").read_text())
            if (
                config["seed"] != seed
                or config["matches"] != (size or meta["fit"])
                or config["window"] != 64
            ):
                raise ValueError("unexpected run")
            configs.append(config)
            with np.load(root / "vectors.npz", allow_pickle=False) as d:
                if not d["probe_only"] or not np.array_equal(d["test_keys"], test.keys):
                    raise ValueError("unexpected vectors")
                vectors.append({k: d[k] for k in d.files})
        summary = {
            "runs": configs,
            "history_lengths": np.quantile(
                vectors[0]["lengths"], [0, 0.1, 0.5, 1]
            ).tolist(),
        }
        if context:
            offset = simple_adjustment(
                train, test_history, train_history, select_games(len(train.keys), size)
            )
            summary["simple64"] = call_scores(context, test, offset[None])
        for window in (16, 64):
            base = np.stack([v["base"] for v in vectors]).astype(float)
            delta = np.stack([v[f"z{window}"] @ v["weight"].T for v in vectors]).astype(
                float
            )
            p = sigmoid(delta + base[:, None, :]).mean(0)
            summary[f"tasks{window}"] = measure(test, sigmoid(base).mean(0), p)
            if context:
                summary[f"decision{window}"] = call_scores(
                    context, test, delta[:, :, INDEX["accept"]]
                )
        if size == 0 or len(sizes) == 1:
            summary["clusters"] = {k: profiles(test, vectors, k) for k in (2, 3, 4, 5)}
        result["sizes"][config["matches"]] = summary
        print(size, summary.get("decision64"), flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context-dir", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[1222, 1223, 1224])
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 1171, 0])
    report(**vars(p.parse_args()))
