"""Public summary features versus a frozen history Transformer on the same future outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_pretrain import (
    Matches,
    StylePrior,
    embed,
    rate,
    select_games,
)
from experiments.mahjong_style_prior import groups
from experiments.mahjong_style_report import paired, sigmoid
from experiments.mahjong_style_targets import INDEX, TASKS, YAKU

SEEDS = (1222, 1223, 1224)
YAKU_KEYS = [YAKU[i] for i in (7, 8, 22, 28, 34, 35)]
COMMON = ("open", "riichi", "push", "win", "deal_in", "win_8000", "points", "first")
NAMES = (*COMMON, *YAKU_KEYS, "flush_win")


def public_totals(x):
    """Numerators and exposures from disclosed events only, [seat, feature, 2]."""
    actions, end = x["actions"], x["result"]
    if len(end) == 0:
        return np.zeros((len(x["lengths"]), len(NAMES), 2))
    kind = actions[:, 0]
    discard = (kind == 1) | (kind == 2)
    threat = actions[:, 16:].reshape(-1, 3, 7).astype(bool)
    declared = threat[..., 0]
    pressure = discard & (actions[:, 10] == 0) & declared.any(1)
    unconfirmed = (declared & ~threat[..., 3:6].any(2)).any(1)

    def sums(v, lengths):
        return np.diff(np.r_[0, np.cumsum(v, dtype=float)][np.r_[0, lengths.cumsum()]])

    def hands(v):
        return sums(v, x["sizes"])

    reach = kind == 2
    prior = np.repeat(np.r_[0, hands(discard).cumsum()[:-1]], x["sizes"])
    turn = discard.cumsum() - prior
    win = end[:, 0]
    points = np.rint(1000 * np.expm1(end[:, 5]))
    one = np.ones(len(end))
    fields = [
        (hands((kind >= 3) & (kind <= 5)) > 0, one),
        (hands(reach), one),
        (hands(pressure & unconfirmed), hands(pressure)),
        (win, one),
        (end[:, 2], one),
        (points >= 8000, win),
        (points, win),
        # A previous concealed first tenpai is unknowable. Use visible riichi timing.
        (hands(turn * reach), hands(reach)),
        *((end[:, 11 + YAKU.index(k)], win) for k in YAKU_KEYS),
        (end[:, 11 + 34] + end[:, 11 + 35], win),
    ]
    return np.stack(
        [np.stack([sums(v, x["lengths"]) for v in pair], 1) for pair in fields], 1
    )


def prepare(directory, runs, output, size):
    torch.set_num_threads(2)
    splits, meta = groups(directory)
    train, test = [
        Matches(directory, s, splits[s], meta["window"]) for s in ("fit", "test")
    ]
    rows = select_games(len(train.keys), size)
    for data, selected in ((train, rows), (test, np.arange(len(test.ids)))):
        with np.load(output / f"events-{data.split}.npz") as ev:
            if (
                not ev["probe_only"]
                or not np.array_equal(ev["indices"], selected)
                or not np.array_equal(ev["keys"], data.keys[selected[::4] // 4])
            ):
                raise ValueError("mismatched comparison roster")
        totals = np.concatenate(
            [public_totals(data.read(i)[0]) for i in range(len(data.paths))]
        )
        vectors = []
        for seed in SEEDS:
            path = runs / f"s{size}-{seed}"
            if data is train:
                ck = torch.load(
                    path / "style-probe.pt", map_location="cpu", weights_only=True
                )
                cfg = ck["config"]
                base = rate(data.counts[rows])
                if (
                    not cfg["probe_only"]
                    or cfg["draws"] != 64
                    or cfg["seed"] != seed
                    or ck["tasks"] != TASKS
                    or not torch.equal(base, ck["model"]["base"])
                ):
                    raise ValueError("wrong style probe")
                net = StylePrior(base, meta["window"])
                net.load_state_dict(ck["model"])
                z = embed(net, data, rows, [64])[0]["z64"]
            else:
                with np.load(path / "vectors.npz") as v:
                    if not v["probe_only"] or not np.array_equal(
                        v["test_keys"], test.keys
                    ):
                        raise ValueError("wrong validation roster")
                    z = v["z64"]
            vectors.append(z)
            print(data.split, seed, len(z), flush=True)
        np.savez(
            output / f"features-{data.split}.npz",
            probe_only=True,
            totals=totals[selected],
            people=data.ids[selected],
            counts=data.counts.numpy()[selected],
            z=np.stack(vectors),
            indices=selected,
            keys=data.keys[selected[::4] // 4],
            names=NAMES,
        )


def read(output, split):
    with (
        np.load(output / f"features-{split}.npz") as x,
        np.load(output / f"events-{split}.npz") as y,
    ):
        if (
            not x["probe_only"]
            or not y["probe_only"]
            or tuple(x["names"]) != NAMES
            or any(not np.array_equal(x[k], y[k]) for k in ("keys", "indices"))
        ):
            raise ValueError("unpaired inputs and labels")
        return {**x, **y}


def summaries(train, held):
    # Shrink noisy estimates to the training population. The unseen case has
    # exactly zero residual, including when a player has never won.
    yes, n = train.sum(0).T
    base = yes / np.maximum(n, 1)
    prior = np.array([8, 8, 8, 8, 8, 4, 4, 4] + [4] * (len(NAMES) - 8))
    return tuple(
        (x[..., 0] - x[..., 1] * base) / (x[..., 1] + prior) for x in (train, held)
    )


def solve(x, y, n, offset, ridge, regression=False):
    # Logistic Newton steps for grouped counts or least squares for means.
    beta = np.zeros(x.shape[1])
    for _ in range(1 if regression else 12):
        eta = offset + x @ beta
        mu = eta if regression else sigmoid(eta)
        w = n if regression else n * mu * (1 - mu)
        grad = x.T @ (y - n * mu) - ridge * beta
        h = x.T @ (x * w[:, None]) + np.diag(ridge)
        step = np.linalg.solve(h, grad)
        beta += step
        if np.max(abs(step)) < 1e-8:
            break
    return beta


def task_data(d, name):
    if name in ("push", "accept", "declare"):
        rows = d[name].astype(float)
        return rows[:, 0].astype(int), rows[:, 1], np.ones(len(rows)), rows[:, 2:]
    if name in ("points", "first"):
        y = d["means"][:, int(name == "first")]
        n = d["counts"][:, 0, INDEX["win" if name == "points" else "ever_ready"]]
        if np.any((y > 0) != (n > 0)):
            raise ValueError("conditional numerator and exposure disagree")
    else:
        y, n = d["counts"][:, :, INDEX[name]].T
    ix = np.flatnonzero(n)
    return ix, y[ix].astype(float), n[ix].astype(float), np.empty((len(ix), 0))


def evaluate(y, n, people, pred, regression):
    scores = {}
    if regression:
        # Evaluate the actual average for each player with at least one event.
        # Aggregate predictions made before each match with the same exposure.
        _, group = np.unique(people, return_inverse=True)
        mass = np.bincount(group, weights=n)
        observed = np.bincount(group, weights=y) / mass
        for key, p in pred.items():
            forecast = np.bincount(group, weights=n * p) / mass
            scores[key] = (forecast - observed) ** 2
        people = np.arange(len(mass))
        n = np.ones(len(mass))
    else:
        for key, p in pred.items():
            scores[key] = y * (1 - p) ** 2 + (n - y) * p**2
    result = {}
    for key, err in scores.items():
        if regression:
            row = {"player_rmse": float(np.sqrt(err.mean()))}
        else:
            p = pred[key]
            pos = np.repeat(p, y.astype(int))
            neg = np.repeat(p, (n - y).astype(int))
            labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            row = {
                "auc": auc(labels, np.r_[pos, neg]),
                "brier": float(err.sum() / n.sum()),
            }
        if key in ("one", "stats", "z", "combined"):
            for alt in ("base", key + "_swap", "one", "stats"):
                if alt == key:
                    continue
                delta = paired(scores[alt] - err, n, people)
                row["vs_" + alt.split("_")[-1]] = {
                    "gain": delta["brier_gain"],
                    "ci": delta["ci"],
                }
        result[key] = row
    return result


def compare(train, held, stats, name, ridge=50, *, return_predictions=False):
    regression = name in ("points", "first")
    i, y, n, x = task_data(train, name)
    j, truth, count, u = task_data(held, name)
    if x.shape[1]:
        mean, sd = x.mean(0), x.std(0).clip(min=1e-6)
        x, u = (x - mean) / sd, (u - mean) / sd
        x, u = np.c_[np.ones(len(x)), x], np.c_[np.ones(len(u)), u]
        b = solve(x, y, n, 0, np.r_[0, np.full(x.shape[1] - 1, ridge)])
        fit_base, test_base = x @ b, u @ b
    else:
        avg = y.sum() / n.sum()
        base = avg if regression else np.log(avg / (1 - avg))
        fit_base, test_base = np.full(len(i), base), np.full(len(j), base)
    fn = (lambda v: v) if regression else sigmoid
    pred = {"base": fn(test_base)}
    ref = {"accept": "open", "declare": "riichi", "ever_ready": "first"}.get(name, name)
    single = NAMES.index(ref)
    columns = list(range(8))
    if single >= 8:
        columns[5] = single
    models = {
        "one": [(stats[0][:, [single]], stats[1][:, [single]])],
        "stats": [(stats[0][:, columns], stats[1][:, columns])],
        "z": list(zip(train["z"], held["z"], strict=True)),
    }
    models["combined"] = [
        (np.c_[stats[0][:, columns], a], np.c_[stats[1][:, columns], b])
        for a, b in models["z"]
    ]
    fit = {"base": fn(fit_base)}
    rotated = j // 4 * 4 + (j + 1) % 4
    for mode, inputs in models.items():
        predictions = []
        fitted = []
        for train_x, held_x in inputs:
            # Fit only a history residual. The situation model is fixed in every arm.
            scale = train_x.std(0).clip(min=1e-6)
            a, c = (train_x / scale).astype(float), (held_x / scale).astype(float)
            beta = solve(a[i], y, n, fit_base, np.full(a.shape[1], ridge), regression)
            fitted.append(fn(fit_base + a[i] @ beta))
            delta = c @ beta
            predictions.append([fn(test_base + delta[q]) for q in (j, rotated)])
        pred[mode], pred[mode + "_swap"] = np.mean(predictions, 0)
        fit[mode] = np.mean(fitted, 0)
    people = held["people"][j]
    if return_predictions:
        return truth, people, pred
    _, frequency = np.unique(people, return_inverse=True)
    exposure = np.bincount(frequency, weights=count)
    _, training_group = np.unique(train["people"][i], return_inverse=True)

    def fit_error(p):
        if regression:
            # Match the equal-player weighting used for validation.
            errors = np.bincount(training_group, weights=n * p - y)
            return np.mean((errors / np.bincount(training_group, weights=n)) ** 2)
        return (y * (1 - p) ** 2 + (n - y) * p**2).sum() / n.sum()

    return {
        "train_trials": int(n.sum()),
        "test_trials": int(count.sum()),
        "people": len(np.unique(people)),
        "median_per_player": float(np.median(exposure)),
        "train_squared_error_gain": {
            k: fit_error(fit["base"]) - fit_error(p) for k, p in fit.items()
        },
        "mean": float(truth.sum() / count.sum()),
        "test_positives": None if regression else int(truth.sum()),
        "scores": evaluate(truth, count, people, pred, regression),
    }


def report(directory, ridge=50):
    train, held = (read(directory, key) for key in ("fit", "test"))
    if np.intersect1d(train["people"], held["people"]).size:
        raise ValueError("person overlap")
    stats = summaries(train["totals"], held["totals"])
    result = {
        "probe_only": True,
        "seeds": SEEDS,
        "ridge": ridge,
        "fit_games": len(train["keys"]),
        "test_games": len(held["keys"]),
        "tasks": {},
    }
    for task in (
        "declare",
        "push",
        "accept",
        "points",
        "first",
        "ever_ready",
        "win_8000",
        *YAKU_KEYS,
        "flush_win",
    ):
        row = compare(train, held, stats, task, ridge)
        result["tasks"][task] = row
        key = "player_rmse" if task in ("points", "first") else "auc"
        print(
            task,
            row["test_trials"],
            row["test_positives"],
            round(row["mean"], 4),
            *(
                round(row["scores"][m][key], 6)
                for m in ("base", "one", "stats", "z", "combined")
            ),
            flush=True,
        )
    (directory / f"comparison-{ridge}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1171)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--ridge", type=int, default=50)
    args = parser.parse_args()
    if not args.cached:
        prepare(args.directory, args.runs, args.output, args.size)
    report(args.output, args.ridge)
