"""Can a small learned readout use call-minus-pass points on a different set of hands?

These branch outcomes are never treated as on-policy PPO data.
The sample is conditional on an immediately checkable wait and a single call
option, so there is no ambiguity about which action was scored.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def features(row, source):
    values = [float(row["kind"] == "pon"), row["log_odds"]]
    if source == "predicted":
        values += [row["p_ready"], row["p_yaku"]]
    elif source == "checker":
        values += [row["yaku"]]
    elif source != "policy":
        raise ValueError(source)
    return values


def fit(x, y, z):
    """Ridge estimate of the local score difference in points, no intercept penalty."""
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    weights = (
        np.linalg.solve(
            x.T @ x + 0.01 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean())
        )
        / scale
    )
    intercept = float(y.mean() - mean @ weights)
    return z @ weights + intercept, {
        "intercept": intercept,
        "weights": weights.tolist(),
    }


def bootstrap_models(train, source):
    """Each row is an intercept and slopes, fitted to whole training walls."""
    seeds, groups = np.unique([r["seed"] for r in train], return_inverse=True)
    draws = np.random.default_rng(997).integers(len(seeds), size=(2000, len(seeds)))
    ids = np.arange(len(train))
    x = np.array([features(r, source) for r in train])
    y = np.array([r["call"]["points"] - r["pass"]["points"] for r in train])
    models = []
    for draw in draws:
        ix = np.repeat(ids, np.bincount(draw, minlength=len(seeds))[groups])
        _, model = fit(x[ix], y[ix], x[:0])
        models.append([model["intercept"], *model["weights"]])
    return np.asarray(models)


def guarded(models, z, actual):
    samples = models[:, :1] + models[:, 1:] @ np.asarray(z).T
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
    return np.where(lower > 0, 1, np.where(upper < 0, 0, actual))


def choose_call(table, logits, original, models):
    """Apply the checked readout only within the exact measured support."""
    from vlm_rl.envs.mahjong import open_yaku
    from vlm_rl.envs.mahjong.policy import encode

    if table.choices[0].kind != "pass" or table.choices[1].kind not in ("chi", "pon"):
        return original
    ob = table.observation
    encoded = encode(ob)
    options = np.flatnonzero(encoded.choices[1:, 0])
    if len(options) != 1:
        return original
    index = int(options[0]) + 1
    yaku = int(open_yaku.targets(table.board, ob, encoded)[index, 1])
    if yaku < 0:
        return original
    row = {
        "kind": ob.choices[index].kind,
        "log_odds": float(logits[index] - logits[0]),
        "yaku": yaku,
    }
    decision = guarded(models, [features(row, "checker")], int(original != 0))
    return index if decision[0] else 0


def evaluate(train, test):
    train = [r for r in train if r["single"]]
    test = [r for r in test if r["single"]]
    if not train or not test or {r["seed"] for r in train} & {r["seed"] for r in test}:
        raise ValueError("need nonempty disjoint wall sets")
    seed, index = np.unique([r["seed"] for r in test], return_inverse=True)
    boot = np.random.default_rng(701).integers(len(seed), size=(10000, len(seed)))
    size = np.bincount(index)[boot].sum(1)
    delta = np.array([r["call"]["points"] - r["pass"]["points"] for r in test])
    actual = np.array([r["policy_called"] for r in test], dtype=int)
    passed = np.array([r["pass"]["points"] for r in test])
    out = {"train": len(train), "test": len(test), "test_seeds": len(seed)}

    def measure(took):
        gain = delta * (took - actual)
        averaged = np.bincount(index, weights=gain)[boot].sum(1) / size
        return {
            "takes": int(took.sum()),
            "changed": int((took != actual).sum()),
            "mean_points": float((passed + delta * took).mean()),
            "mean_vs_ppo": float(gain.mean()),
            "ci95": np.quantile(averaged, [0.025, 0.975]).tolist(),
        }

    out["ppo"] = measure(actual)
    y = np.array([r["call"]["points"] - r["pass"]["points"] for r in train])
    # Exploratory variant. Resample whole training walls, and retain PPO if
    # the fitted sign is unstable. No evaluation scores enter this decision.
    for source in ("policy", "predicted", "checker"):
        x = np.array([features(r, source) for r in train])
        z = np.array([features(r, source) for r in test])
        score, model = fit(x, y, z)
        out[source] = {**model, **measure((score > 0).astype(int))}
        out[source + "_guarded"] = measure(
            guarded(bootstrap_models(train, source), z, actual)
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                json.loads(args.train.read_bytes())["rows"],
                json.loads(args.test.read_bytes())["rows"],
            ),
            indent=2,
        )
    )
