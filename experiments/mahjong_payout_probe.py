"""Two disjoint sets of hanchan. Compare readouts on one frozen action embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_parallel import ParallelTables
from experiments.mahjong_pretenpai_probe import select
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.action_tokens import RESERVE_FIELDS, ROUTE_FIELDS

# Diagnostic cutoffs in gross hand points. These are not rank thresholds.
CUTS = np.array([2000, 4000, 8000, 12000])


@torch.inference_mode()
def features(model, samples):
    """Use only the actual discard in seats that won, as in forecast_points."""
    wins = [(o, a, t.result[hf.POINTS]) for o, a, t in samples if t.result[hf.WIN]]
    if len(wins) < 3:
        raise ValueError("too few settled wins")
    if not all(
        o.candidates.shape[1] == 2 + ROUTE_FIELDS + RESERVE_FIELDS for o, _, _ in wins
    ):
        raise ValueError("requires per-discard dora counts")
    # These two facts are available before the discard. No future tile information.
    direct = np.array(
        [[o.state[8], o.candidates[a, -1]] for o, a, _ in wins], dtype=float
    )
    hidden = []
    current = []
    for start in range(0, len(wins), 32):
        obs, actions, _ = zip(*wins[start : start + 32], strict=True)
        # Exactly the representation just before the shared linear readout.
        layer = model.hand_observer.predict[-1]
        index = torch.arange(len(obs)), torch.tensor(actions)

        def capture(module, args, index=index):
            hidden.append(args[0][index].double().numpy())

        handle = layer.register_forward_pre_hook(capture)
        try:
            forecast = model(
                model._inputs(obs), actor_only=True, forecast_predictions=True
            )[-1]
        finally:
            handle.remove()
        current.append(forecast.features[index][:, hf.POINTS].numpy())
    return (
        np.concatenate(hidden),
        np.array([w[2] for w in wins]),
        np.concatenate(current),
        direct,
    )


def fit(x, y, test):
    """Ridge with unpenalized intercept. Select shrinkage on training data only."""
    center = x.mean(0)
    scale = max(float(np.sqrt(np.square(x - center).sum(1).mean())), 1e-9)
    x, z = (x - center) / scale, (test - center) / scale
    mean = y.mean(0)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    best = float("inf")
    for penalty in (0.1, 1, 10, 100, 1000):
        gain = s / (s * s + penalty)
        weight = v.T @ (gain[:, None] * (u.T @ (y - mean)))
        leverage = 1 / len(x) + np.square(u) @ (s * gain)
        residual = (y - mean - x @ weight) / (1 - leverage[:, None])
        error = float(np.square(residual).mean())
        if error < best:
            best = error
            result = mean + z @ weight, residual
    return result


def compare(train, test):
    x, y, _, facts = train
    z, _, existing, current_facts = test
    thresholds = (y[:, None] >= CUTS).astype(float)

    # Give the single-mean model a probability baseline using a common
    # distribution of out-of-sample errors estimated in the training fold.
    def mean_readout(a, b):
        scalar, residual = fit(a, y[:, None], b)
        simulated = scalar + residual[:, 0] - residual.mean()
        tails = (simulated[:, :, None] >= CUTS).mean(1)
        return scalar[:, 0], tails

    # Least squares on threshold indicators minimizes their Brier scores.
    # Rearrange into a monotone survival function, then recover bin masses.
    tier = thresholds.sum(1)
    representatives = np.array(
        [
            y[tier == k].mean() if (tier == k).any() else fallback
            for k, fallback in enumerate((1500, 3000, 6000, 10000, 16000))
        ]
    )

    def readout(a, b):
        raw, _ = fit(a, thresholds, b)
        prob = np.sort(raw.clip(0, 1), axis=1)[:, ::-1]
        mass = -np.diff(prob, axis=1, prepend=1.0, append=0.0)
        return mass @ representatives, prob

    def normalize(a, b):
        norm = max(float(np.linalg.norm(a - a.mean(0))), 1e-9)
        return (a - a.mean(0)) / norm, (b - a.mean(0)) / norm

    # Equalize total training variance for the two blocks, never fit on test hands.
    augmented = [
        np.column_stack(blocks)
        for blocks in zip(normalize(x, z), normalize(facts, current_facts), strict=True)
    ]
    return {
        "constant": (
            np.full(len(z), y.mean()),
            np.tile(thresholds.mean(0), (len(z), 1)),
        ),
        "mean_and_residuals": mean_readout(x, z),
        "mean_plus_dealer_dora": mean_readout(*augmented),
        "thresholds": readout(x, z),
        "dealer_dora_only": readout(facts, current_facts),
        "thresholds_plus_dealer_dora": readout(*augmented),
        "checkpoint_mean": (existing, None),
    }


def report(folds):
    results = [compare(folds[1], folds[0]), compare(folds[0], folds[1])]
    truth = np.concatenate([fold[1] for fold in folds])
    above = truth[:, None] >= CUTS
    stats = {
        "wins": [len(f[1]) for f in folds],
        "cutoffs": CUTS.tolist(),
        "counts": above.sum(0).tolist(),
    }
    for key in results[0]:
        mean = np.concatenate([r[key][0] for r in results])
        stats[key] = {"rmse": float(np.sqrt(np.square(mean - truth).mean()))}
        if results[0][key][1] is not None:
            probs = np.concatenate([r[key][1] for r in results])
            errors = np.square(probs - above)
            stats[key].update(
                brier=errors.mean(0).tolist(),
                mean_brier=float(errors.mean()),
                fold_brier=[
                    float(e.mean()) for e in np.split(errors, [len(folds[0][1])])
                ],
            )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=1000953000)
    parser.add_argument("--matches-per-fold", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if min(args.workers, args.matches_per_fold) < 1:
        parser.error("expected positive workers and fold size")
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    folds = []
    with ParallelTables(model, args.workers) as pool:
        for i in range(2):
            start = args.start + i * args.matches_per_fold
            aux = {}
            paths, _ = pool.collect(
                model,
                list(range(start, start + args.matches_per_fold)),
                game_type=169,
                supervision=aux,
            )
            folds.append(features(model, select(paths, aux)))
            del paths, aux
    print(json.dumps(report(folds), indent=2, allow_nan=False))
