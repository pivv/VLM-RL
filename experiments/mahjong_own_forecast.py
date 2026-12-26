"""Evaluate frozen forecasts on selected actions in ordinary four-seat self-play."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import binary_metrics
from experiments.mahjong_parallel import infer
from experiments.mahjong_ppo import play
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import turn_forecast as tf


def score(y, p):
    y = np.asarray(y, bool)
    p = np.asarray(p)
    report = binary_metrics(y, p)
    if len(y):
        report.update(
            observed=float(y.mean()),
            predicted=float(p.mean()),
            constant_brier=float(y.var()),
        )
    return report


def turn_metrics(probs, labels, current):
    """Score future states separately from first arrivals and survival."""
    result = {}
    for i in range(tf.HORIZON):
        y = labels[:, i]
        valid = y >= 0
        seen = valid & (y != tf.ENDED)
        p = probs[:, i] if probs.ndim == 2 else probs[:, i, 1]
        result[str(i + 1)] = {
            **(
                {"observed": score(seen[valid], probs[valid, i, 0])}
                if probs.ndim == 3
                else {}
            ),
            **{
                name: score(y[mask] == 1, p[mask])
                for name, mask in (
                    ("ready", seen),
                    ("from_ready", seen & current),
                    ("from_noten", seen & ~current),
                )
            },
        }
    return result


def summarize(rows):
    p = np.stack([f for f, _ in rows])
    labels = [target for _, target in rows]
    y = np.array([target.result for target in labels])
    win = y[:, hf.WIN] == 1
    when = np.array([t.when for t in labels])
    future = when > 0
    reached = future & (when != hf.NEVER)
    result = {
        "win": score(win, p[:, hf.WIN]),
        "win_before_tenpai": score(win[future], p[future, hf.WIN]),
        "future_tenpai": score(reached[future], 1 - p[future, hf.TIME.stop - 1]),
        "yaku": {},
    }
    if reached.any():
        best = p[reached, hf.WAIT].argmax(-1)
        waits = np.array([t.waits for t in labels])[reached]
        result["future_wait_top1"] = float(waits[np.arange(len(best)), best].mean())
        result["future_wait_random"] = float(waits.mean())
        result["delay_mae"] = float(
            abs(
                p[reached, hf.DELAY] - np.array([t.delay for t in labels])[reached]
            ).mean()
        )
    if win.any():
        for k, name in ((hf.HAN, "han"), (hf.POINTS, "points"), (hf.DRAWS, "draws")):
            result[name + "_mae"] = float(abs(p[win, k] - y[win, k]).mean())
            result[name + "_median_mae"] = float(
                abs(y[win, k] - np.median(y[win, k])).mean()
            )
    for j, name in enumerate(hf.GOALS, hf.YAKU.start):
        # The policy consumes P(win and yaku). Also measure yaku discrimination
        # for the subset where the player did go on to win.
        conditional = p[win, j] / np.maximum(p[win, hf.WIN], 1e-12)
        result["yaku"][name] = {
            "joint": score(y[:, j] == 1, p[:, j]),
            "given_win": score(y[win, j] == 1, conditional),
        }
    return result


@torch.inference_mode()
def evaluate(model, seeds):
    predictions = {}
    labels = {}

    def collect(*args, **kwargs):
        results = infer(*args, **kwargs)
        for obs, result in zip(args[1], results, strict=True):
            if result[-1] is not None:
                predictions[id(obs)] = result[-1]
        return results

    paths, stats = play(
        model, seeds, game_type=169, supervision=labels, predict=collect
    )
    rows = [
        (p, labels["forecast", key])
        for key, p in predictions.items()
        if ("forecast", key) in labels
    ]
    assert len(rows) == stats["forecast_samples"]
    report = {"rounds": stats["rounds"], **summarize(rows)}
    if model.turn_forecasts:
        # Rescore frozen, selected discards only. No update or branch evaluation.
        from vlm_rl.envs.mahjong import opponents as op

        steps = [s for path in paths for s in path.steps if id(s.obs) in labels]
        own, rival = [], []
        for i in range(0, len(steps), 32):
            group = steps[i : i + 32]
            x = model._inputs([s.obs for s in group])
            _, _, logits, forecast = model(
                x, predictions=True, forecast_predictions=True
            )
            chosen = forecast.details.turn_logits[
                range(len(group)), [s.action for s in group]
            ]
            own.append(chosen.sigmoid().cpu().numpy())
            rival.append(op.turn_distribution(logits).flatten(0, 1).cpu().numpy())
        truth = [labels["forecast", id(s.obs)] for s in steps]
        seats = np.concatenate([labels[id(s.obs)][:3] for s in steps])
        report["own_turns"] = turn_metrics(
            np.concatenate(own),
            np.array([r.turns for r in truth]),
            np.array([r.when == 0 for r in truth]),
        )
        report["rival_turns"] = turn_metrics(
            np.concatenate(rival), seats[:, op.TURNS], seats[:, 0] == 1
        )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--start", type=int, default=1000620000)
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    result = evaluate(
        load(args.checkpoint), range(args.start, args.start + args.matches)
    )
    result.update(
        checkpoint=str(args.checkpoint), start=args.start, matches=args.matches
    )
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data + "\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
