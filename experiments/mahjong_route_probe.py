"""Check current distance on natural replay or settled yaku on separate drills."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, expand
from experiments.mahjong_mixed import load
from experiments.mahjong_own_forecast import score, turn_metrics
from experiments.mahjong_parallel import infer
from experiments.mahjong_ppo import play
from experiments.mahjong_yaku_drills import STACK, exercise
from experiments.mahjong_yaku_starts import ADVANCED
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op


def summarize(distribution, labels):
    # One comparison per seat. Choose the most likely suit for flushes.
    report = {}
    for goal in ("chiitoitsu", "honitsu", "chinitsu"):
        cols = [i for i, name in enumerate(op.GOALS) if name.split("_")[0] == goal]
        dist = distribution[:, cols]
        y = labels[:, cols]
        eligible = ((y >= 0) & (y < 4)).any(-1)
        p = dist[..., :2].sum(-1).max(-1)
        hit = ((y >= 0) & (y <= 1)).any(-1)
        # Exclude structurally impossible examples from discrimination as well.
        result = score(hit[eligible], p[eligible])
        result["all_seats"] = len(y)
        if eligible.any():
            order = np.argsort(-p[eligible], kind="stable")
            result["top_decile_rate"] = float(
                hit[eligible][order[: (len(order) + 9) // 10]].mean()
            )
        report[goal] = result
    return report


def fresh_examples(earlier, later):
    def buffer(path):
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if not ckpt["config"].get("normal_only_predictors"):
            raise ValueError("expected replay from natural deals only")
        ring = AuxiliaryReplay.restore(ckpt["aux_replay"], path.parent)
        if not ring.compact:
            raise ValueError("expected packed replay")
        return ring.rows

    if earlier.parent != later.parent or earlier.name >= later.name:
        raise ValueError("expected successive checkpoints of one run")
    previous = set(buffer(earlier))
    for blob in buffer(later):
        if blob not in previous:
            yield expand(blob)


@torch.inference_mode()
def evaluate(earlier, later):
    policy = load(earlier)
    rows = [row for row in fresh_examples(earlier, later) if row.defense is not None]
    if not rows:
        raise ValueError("no fresh defense examples")
    preds = []
    distance = policy.opponent_shanten
    distribution = (
        op.turn_distribution
        if policy.turn_forecasts
        else op.shanten_distribution
        if distance
        else op.route_distribution
    )
    for i in range(0, len(rows), 64):
        batch = policy._inputs([r.obs for r in rows[i : i + 64]])
        logits = policy(batch, predictions=True, actor_only=True)[2]
        preds.append(distribution(logits).flatten(0, 1).numpy())
    if policy.turn_forecasts:
        y = np.concatenate([r.defense[:3] for r in rows])
        return {
            "rival_turns": turn_metrics(
                np.concatenate(preds), y[:, op.TURNS], y[:, 0] == 1
            )
        }
    if distance:
        labels = np.concatenate([r.defense[:3, op.ROUTE_START] for r in rows])
        p = np.concatenate(preds)
        return {
            "shanten": {
                "observations": len(labels),
                "top1": float((p.argmax(-1) == labels).mean()),
                "mae": float(abs(p @ np.arange(p.shape[1]) - labels).mean()),
                "tenpai": score(labels == 0, p[:, 0]),
                "one_away_given_not_ready": score(
                    labels[labels > 0] == 1,
                    p[labels > 0, 1] / np.maximum(1 - p[labels > 0, 0], 1e-12),
                ),
            }
        }
    labels = np.stack(
        [r.defense[:3, op.ROUTE_START : op.ROUTE_START + len(op.GOALS)] for r in rows]
    )
    return summarize(np.concatenate(preds), labels.reshape(-1, len(op.GOALS)))


@torch.inference_mode()
def drill_results(model, blocks=24, start=1000883000):
    """Diagnostic only. One forecast per winning seat per perspective.

    Take the middle eligible decision of a path to avoid weighting long
    hands more. For the rival perspective always look one seat clockwise.
    No PPO, replay write or fitting on these synthetic starts.
    """
    goals = ("chiitoitsu", "honitsu", "chinitsu", "toitoi")
    if model.player_forecast is None or model.player_forecast.yaku is None:
        raise ValueError("expected a model with forecasts for both perspectives")
    outcomes = {"own": [], "rival": []}
    # Offset into hand_forecast.selected, after 3 discard and timing vectors.
    offset = hf.GROSS + 1 + 3 * (hf.FACES + 1 + len(hf.TIMES))
    for first in range(0, blocks, 4):
        seeds = []
        for b in range(first, min(first + 4, blocks)):
            choices = list(ADVANCED)
            Random(f"yaku:{start}:{b}").shuffle(choices)
            seeds.extend(start + b * len(choices) + choices.index(g) for g in goals)
        labels, forecasts = {}, {}

        def collect(*args, forecasts=forecasts, **kwargs):
            rows = infer(*args, **kwargs)
            for o, row in zip(args[1], rows, strict=True):
                if row[-1] is not None:
                    forecasts[id(o)] = row[-1]
            return rows

        paths, _ = play(
            model,
            seeds,
            supervision=labels,
            game_type=169,
            single_round=True,
            round_rewards=True,
            drill_block=start,
            start="yaku",
            predict=collect,
        )
        for path in paths:
            keys = [id(s.obs) for s in path.steps if ("forecast", id(s.obs)) in labels]
            if not keys:
                continue
            key = keys[len(keys) // 2]
            t, p = labels["forecast", key], forecasts[key]
            if t.result[hf.WIN]:
                outcomes["own"].append(
                    (t.result[hf.YAKU], p[hf.YAKU] / max(1e-10, p[hf.WIN]))
                )
            if t.opponent_results[0][0]:
                rival = p[offset : offset + 1 + len(hf.GOALS)]
                outcomes["rival"].append(
                    (t.opponent_results[0][1:], rival[1:] / max(1e-10, rival[0]))
                )
    report = {"rounds": blocks * len(goals), "start": start}
    for role, rows in outcomes.items():
        report[role] = {}
        if rows:
            y, p = map(np.array, zip(*rows, strict=True))
            for g in goals:
                i = hf.GOALS.index(g)
                report[role][g] = score(y[:, i], p[:, i])
    return report


@torch.inference_mode()
def tradeoff(model, start=1000893000, cases=64):
    """Same hand at two score gaps. Sum over all discard sources and declarations."""
    views = []
    groups = []
    for seed in range(start, start + cases):
        table, (wide, narrow), _ = exercise(seed, 169, STACK, True)
        view = table.observation
        wide_face = view.choices[wide].tiles[0] // 4
        narrow_suit = view.choices[narrow].tiles[0] // 36
        views.extend(
            replace(view, scores=scores)
            for scores in ((550, 200, 160, 90), (700, 150, 110, 40))
        )
        groups.append(
            [
                0
                if c.tiles[0] // 4 == wide_face
                else 1
                if c.tiles[0] // 36 == narrow_suit
                else 2
                for c in view.choices
            ]
        )
    probabilities = []
    for i in range(0, len(views), 16):
        probs = model.action_logits(views[i : i + 16]).softmax(-1).cpu().numpy()
        for j, p in enumerate(probs):
            group = groups[(i + j) // 2]
            probabilities.append(
                np.bincount(group, weights=p[: len(group)], minlength=3)
            )
    p = np.asarray(probabilities).reshape(cases, 2, 3)
    return {
        "start": start,
        "cases": cases,
        "columns": ["wide", "narrow", "other"],
        "46000": p[:, 0].mean(0).tolist(),
        "66000": p[:, 1].mean(0).tolist(),
        "narrow_delta": float((p[:, 1, 1] - p[:, 0, 1]).mean()),
        "group_flips": int((p[:, 0].argmax(-1) != p[:, 1].argmax(-1)).sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("earlier", type=Path)
    ap.add_argument("later", type=Path, nargs="?")
    ap.add_argument("--drills", action="store_true")
    ap.add_argument("--tradeoff", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if sum((args.drills, args.tradeoff, args.later is not None)) != 1:
        ap.error("choose a later checkpoint, --drills, or --tradeoff")
    if args.drills:
        result = drill_results(load(args.earlier))
    elif args.tradeoff:
        result = tradeoff(load(args.earlier))
    else:
        result = evaluate(args.earlier, args.later)
    print(json.dumps(result, indent=2, allow_nan=False))
