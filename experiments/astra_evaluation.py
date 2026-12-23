"""Offline evaluation of recorded Astra actions on the exact preselected states."""

import argparse
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch

from vlm_rl.envs.blackjack import ACTIONS, NAMES

from .astra_selected import read_log, selected
from .blackjack_plateau import load
from .selector_audit import write
from .wager_diagnostics import rollouts


def plans(log):
    responses = {d["key"]: d for d in read_log(log) if "action" in d}
    groups = {}
    for row, request, key in selected():
        response = responses[key]
        action = ACTIONS[response["action"]]
        if (
            action not in request.observation.legal
            or response["model"] != "gpt-6.3-astra"
        ):
            raise ValueError("invalid recorded suggestion")
        groups.setdefault(int(row["seed"]), []).append((row, request, action, key))
    if any(
        [int(d["batch"]) for d, *_ in group] != list(range(40))
        for group in groups.values()
    ):
        raise ValueError("incomplete selection")
    return groups


def difference(before, after):
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    if before.shape != after.shape or before.ndim != 1 or len(before) < 2:
        raise ValueError("paired evaluation requires aligned samples")
    delta = after - before
    return {
        "control": float(before.mean()),
        "guided": float(after.mean()),
        "gain": float(delta.mean()),
        "gain_se": float(delta.std(ddof=1) / math.sqrt(len(delta))),
        "control_win": float((before > 0).mean()),
        "guided_win": float((after > 0).mean()),
        "win_delta": float(((after > 0) * 1 - (before > 0) * 1).mean()),
        "win_se": float(
            ((after > 0) * 1 - (before > 0) * 1).std(ddof=1) / math.sqrt(len(delta))
        ),
    }


@torch.no_grad()
def conditional(policy, group, seed, repeats):
    for i, (row, request, action, key) in enumerate(group):
        start = 1000000000 + seed * 1000 + i * repeats
        torch.manual_seed(start)
        seeds = range(start, start + repeats)
        obs = request.observation
        baseline = rollouts(policy, obs, seeds)
        forced = rollouts(policy, obs, seeds, action)
        yield {
            k: row[k]
            for k in (
                "seed",
                "batch",
                "phase",
                "hands",
                "dealer",
                "insured",
                "mode",
                "played",
                "optimal",
            )
        } | {
            "key": key,
            "astra": NAMES[action],
            "repeats": repeats,
            **difference(baseline, forced),
        }


def summarize(rows):
    n = len(rows)
    initial = [r for r in rows if r["optimal"]]
    return {
        "count": n,
        "initial": len(initial),
        "changed": sum(r["astra"] != r["played"] for r in rows),
        "ppo_correct": sum(r["mode"] == r["optimal"] for r in initial),
        "astra_correct": sum(r["astra"] == r["optimal"] for r in initial),
        **{
            k: fmean(r[k] for r in rows)
            for k in (
                "control",
                "guided",
                "gain",
                "control_win",
                "guided_win",
                "win_delta",
            )
        },
        **{
            k: math.sqrt(sum(r[k] ** 2 for r in rows)) / n
            for k in ("gain_se", "win_se")
        },
        "state_se": stdev(r["gain"] for r in rows) / math.sqrt(n),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=4096)
    p.add_argument("--output", type=Path, default=Path("runs/selected-test"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed, group in plans(args.log).items():
        policy = load(args.root / f"plateau-{seed}", 800)
        rows = list(conditional(policy, group, seed, args.repeats))
        print(seed, summarize(rows), flush=True)
        results.extend(rows)
    print("pooled", summarize(results))
    write(args.output / "branches.csv", results)
