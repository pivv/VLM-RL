"""Reconstruct Astra demonstrations offline and obtain fresh training-only scores."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from experiments.astra_options import Advisor
from experiments.dalmuti_compare import LeagueDecisionEnv
from experiments.dalmuti_goal_eval import load, load_league
from experiments.dalmuti_handoff import (
    build,
    build_uncached,
    execute_alternatives,
    replay_trials,
    simulate,
)


def training_rows(args):
    model, pool = load(args.checkpoint), load_league(args.checkpoint)
    rows = json.loads((args.review / "reviews.json").read_text())
    args.ids = sorted({r["case"] for r in rows})
    trials = replay_trials(args, pool)
    for t, row in zip(trials, rows, strict=True):
        if (t.case, t.record["repeat"]) != (row["case"], row["repeat"]) or (
            t.record["plan"] != row["packet"]["plan"]
        ):
            raise ValueError("cached plan or case order changed")
    # Budget zero forbids requests. Rebuild actual observations from the simulator.
    advisor = Advisor(
        args.review / "api.jsonl",
        0,
        build=build_uncached if args.no_cache_write else build,
    )
    alternatives = execute_alternatives(trials, rows, pool, advisor)
    for i, (t, row) in enumerate(zip(trials, rows, strict=True)):
        # Disjoint from review, its held-out checks and autonomous evaluation.
        seed = 2**23 + i * 2**14
        n = args.samples
        base, post = t.compare(model, pool, n, seed)
        samples = []
        for j, (prefix, rec) in enumerate(alternatives[i]):
            prefix += sum(s.reward for s in rec["moves"])
            env = LeagueDecisionEnv(pool, players=t.players)
            scores = (
                [prefix / (t.players - 1)]
                if rec["end"] is None
                else [
                    simulate(env, model, rec["end"], seed + j * n // 2 + k, prefix)[
                        "score"
                    ]
                    for k in range(n // 2)
                ]
            )
            samples.append(
                {
                    "moves": rec["moves"],
                    "achieved": rec["goal_achieved"],
                    "score": fmean(scores),
                }
            )
        yield {
            "case": t.case,
            "repeat": t.record["repeat"],
            "mode": row["reviews"][-1]["decision"],
            "control": fmean(s["score"] for s in base),
            "handoff": fmean(s["score"] for s in post),
            "moves": t.record["moves"],
            "achieved": t.record["goal_achieved"],
            "alternatives": samples,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "rollouts", "previous", "review"):
        p.add_argument(key, type=Path)
    p.add_argument("--stage", type=int, default=2)
    p.add_argument(
        "--no-cache-write",
        action="store_true",
        help="match this flag to the cached review run",
    )
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.stage <= 5:
        p.error("stage must be in [1,5]")
    if args.samples % 2 or not 2 <= args.samples <= 1024:
        p.error("use an even sample count in [2,1024]")
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    data = []
    for r in training_rows(args):
        print(
            r["case"],
            r["repeat"],
            r["mode"],
            r["control"],
            r["handoff"],
            [(a["achieved"], a["score"]) for a in r["alternatives"]],
            flush=True,
        )
        data.append(r)
    torch.save(data, args.out / "training.pt")


if __name__ == "__main__":
    main()
