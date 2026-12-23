"""Bounded Astra trials at a fixed decision. Development feedback never includes a test run."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from experiments.astra_options import STRATEGY_REVIEW, Advisor, strategy_payload
from experiments.dalmuti_astra import execute, points
from experiments.dalmuti_compare import LeagueDecisionEnv
from experiments.dalmuti_goal_eval import load, load_league
from experiments.dalmuti_prompt import RULES, body, name, review
from vlm_rl.rollout import Outcome, continue_policy

REVISION = """
You can experiment from the same fixed decision. trials are earlier simulator
experiments, not part of the actual observation. Each lists a proposed goal,
actions taken, public responses during guidance, its end assessment, and
mean_score after the autonomous player completed the deal. Compare with the
autonomous baseline. All scores range from 0 to 1. There are few samples and
opponents can act differently. Treat previous responses as evidence about
possible outcomes, never as certain hidden cards or future events.
Preserve a promising plan or revise it based on a concrete outcome. In rationale
briefly identify what the earlier trial taught you and why this move follows.
Keep b=0. The executor sees the new plan and fresh observations only."""


def build(kind, items):
    if kind == "window":
        return strategy_payload(
            kind, items, rules=RULES, instructions=STRATEGY_REVIEW + REVISION
        )
    return body(kind, items)


def choose(cases, plans, per_size, seed, include=()):
    """Select by public pre-move state, before reading outcomes."""
    eligible = {n: [] for n in range(4, 9)}
    for i, (row, plan) in enumerate(zip(cases, plans, strict=True), 1):
        obs = row["case"]["trajectory"][plan["b"]]
        if not obs["finished"] and obs["legal_actions"][0].startswith(("pass", "play")):
            eligible[len(obs["order"])].append(i)
    rng = Random(seed)
    ids = []
    for group in eligible.values():
        fixed = [i for i in group if i in include]
        ids.extend(
            fixed
            + rng.sample([i for i in group if i not in fixed], per_size - len(fixed))
        )
    if not set(include).issubset(ids):
        raise ValueError("ineligible case")
    return ids


def lock_branch(row, plan, original):
    """Disclose only the fixed pre-action observation, even on earlier branches."""
    b = row["start"] + plan["b"]
    decision = row["case"]["trajectory"][plan["b"]]
    _, case = review(original.rollout.steps, b)
    if (
        json.loads(json.dumps(case["trajectory"][-1])) != decision
        or plan["first"] not in decision["legal_actions"]
    ):
        raise ValueError("source case does not match rollout")
    return {
        "episode": row["episode"],
        "start": b,
        "case": {"candidate": 0, "allowed_b": [0], "trajectory": [decision]},
    }, dict(plan, b=0)


def proposal(case, trials, baseline):
    """Allow-list only completed trial feedback. No simulator snapshots or suffix paths."""
    return {
        **case,
        "autonomous_mean_score": round(baseline, 5),
        "trials": [
            {
                "goal": t["plan"]["goal"],
                "handoff": t["plan"]["handoff"],
                "abort": t["plan"]["abort"],
                "first": t["plan"]["first"],
                "mean_score": round(t["score"], 5),
                "observations": [
                    {
                        k: r[k]
                        for k in (
                            "moves",
                            "responses",
                            "status",
                            "evidence",
                            "mean_score",
                        )
                    }
                    for r in t["runs"]
                ],
            }
            for t in trials
        ],
    }


def responses(record):
    """Show what happened between decisions, bounded even for many forced passes."""
    observations = [s.obs for s in record["moves"]] + [record["end_observation"]]
    events = []
    for before, after in itertools.pairwise(observations):
        delta = after.history[len(before.history) :]
        public = [(e.player, name(e.action)) for e in delta if e.player != before.seat]
        events.append(
            {
                "recent": public[-8:],
                "omitted": max(0, len(public) - 8),
                "table_owner": after.last_player,
                "opener": after.trick_leader,
                "sizes": after.sizes,
            }
        )
    return events


@torch.inference_mode()
def finish(env, snapshot, model, seed):
    obs = env.restore(snapshot, seed=seed)
    torch.manual_seed(seed)
    path = continue_policy(env, model, Outcome(obs, 0), 643)
    if not path.terminated:
        raise RuntimeError("incomplete deal")
    return points(path)


def stream(stage):
    # Positive stages are development. Stage zero pairs all frozen plans on new seeds.
    return 2**29 + stage * 2**24


def outcomes(returns, players):
    return {
        "score": fmean(returns) / (players - 1),
        "first_rate": fmean(x == players - 1 for x in returns),
    }


def controls(model, pool, originals, branches, stage, samples):
    values = []
    for i, row in enumerate(branches):
        snap = originals[row["episode"]].snapshots[row["start"]]
        n = len(row["case"]["trajectory"][0]["order"])
        env = LeagueDecisionEnv(pool, players=n)
        seed = stream(stage) + 2**20 + i * samples
        returns = [finish(env, snap, model, seed + j) for j in range(samples)]
        values.append(outcomes(returns, n))
    return values


def run_round(
    model, pool, originals, branches, plans, advisor, stage, repeats, suffixes
):
    records = execute(
        None,
        pool,
        originals,
        branches,
        plans,
        advisor,
        repeats=repeats,
        seed_base=stream(stage),
    )
    out = []
    for i, plan in enumerate(plans):
        runs = []
        for j in range(i * repeats, (i + 1) * repeats):
            rec = records[j]
            n = len(rec["moves"][0].obs.order)
            prefix = sum(s.reward for s in rec["moves"])
            returns = [prefix]
            if rec["end"] is not None:
                env = LeagueDecisionEnv(pool, players=n)
                seed = stream(stage) + 2**21 + j * suffixes
                returns = [
                    prefix + finish(env, rec["end"], model, seed + k)
                    for k in range(suffixes)
                ]
            stats = outcomes(returns, n)
            check = rec["checks"][-1]
            runs.append(
                {
                    "moves": [name(s.obs.choices[s.action]) for s in rec["moves"]],
                    "responses": responses(rec),
                    "status": check["status"],
                    "evidence": check["evidence"],
                    "mean_score": stats["score"],
                    "first_rate": stats["first_rate"],
                    "returns": returns,
                }
            )
        out.append(
            {
                "plan": plan,
                "runs": runs,
                "score": fmean(r["mean_score"] for r in runs),
                "first_rate": fmean(r["first_rate"] for r in runs),
            }
        )
    return out


def pick(trials):
    # Break ties in favor of the earliest plan. Validation never changes this choice.
    return max(range(len(trials)), key=lambda i: trials[i]["score"])


def summarize(rows):
    def matrix(key):
        return np.array(
            [
                [
                    r["test_control"][key],
                    *[t[key] for t in r["test"]],
                    r["test"][r["selected"]][key],
                ]
                for r in rows
            ]
        )

    scores = matrix("score")
    out = {
        "deals": len(rows),
        "columns": [
            "ppo_control",
            *[f"trial_{k + 1}" for k in range(len(rows[0]["trials"]))],
            "picked",
        ],
        "avg_scores": scores.mean(0).tolist(),
        "first_rates": matrix("first_rate").mean(0).tolist(),
        "first_move_changed": sum(
            r["trials"][0]["plan"]["first"] != r["trials"][-1]["plan"]["first"]
            for r in rows
        ),
        "picked": dict(Counter(r["selected"] + 1 for r in rows)),
    }
    indices = np.random.default_rng(523).integers(len(rows), size=(5000, len(rows)))
    for label, column in [("second", 2), ("last", -2), ("picked", -1)]:
        diff = scores[:, column] - scores[:, 1]
        out[label + "_vs_first"] = {
            "delta": float(diff.mean()),
            "ci": np.quantile(diff[indices].mean(1), [0.025, 0.975]).tolist(),
            "improved": int((diff > 1e-10).sum()),
            "worse": int((diff < -1e-10).sum()),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "source", type=Path, help="directory with cases.json and plans.json"
    )
    parser.add_argument(
        "rollouts", type=Path, help="trusted local original rollout archive"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--calls", type=int, default=0, help="total request cap, zero for replay"
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--per-size", type=int, default=2)
    parser.add_argument("--include", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if not 2 <= args.rounds <= 5 or not 1 <= args.per_size <= 20 or args.calls < 0:
        parser.error("expected 2-5 rounds, 1-20 cases per size and nonnegative budget")
    args.out.mkdir(exist_ok=True, parents=True)

    def save(filename, x):
        (args.out / filename).write_text(json.dumps(x, ensure_ascii=False, indent=2))

    torch.set_num_threads(1)
    originals = torch.load(args.rollouts, map_location="cpu", weights_only=False)
    model, pool = load(args.checkpoint), load_league(args.checkpoint)
    cases, initial = [
        json.loads((args.source / f).read_text()) for f in ("cases.json", "plans.json")
    ]
    ids = choose(cases, initial, args.per_size, 911, args.include)
    branches, plans = zip(
        *(
            lock_branch(
                cases[i - 1], initial[i - 1], originals[cases[i - 1]["episode"]]
            )
            for i in ids
        ),
        strict=True,
    )
    advisor = Advisor(args.out / "api.jsonl", args.calls, build=build)
    baseline = controls(model, pool, originals, branches, 1, 8)
    rows = [
        {"id": i, "baseline": b["score"], "trials": []}
        for i, b in zip(ids, baseline, strict=True)
    ]
    for stage in range(1, args.rounds + 1):
        if stage > 1:
            requests = [
                proposal(b["case"], r["trials"], r["baseline"])
                for b, r in zip(branches, rows, strict=True)
            ]
            plans = advisor.get("window", requests, 4)
        trials = run_round(
            model, pool, originals, branches, plans, advisor, stage, 2, 4
        )
        for row, trial in zip(rows, trials, strict=True):
            row["trials"].append(trial)
        save("development.json", rows)
        print(
            "trial", stage, ids, round(fmean(t["score"] for t in trials), 4), flush=True
        )
    for row in rows:
        row["selected"] = pick(row["trials"])
        row["test"] = []
    save("frozen.json", rows)
    for row, v in zip(
        rows, controls(model, pool, originals, branches, 0, 16), strict=True
    ):
        row["test_control"] = v
    for k in range(args.rounds):
        fixed = [r["trials"][k]["plan"] for r in rows]
        trials = run_round(model, pool, originals, branches, fixed, advisor, 0, 4, 4)
        for row, t in zip(rows, trials, strict=True):
            row["test"].append(t)
        print(
            "held out", k + 1, round(fmean(t["score"] for t in trials), 4), flush=True
        )
    save("results.json", rows)
    stats = summarize(rows)
    # Includes historical requests when replaying the local log.
    stats["requests"] = advisor.calls
    save("summary.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
