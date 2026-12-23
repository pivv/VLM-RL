"""Evaluate epsilon-only vs epsilon + FiLM on the Decoder's recorded league deals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_preferences import aggregate
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from scripts.dalmuti_decoder_eval import METRICS, outcomes_for
from scripts.dalmuti_gate_eval import save, schedule, wait_for
from scripts.dalmuti_standings import paired_rows, standings

ARMS = ("epsilon", "epsilon-film")
STEPS = (20, 80, 160, 320, 600, 1200, 1800, 2400, 2700, 3000)


def matched_models(root, source, step, replica):
    checkpoint = f"update-{step:08d}.pt"
    base = torch.load(source / f"decoder-{replica}" / checkpoint, weights_only=True)
    models = {}
    for arm in ARMS:
        path = wait_for(root / f"{arm}-{replica}" / checkpoint)
        ck = torch.load(path, weights_only=True)
        cfg = base["attention"].copy()
        if arm == "epsilon-film":
            cfg["strategy_film"] = True
        if (
            ck["attention"] != cfg
            or ck.get("exploration_epsilon") != 0.05
            or ck["seed"] != 200 + replica
            or ck["update"] != step
            or "film_from" in ck
        ):
            raise ValueError(f"unexpected experiment at {path}")
        for key in (
            "seed",
            "episodes",
            "update",
            "microbatch",
            "opponents",
            "invalid_coef",
        ):
            if ck[key] != base[key]:
                raise ValueError(f"unmatched {key} at {path}")
        models[arm] = load(path)
        if models[arm].towers.gate.ready:
            raise ValueError("expected autonomous policy")
    return models


def evaluate(root, source, step, replica):
    torch.set_num_threads(1)
    dest = root / f"paired-{step:08d}"
    ref = source / dest.name
    models = matched_models(root, source, step, replica)
    league = load_league(json.loads((ref / "summary.json").read_text())["league"])
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    for shard in range(3):
        target = dest / f"eval-{replica}-{shard}.json"
        trace = dest / f"moves-{replica}-{shard}.json"
        if target.exists() and trace.exists():
            continue
        rows = json.loads((ref / target.name).read_text())
        moves = {arm: [] for arm in models}

        def record(name, observations, indices, moves=moves):
            for obs, i in zip(observations, indices, strict=True):
                action = obs.choices[i]
                if action.kind in ("pass", "play") and len(obs.choices) > 1:
                    moves[name].append((obs.hand, obs.table, action.cards))

        results = play_deals(models, league, schedule(rows), 50, on_moves=record)
        for row in rows:
            row["arms"] = {"decoder": row["arms"]["decoder"]}
        for name in models:
            for row, (score, _) in zip(rows, results[name]["outcomes"], strict=True):
                n = row["players"]
                row["arms"][name] = {"place": n - round((n - 1) * score)}
        save(trace, moves)
        save(target, rows)
        print("finished", target, flush=True)


def summarize(dest, ref, step):
    rows = paired_rows(dest)
    if len(rows) != 2700 or schedule(rows) != schedule(paired_rows(ref)):
        raise ValueError("expected 2,700 paired reference deals")
    outcomes = outcomes_for(rows, ("decoder", *ARMS))
    traces = [json.loads(p.read_text()) for p in sorted(dest.glob("moves-*-*.json"))]
    baseline = json.loads((ref / "summary.json").read_text())
    return {
        "training_deals_per_seed": 10 * step,
        "league": baseline["league"],
        "all": standings(rows),
        "by_seed": {200 + i: standings(paired_rows(dest, (i,))) for i in (1, 2, 3)},
        "by_players": {
            n: standings([r for r in rows if r["players"] == n]) for n in range(4, 9)
        },
        "film_minus_epsilon": paired(
            outcomes["epsilon-film"], outcomes["epsilon"], metrics=METRICS
        ),
        "epsilon_minus_decoder": paired(
            outcomes["epsilon"], outcomes["decoder"], metrics=METRICS
        ),
        "moves": {"decoder": baseline["decoder_moves"]}
        | {arm: aggregate([m for trace in traces for m in trace[arm]]) for arm in ARMS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-epsilon"))
    p.add_argument("--source", type=Path, default=Path("runs/dalmuti-decoder"))
    p.add_argument("--steps", type=int, nargs="+", default=STEPS)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for step in args.steps:
            dest = args.root / f"paired-{step:08d}"
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / "summary.json").exists():
                continue
            tasks = [
                pool.submit(evaluate, args.root, args.source, step, i)
                for i in (1, 2, 3)
            ]
            for task in tasks:
                task.result()
            report = summarize(dest, args.source / dest.name, step)
            save(dest / "summary.json", report)
            print(step, report["all"], report["film_minus_epsilon"], flush=True)


if __name__ == "__main__":
    main()
