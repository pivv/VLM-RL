"""Replay the exact Sampling evaluation schedules with the submission decoder."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_preferences import aggregate
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from scripts.dalmuti_gate_eval import STEPS, save, schedule, wait_for
from scripts.dalmuti_standings import paired_rows, standings

METRICS = ("score", "first", "mean", "last")


def reference(root, baseline, step):
    # Later checkpoints replay both policies on the original 6,000-deal schedule.
    if step > STEPS[-1]:
        return root / f"paired-{STEPS[-1]:08d}"
    return baseline / f"paired-{step or STEPS[0]:08d}"


def evaluate(root, baseline, step, replica):
    torch.set_num_threads(1)
    checkpoint = f"update-{step:08d}.pt"
    path = wait_for(root / f"decoder-{replica}" / checkpoint)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sample_path = baseline / f"sample-{replica}" / checkpoint
    ref = torch.load(
        wait_for(sample_path),
        map_location="cpu",
        weights_only=True,
    )
    if ck["attention"] != {**ref["attention"], "decoder_layers": 2}:
        raise ValueError(f"expected the matched submission decoder at {path}")
    for key in (
        "seed",
        "update",
        "episodes",
        "microbatch",
        "opponents",
        "invalid_coef",
    ):
        if ck[key] != ref[key]:
            raise ValueError(f"unmatched {key} for {path}")
    model = load(path)
    if (
        model.towers.gate.ready
        or ck["seed"] != 200 + replica
        or ck["update"] != step
        or ck["episodes"] != 10
    ):
        raise ValueError(f"unexpected run at {path}")
    models = {"decoder": model}
    if step == 0 or step > STEPS[-1]:
        models["sample"] = load(sample_path)
        if models["sample"].towers.gate.ready:
            raise ValueError("expected autonomous sampling checkpoint")
    if step == 0:
        # No historical 0-deal standings. Replay both initial policies, using
        # only the schedule and opponent pool from the first saved evaluation.
        for k, v in model.state_dict().items():
            if not k.startswith("decoder.") and not torch.equal(v, ref["model"][k]):
                raise ValueError(f"initial weights differ at {k}")
    dest = root / f"paired-{step:08d}"
    source = reference(root, baseline, step)
    report = json.loads((source / "summary.json").read_text())
    league = load_league(report["league"])
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    for shard in range(3):
        target = dest / f"eval-{replica}-{shard}.json"
        trace = dest / f"moves-{replica}-{shard}.json"
        sample_trace = dest / f"sample-moves-{replica}-{shard}.json"
        if (
            target.exists()
            and trace.exists()
            and (step <= STEPS[-1] or sample_trace.exists())
        ):
            continue
        rows = json.loads((source / target.name).read_text())
        if len(rows) != 300:
            raise ValueError("incomplete reference schedule")
        moves = {name: [] for name in models}

        def record(name, observations, indices, moves=moves):
            for obs, i in zip(observations, indices, strict=True):
                action = obs.choices[i]
                if action.kind in ("pass", "play") and len(obs.choices) > 1:
                    moves[name].append((obs.hand, obs.table, action.cards))

        result = play_deals(models, league, schedule(rows), 50, on_moves=record)
        if "sample" in models:
            for r in rows:
                r["arms"] = {}
        for name in models:
            for r, (score, _) in zip(rows, result[name]["outcomes"], strict=True):
                n = r["players"]
                r["arms"][name] = {"place": n - round((n - 1) * score)}
        save(trace, moves["decoder"])
        if step > STEPS[-1]:
            save(sample_trace, moves["sample"])
        save(target, rows)
        print("finished", target, flush=True)


def outcomes_for(rows, arms=("sample", "decoder")):
    # Keep raw rank alongside the score normalized by table size. PPO rewards
    # players - place, so a negative rank difference means a higher return.
    outcomes = {}
    for name in arms:
        values = []
        for row in rows:
            n = row["players"]
            place = row["arms"][name]["place"]
            values.append(((n - place) / (n - 1), place == 1, place, place == n))
        outcomes[name] = {"outcomes": values}
    return outcomes


def moves_for(dest, prefix):
    return aggregate(
        [
            move
            for p in sorted(dest.glob(f"{prefix}-*-*.json"))
            for move in json.loads(p.read_text())
        ]
    )


def summarize(dest, source, step):
    rows = paired_rows(dest)
    previous = paired_rows(source)
    if len(rows) != 2700 or len({r["seed"] for r in rows}) != 2700:
        raise ValueError("expected 2,700 distinct paired deals")
    if schedule(rows) != schedule(previous):
        raise ValueError("unmatched reference schedule")
    report = json.loads((source / "summary.json").read_text())
    outcomes = outcomes_for(rows)
    summary = {
        "training_deals_per_seed": 10 * step,
        "league": report["league"],
        "all": standings(rows),
        "by_seed": {200 + i: standings(paired_rows(dest, (i,))) for i in (1, 2, 3)},
        "by_players": {
            n: standings([r for r in rows if r["players"] == n]) for n in range(4, 9)
        },
        "decoder_minus_sample": paired(
            outcomes["decoder"], outcomes["sample"], metrics=METRICS
        ),
        "decoder_moves": moves_for(dest, "moves"),
    }
    if step > STEPS[-1]:
        prior = outcomes_for(previous)
        summary["change_from_6000"] = {
            arm: paired(outcomes[arm], prior[arm], metrics=METRICS) for arm in outcomes
        }
        summary["sample_moves"] = moves_for(dest, "sample-moves")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-decoder"))
    p.add_argument("--baseline", type=Path, default=Path("runs/dalmuti-sampling"))
    p.add_argument("--steps", type=int, nargs="+", default=STEPS)
    args = p.parse_args()
    if any(s not in (0, *STEPS) and (s <= STEPS[-1] or s % 20) for s in args.steps):
        p.error("use a saved evaluation step or a multiple of 20 beyond 600")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for step in args.steps:
            dest = args.root / f"paired-{step:08d}"
            dest.mkdir(parents=True, exist_ok=True)
            tasks = [
                pool.submit(evaluate, args.root, args.baseline, step, i)
                for i in (1, 2, 3)
            ]
            for task in tasks:
                task.result()
            source = reference(args.root, args.baseline, step)
            report = summarize(dest, source, step)
            save(dest / "summary.json", report)
            print(step, report["all"], report["decoder_minus_sample"], flush=True)


if __name__ == "__main__":
    main()
