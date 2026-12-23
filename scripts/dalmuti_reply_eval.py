"""Pair a new Decoder arm with archived epsilon deals and unmasked reply probes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_reply_probe import inspect_replies
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from experiments.dalmuti_token_probe import ARCHIVE
from scripts.dalmuti_decoder_eval import METRICS, outcomes_for
from scripts.dalmuti_gate_eval import save, schedule, wait_for
from scripts.dalmuti_standings import paired_rows, standings


def evaluate(args, step, replica):
    torch.set_num_threads(1)
    ref = args.baseline / f"paired-{step:08d}"
    dest = args.root / ref.name
    path = wait_for(args.root / f"{args.arm}-{replica}/update-{step:08d}.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["seed"] != 200 + replica
        or checkpoint["update"] != step
        or checkpoint.get("exploration_epsilon") != 0.05
        or checkpoint["episodes"] != 10
        or checkpoint.get("reply_legality_coef", 0)
        != (0.05 if args.arm == "epsilon-reply" else 0)
        or checkpoint["league"].get("max_cards_opponent", False)
        != (args.arm == "epsilon-max")
    ):
        raise ValueError(f"unexpected run {path}")
    model = load(path)
    base = load(args.baseline / f"epsilon-{replica}" / path.name)
    if model.config != base.config or model.towers.gate.ready:
        raise ValueError("expected the same autonomous Decoder")
    probe = dest / f"probe-{replica}.json"
    if not probe.exists():
        obs = Random(417).sample(held_out(ARCHIVE)["response"], 1024)
        save(
            probe,
            {
                name: inspect_replies(m, obs)
                for name, m in (("epsilon", base), (args.arm, model))
            },
        )
    league = load_league(json.loads((ref / "summary.json").read_text())["league"])
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    for shard in range(3):
        target = dest / f"eval-{replica}-{shard}.json"
        if target.exists():
            continue
        rows = json.loads((ref / target.name).read_text())
        data = play_deals({args.arm: model}, league, schedule(rows), 50)
        for row, (score, _) in zip(rows, data[args.arm]["outcomes"], strict=True):
            n = row["players"]
            row["arms"] = {
                "epsilon": row["arms"]["epsilon"],
                args.arm: {"place": n - round((n - 1) * score)},
            }
        save(target, rows)


def summarize(folder, reference, arm):
    rows = paired_rows(folder)
    if len(rows) != 2700 or schedule(rows) != schedule(paired_rows(reference)):
        raise ValueError("incomplete or unmatched evaluation")
    data = outcomes_for(rows, ("epsilon", arm))
    probes = [json.loads((folder / f"probe-{i}.json").read_text()) for i in range(1, 4)]
    return {
        "league": json.loads((reference / "summary.json").read_text())["league"],
        "training_deals_per_seed": 10 * int(folder.name.split("-")[1]),
        "all": standings(rows),
        "by_seed": {200 + i: standings(paired_rows(folder, (i,))) for i in (1, 2, 3)},
        "minus_epsilon": paired(data[arm], data["epsilon"], metrics=METRICS),
        "unmasked": {
            name: {
                key: fmean(p[name][key]["rate"] for p in probes)
                for key in probes[0][name]
            }
            for name in data
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, default=Path("runs/dalmuti-epsilon"))
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-reply"))
    p.add_argument(
        "--arm", choices=("epsilon-reply", "epsilon-max"), default="epsilon-reply"
    )
    p.add_argument("--steps", type=int, nargs="+", default=[20, 80, 160, 320, 600])
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for step in args.steps:
            folder = args.root / f"paired-{step:08d}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "summary.json").exists():
                continue
            jobs = [pool.submit(evaluate, args, step, i) for i in range(1, 4)]
            for job in jobs:
                job.result()
            result = summarize(folder, args.baseline / folder.name, args.arm)
            save(folder / "summary.json", result)
            print(step, result["all"], result["unmasked"], flush=True)


if __name__ == "__main__":
    main()
