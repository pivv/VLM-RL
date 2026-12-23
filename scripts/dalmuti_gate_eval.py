"""Replay the held-out Split tables for STE and sampled PPO using the same league."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from scripts.dalmuti_standings import paired_rows, standings

STEPS = (20, 80, 160, 320, 480, 600)


def wait_for(path):
    deadline = time.monotonic() + 10800
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(5)
    return path


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def schedule(rows):
    return [(r["seed"], r["players"], r["start"] - 1) for r in rows]


def evaluate(args, step, replica):
    torch.set_num_threads(1)
    path = wait_for(args.root / f"sample-{replica}/update-{step:08d}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["seed"], ck["update"], ck["episodes"]) != (200 + replica, step, 10):
        raise ValueError(f"unexpected run at {path}")
    model = load(path)
    if model.config["context"] != "sample" or model.towers.gate.ready:
        raise ValueError("expected autonomous sampling checkpoint")
    ste_path = wait_for(args.ste / f"ste-{replica}/update-{step:08d}.pt")
    ste_ck = torch.load(ste_path, map_location="cpu", weights_only=True)
    for key in (
        "seed",
        "episodes",
        "update",
        "opponents",
        "invalid_coef",
        "microbatch",
    ):
        if ck[key] != ste_ck[key]:
            raise ValueError(f"unmatched {key} for {path} and {ste_path}")
    ste_model = load(ste_path)
    if (
        ste_model.config != {**model.config, "context": "ste"}
        or ste_model.towers.gate.ready
    ):
        raise ValueError("expected matching autonomous STE checkpoint")
    league = load_league(args.league)
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    dest = args.root / f"paired-{step:08d}"
    ref = args.split / f"dual-{step:08d}"
    cached = args.ste / f"paired-{step:08d}"
    for j in range(3):
        target = dest / f"eval-{replica}-{j}.json"
        if target.exists():
            continue
        rows = json.loads((ref / target.name).read_text())
        best = json.loads((args.split / "dual-00000600" / target.name).read_text())
        deals = schedule(rows)
        if len(deals) != 300 or deals != schedule(best):
            raise ValueError("Split deal schedule mismatch")
        models = {"sample": model}
        cached_ste = None
        if args.use_cached_ste:
            folder = args.ste.parent / cached.name if step == 20 else cached
            cached_ste = json.loads(wait_for(folder / target.name).read_text())
            if schedule(cached_ste) != deals:
                raise ValueError("STE deal schedule mismatch")
        else:
            models["ste"] = ste_model
        res = play_deals(models, league, deals, 50)
        for i, (r, prior) in enumerate(zip(rows, best, strict=True)):
            n = r["players"]
            r["arms"] = {
                "split": {"place": r["arms"]["split"]["place"]},
                "split_6000": {"place": prior["arms"]["split"]["place"]},
            }
            for name in models:
                score = res[name]["outcomes"][i][0]
                r["arms"][name] = {"place": n - round(score * (n - 1))}
            if cached_ste is not None:
                r["arms"]["ste"] = cached_ste[i]["arms"]["t1" if step == 20 else "ste"]
        save(target, rows)
        print("finished", target, flush=True)


def comparison(rows):
    outcomes = {}
    for key in ("ste", "sample", "split"):
        outcomes[key] = {
            "outcomes": [
                (
                    (r["players"] - r["arms"][key]["place"]) / (r["players"] - 1),
                    float(r["arms"][key]["place"] == 1),
                )
                for r in rows
            ]
        }
    # Paired intervals quantify deal variation conditional on these three seeds.
    return {
        f"{a}_minus_{b}": paired(outcomes[a], outcomes[b])
        for a, b in (("sample", "ste"), ("sample", "split"), ("ste", "split"))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/dalmuti-sampling"))
    parser.add_argument("--ste", type=Path, default=Path("runs/dalmuti-ste/t1"))
    parser.add_argument("--split", type=Path, default=Path("runs/dalmuti-dual"))
    parser.add_argument("--league", default="runs/league-ZQlWHu/split-32x2-128-700.pt")
    parser.add_argument(
        "--use-cached-ste",
        action="store_true",
        help="Reuse the existing same-league STE evaluation shards",
    )
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for step in STEPS:
            dest = args.root / f"paired-{step:08d}"
            dest.mkdir(parents=True, exist_ok=True)
            tasks = [pool.submit(evaluate, args, step, i) for i in (1, 2, 3)]
            for task in tasks:
                task.result()
            rows = paired_rows(dest)
            if len(rows) != 2700 or len({r["seed"] for r in rows}) != 2700:
                raise ValueError("expected 2,700 distinct held-out deals")
            report = {
                "training_deals_per_seed": 10 * step,
                "league": args.league,
                "all": standings(rows),
                "by_seed": {
                    s + 200: standings(paired_rows(dest, (s,))) for s in (1, 2, 3)
                },
                "by_players": {
                    n: standings([r for r in rows if r["players"] == n])
                    for n in range(4, 9)
                },
                "paired_deal_bootstrap": comparison(rows),
            }
            save(dest / "summary.json", report)
            print(step, report["all"], flush=True)


if __name__ == "__main__":
    main()
