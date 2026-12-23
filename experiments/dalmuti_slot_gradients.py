"""Measure slot gradients on fresh deals or by replaying a saved PPO interval."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_goal_eval import load, load_league
from experiments.dalmuti_rank_eval import SLOT_ARMS
from vlm_rl import ppo


def gradients(model, paths):
    """Separate the actor (including entropy) and weighted value loss before clipping."""
    cfg = ppo.PPO(gamma=1.0)
    terms = ppo.terms(model, paths, cfg)
    slots = model.gated.slots
    actor = torch.autograd.grad(
        terms.actor - cfg.entropy_coef * terms.entropy, slots, retain_graph=True
    )[0].flatten()
    value = torch.autograd.grad(cfg.value_coef * terms.critic, slots)[0].flatten()
    return {
        "actor_norm": actor.norm().item(),
        "value_norm": value.norm().item(),
        "ratio": (value.norm() / actor.norm()).item(),
        "cosine": torch.cosine_similarity(actor, value, dim=0).item(),
        "decisions": sum(len(path.steps) for path in paths),
    }


def replay_interval(previous, target):
    """Recreate the first epoch of each recorded PPO batch, checking the final weights."""
    start = torch.load(previous, map_location="cpu", weights_only=True)
    end = torch.load(target, map_location="cpu", weights_only=True)
    model, league = load(previous), load_league(previous)
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(start["optimizer"])
    torch.set_rng_state(start["rng"])
    rows = []
    for u in range(start["update"] + 1, end["update"] + 1):
        count = start["episodes"]
        offset = (u - 1) * count
        paths = collect(model, start["seed"] + offset, count, offset, True, league)
        rows.append({"update": u, **gradients(model, paths)})
        update_policy(model, opt, paths, start["microbatch"])
        if u % start["league"]["interval"] == 0:
            league.publish(u, model)
    torch.testing.assert_close(model.state_dict(), end["model"], rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), end["rng"], rtol=0, atol=0)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-gated-scratch"))
    p.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--update", type=int, default=600)
    p.add_argument(
        "--replay", action="store_true", help="verify the previous checkpoint interval"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    report = {}
    for key in SLOT_ARMS:
        path = args.root / f"{key}-{args.seed}" / f"update-{args.update:08d}.pt"
        if args.replay:
            previous = max(p for p in path.parent.glob("update-*.pt") if p < path)
            report[key] = replay_interval(previous, path)
            print(args.seed, key, "reproduced", path.name, flush=True)
            continue
        model, league = load(path), load_league(path)
        rows = []
        for i in range(10):
            seed = 2**44 + 1000 * args.seed + 10 * i
            torch.manual_seed(seed)
            paths = collect(model, seed, 10, skip_passes=True, league=league)
            rows.append(gradients(model, paths))
        report[key] = rows
        print(args.seed, key, median(row["ratio"] for row in rows), flush=True)
    out = args.root / f"cross-{args.update:08d}"
    out.mkdir(exist_ok=True)
    prefix = "replayed-gradients" if args.replay else "gradients"
    (out / f"{prefix}-{args.seed}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
