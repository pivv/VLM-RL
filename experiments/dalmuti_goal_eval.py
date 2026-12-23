"""Held-out paired games. Test selecting, fixing, and resampling deal goals."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from experiments.dalmuti import load_policy
from experiments.dalmuti_goals import Manager
from experiments.dalmuti_league import League
from experiments.dalmuti_match import matches, stats


def load(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not checkpoint.get("goals"):
        return load_policy(path, device)
    model = Manager(checkpoint["attention"], checkpoint["goals"])
    model.load_state_dict(checkpoint["model"])
    return model.eval().to(device)


def load_league(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True).get("league")
    if not state:
        raise ValueError("evaluation requires a checkpoint with league snapshots")
    pool = League(
        state["capacity"], max_cards_opponent=state.get("max_cards_opponent", False)
    )
    pool.load_models(state["models"], load(path, device))
    return pool


def probabilities(policy, observations):
    logits, _ = policy(policy._inputs(observations))
    return logits.softmax(-1)


class Sampler:
    """Per-table RNGs keep comparisons paired as games end at different times."""

    def __init__(self, model, mode, seeds):
        self.model = model
        self.mode = mode
        self.actions = [Random(seed ^ 0x12345) for seed in seeds]
        self.strategies = [Random(seed ^ 0xFEDCB) for seed in seeds]
        self.priors = {}
        self.selected = {}
        self.probes = {}
        self.large_available = 0
        self.large_taken = 0

    def __call__(self, indices, obs):
        actor = self.model
        states = obs
        if isinstance(actor, Manager):
            new = [
                ((i, o.hand_number), o)
                for i, o in zip(indices, obs, strict=True)
                if (i, o.hand_number) not in self.priors
            ]
            if new:
                priors = probabilities(actor, [o for _, o in new]).tolist()
                for (i, _), p in zip(new, priors, strict=True):
                    self.priors[i] = p
            states = []
            for i, o in zip(indices, obs, strict=True):
                key = i, o.hand_number
                if key not in self.selected or self.mode == "resample":
                    p = self.priors[key]
                    if self.mode == "uniform":
                        p = [1.0] * len(p)
                    self.selected[key] = self.strategies[i].choices(range(len(p)), p)[0]
                states.append((o, self.selected[key]))
            actor = actor.worker
        if hasattr(actor, "sampled_logits"):
            logits = actor.sampled_logits(states, [self.strategies[i] for i in indices])
            moves = logits.softmax(-1).tolist()
        else:
            moves = probabilities(actor, states).tolist()
        actions = []
        for i, o, p in zip(indices, obs, moves, strict=True):
            a = self.actions[i].choices(range(len(o.choices)), p[: len(o.choices)])[0]
            actions.append(a)
            if o.choices[0].kind in ("pass", "play"):
                self.probes.setdefault((i, o.hand_number), o)
                self.large_available += any(len(c.cards) >= 4 for c in o.choices)
                self.large_taken += len(o.choices[a].cards) >= 4
        return actions


@torch.no_grad()
def effect(model, obs):
    """Hold observation fixed and intervene on g. No sampled action noise."""
    count = model.actor.out_features
    tv, changed = [], []
    width = max(1, 128 // count)
    for start in range(0, len(obs), width):
        rows = [(o, g) for o in obs[start : start + width] for g in range(count)]
        p = probabilities(model.worker, rows)
        p = p.view(len(rows) // count, count, -1)
        tv.extend((0.5 * (p - p.mean(1, keepdim=True)).abs().sum(-1).mean(-1)).tolist())
        top = p.argmax(-1)
        changed.extend((top != top[:, :1]).any(1).tolist())
    return {
        "states": len(obs),
        "mean_tv": float(np.mean(tv)),
        "argmax_changes": float(np.mean(changed)),
    }


def selection_effect(priors):
    """Separate preference for an ID from dependence on the opening position."""
    probs = torch.tensor(priors, dtype=torch.float64)
    avg = probs.mean(0, keepdim=True)
    return {
        "deals": len(priors),
        "mean_tv_from_marginal": float((probs - avg).abs().sum(1).mean() / 2),
        "max_marginal": float(avg.max()),
        "distinct_top_ids": int(probs.argmax(1).unique().numel()),
    }


@torch.inference_mode()
def evaluate(model, bot, mode, series, batch=50, seed=2**49, hands=1):
    if mode not in ("policy", "uniform", "resample") or (
        mode != "policy" and not isinstance(model, Manager)
    ):
        raise ValueError("invalid policy mode")
    tables, probes, priors = [], [], []
    offered = taken = 0
    for i in range(0, series, batch):
        deals = [
            (seed + j, 4 + j % 5, (j // 5) % (4 + j % 5))
            for j in range(i, min(i + batch, series))
        ]
        agent = Sampler(model, mode, [s for s, _, _ in deals])
        tables.extend(matches(model, bot, deals, hands, decide=agent))
        offered += agent.large_available
        taken += agent.large_taken
        if mode == "policy" and isinstance(model, Manager):
            probes.extend(agent.probes.values())
            priors.extend(agent.priors.values())
    # Re-sample whole series, since a finish changes the next hand's social ranks.
    values = [
        [
            fmean((t.game.players - p) / (t.game.players - 1) for p in t.places[1:]),
            fmean(p == 1 for p in t.places[1:]),
        ]
        for t in tables
    ]
    summary = stats(tables)
    summary.update(large_available=offered, large_taken=taken)
    if probes:
        summary["goal_effect"] = effect(model, probes[:500])
        summary["selection_effect"] = selection_effect(priors)
    return {"summary": summary, "outcomes": values}


def paired(a, b, *, metrics=("score", "first")):
    diff = np.asarray(a["outcomes"]) - np.asarray(b["outcomes"])
    rng = np.random.default_rng(72)
    means = np.array(
        [diff[rng.integers(len(diff), size=len(diff))].mean(0) for _ in range(2000)]
    )
    return {
        k: {
            "delta": float(diff[:, i].mean()),
            "ci": np.quantile(means[:, i], [0.025, 0.975]).tolist(),
        }
        for i, k in enumerate(metrics)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("goals", type=Path)
    opponents = p.add_mutually_exclusive_group()
    opponents.add_argument("--opponent", type=Path)
    opponents.add_argument("--opponent-pool", type=Path)
    p.add_argument("--hands", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--series", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2**49)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    if min(args.series, args.threads, args.hands, args.batch) < 1:
        p.error("use positive counts")
    torch.set_num_threads(args.threads)
    bot = load(args.opponent, args.device) if args.opponent else None
    if args.opponent_pool:
        bot = load_league(args.opponent_pool, args.device)
    base = load(args.base, args.device)
    goal = load(args.goals, args.device)
    if isinstance(base, Manager) or not isinstance(goal, Manager):
        p.error("pass the plain PPO checkpoint first, then the manager checkpoint")
    results = {}
    models = {"base": (base, "policy"), "manager": (goal, "policy")}
    if args.controls:
        models.update(uniform=(goal, "uniform"), resample=(goal, "resample"))
    for key, (model, mode) in models.items():
        results[key] = evaluate(
            model,
            bot,
            mode,
            args.series,
            batch=args.batch,
            seed=args.seed,
            hands=args.hands,
        )
        print(key, json.dumps(results[key]["summary"]), flush=True)
    delta = {
        key: paired(results["manager"], r)
        for key, r in results.items()
        if key != "manager"
    }
    print(json.dumps(delta), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(
            {"settings": vars(args), "results": results, "manager_minus": delta},
            default=str,
        )
    )


if __name__ == "__main__":
    main()
