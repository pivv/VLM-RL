"""Measure decision lengths and value-trigger coverage on autonomous rollouts."""

import argparse
import json
from collections import Counter

import torch

from vlm_rl.envs.blackjack import DOUBLE, SPLIT, Blackjack
from vlm_rl.intervention import Trigger
from vlm_rl.rollout import collect_many

from .policy import WagerTransformer


def measure(policy, count, seed):
    lengths = Counter()
    coverage = Counter()
    opportunities = Counter()
    for offset in range(0, count, 512):
        end = min(count, offset + 512)
        batch = collect_many(Blackjack, policy, range(seed + offset, seed + end), 96)
        for original in batch:
            steps = original.rollout.steps
            assert original.rollout.terminated
            lengths[sum(len(s.obs.legal) > 1 for s in steps)] += 1
            for name, action in [("double_down", DOUBLE), ("split", SPLIT)]:
                opportunities[name] += any(action in s.obs.legal for s in steps)
            for metric, window in [("value", 1), ("value", 2), ("gap", 1)]:
                trigger = Trigger(
                    0.5,
                    0.1,
                    (window,),
                    warmup_updates=0,
                    metric=metric,
                    eligible=lambda obs, k: len(obs.legal) > 1,
                )
                if trigger.select([original], update=0):
                    coverage[f"{metric}_{window}"] += 1
    return {
        "rounds": count,
        "decisions_per_round": dict(sorted(lengths.items())),
        "rounds_with_opportunity": opportunities,
        "rounds_with_candidate": coverage,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1000012)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("rules") != "standard":
            parser.error("expected a standard blackjack checkpoint")
        policy = WagerTransformer(causal=data["architecture"] == "causal")
        policy.load_state_dict(data["state"])
        torch.manual_seed(args.seed)
        print(
            json.dumps(
                {"path": path, **measure(policy.eval(), args.episodes, args.seed)}
            )
        )
