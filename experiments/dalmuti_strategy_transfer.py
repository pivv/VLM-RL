"""Exploratory action preferences on fresh PPO states similar to the admitted plans."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_goal_eval import Sampler, load, load_league, probabilities
from experiments.dalmuti_match import matches
from vlm_rl.envs.dalmuti import JESTER, PASS, Action


def opportunities(obs):
    """Observable proxies only. Do not feed these annotations into any policy."""
    if len(obs.choices) < 2 or obs.choices[0].kind not in ("pass", "play"):
        return
    counts = Counter(obs.hand)
    triples = [rank for rank in (10, 11, 12) if counts[rank] == 3]
    if not obs.table:
        weak = [rank for rank in (10, 11, 12) if counts[rank] >= 3]
        if weak and counts[JESTER]:
            rank = max(weak)
            yield "81_jester", Action("play", (rank,) * counts[rank] + (JESTER,))
        if triples:
            key = "57_two_triples" if len(triples) >= 2 else "57_one_triple"
            yield key, Action("play", (max(triples),) * 3)
    elif len(obs.table) == 1 and len(triples) >= 2:
        # A strong singleton can contest the lead without splitting a set.
        single = [r for r in (1, 2, 3) if counts[r] == 1 and r < obs.table[0]]
        if single:
            yield "57_contest", Action("play", (min(single),))
    elif len(obs.table) == 2 and all(
        a.cards[0] == a.cards[1] and counts[a.cards[0]] == 3 for a in obs.choices[1:]
    ):
        yield "85_pass", PASS


@torch.inference_mode()
def evaluate(models, opponents, count):
    groups = defaultdict(list)
    for start in range(0, count, 100):
        deals = [
            (2**52 + j, 4 + j % 5, (j // 5) % (4 + j % 5))
            for j in range(start, min(start + 100, count))
        ]
        sample = Sampler(models["ppo"], "policy", [s for s, _, _ in deals])
        seen = set()

        def decide(indices, observations, seen=seen, sample=sample):
            # Use the first opportunity of each type per deal, for all policies.
            for i, o in zip(indices, observations, strict=True):
                for key, action in opportunities(o):
                    if (key, i) not in seen:
                        seen.add((key, i))
                        groups[key].append((o, o.choices.index(action)))
            return sample(indices, observations)

        matches(None, opponents, deals, 1, decide=decide)
        print(start + len(deals), {k: len(g) for k, g in groups.items()}, flush=True)
    result = {}
    for key, group in groups.items():
        means = {}
        for arm, model in models.items():
            values = []
            for offset in range(0, len(group), 64):
                obs, actions = zip(*group[offset : offset + 64], strict=True)
                p = probabilities(model, obs)
                values.extend(p[range(len(obs)), actions].tolist())
            means[arm] = fmean(values)
        result[key] = {"deals": len(group), "mean_probability": means}
    return {"games": count, "opportunities": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opponents", type=Path)
    p.add_argument("--games", type=int, default=1000)
    args = p.parse_args()
    if args.games < 1:
        p.error("positive deal count required")
    torch.set_num_threads(1)
    models = {
        "ppo": load(args.out / "ppo/ppo.pt"),
        **{
            arm: load(args.out / arm / "model.pt")
            for arm in ("retention", "initial", "reviewed")
        },
    }
    report = evaluate(models, load_league(args.opponents), args.games)
    (args.out / "strategy-transfer.json").write_text(json.dumps(report, indent=2))
