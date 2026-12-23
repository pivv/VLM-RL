"""Measure action probabilities on the same held-out states for each policy."""

import argparse
import json
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti import load_policy
from experiments.dalmuti_compare import DecisionEnv
from vlm_rl.envs.dalmuti import JESTER, PASS


def sample_states(count=400):
    rng = Random(374)
    groups = {k: [] for k in ("multi_lead", "voluntary_pass", "tax")}
    for i in range(1800):
        env = DecisionEnv(4 + i % 5)
        obs = env.reset(98700000 + i)
        while True:
            choices = obs.choices
            if choices[0].kind == "tax":
                groups["tax"].append(obs)
            elif choices[0] == PASS and len(choices) > 1:
                groups["voluntary_pass"].append(obs)
            elif not obs.table and any(
                a.kind == "play" and len(a.cards) > 1 for a in choices
            ):
                groups["multi_lead"].append(obs)
            outcome = env.step(rng.randrange(len(choices)))
            if outcome.done:
                break
            obs = outcome.observation
        if all(len(v) >= count for v in groups.values()):
            return {k: rng.sample(v, count) for k, v in groups.items()}
    raise ValueError("not enough eligible states")


@torch.inference_mode()
def evaluate(policy, groups):
    metrics = {
        "multi_lead": lambda a: len(a.cards) > 1,
        "voluntary_pass": lambda a: a == PASS,
    }
    results = {}
    for name, states in groups.items():
        values = []
        offered = []
        natural_sum = natural_count = 0.0
        for i in range(0, len(states), 32):
            batch = states[i : i + 32]
            logits, _ = policy(policy._inputs(batch))
            for obs, probs in zip(batch, logits.softmax(-1).tolist(), strict=True):
                if name == "tax":
                    # Conditional on a Jester in hand. Each decision contributes
                    # its probability of giving up at least one Jester.
                    if JESTER in obs.hand:
                        offered.append(
                            sum(
                                probs[j]
                                for j, a in enumerate(obs.choices)
                                if JESTER in a.cards
                            )
                        )
                    for j, action in enumerate(obs.choices):
                        natural = [r for r in action.cards if r != JESTER]
                        natural_count += probs[j] * len(natural)
                        natural_sum += probs[j] * sum(natural)
                    continue
                values.append(
                    sum(metrics[name](a) * probs[j] for j, a in enumerate(obs.choices))
                )
        if name == "tax":
            results["tax_natural_rank"] = (
                natural_sum / natural_count if natural_count else None
            )
            results["tax_with_jester"] = len(offered)
            results["give_jester_when_held"] = fmean(offered) if offered else None
        else:
            results[name] = fmean(values)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups = sample_states()
    for path in args.models:
        print(json.dumps({"policy": path, **evaluate(load_policy(path), groups)}))
