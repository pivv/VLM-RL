"""Observable handoff tests for the five reviewed deals, independent of exact moves."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_review_train import archive
from experiments.dalmuti_strategy_eval import AuditEnv, distribution, load_inputs


def milestone(case, start, obs):
    """Fixed evaluation proxies, never used as a reward or policy input.

    Return (reached, impossible). Stop early only when held cards can no
    longer reach the target or the explicit deadline has elapsed.
    """
    hand = obs.hand
    lead = not obs.table and bool(obs.choices)
    if case == 81:
        intact = hand.count(8) == 4
        return intact and 12 not in hand and lead, not intact
    if case == 57:
        target = (6, 7, 10, 11, 11, 11)
        intact = all(hand.count(c) >= target.count(c) for c in set(target))
        return hand == target and lead, not intact
    if case == 28:
        target = tuple(c for c in start.hand if c != 7)
        return hand == target, hand not in (start.hand, target)
    if case == 74:
        # Resolve a simultaneous opportunity and abort in favor of the deadline.
        late = any(s <= 6 for i, s in enumerate(obs.sizes) if i != obs.seat)
        opportunity = any(a.cards == (6, 6) for a in obs.choices) and bool(obs.table)
        lost = hand != start.hand or late
        return opportunity and not lost, lost
    if case == 85:
        opportunity = any(a.cards == (9,) or len(a.cards) == 3 for a in obs.choices)
        return hand == start.hand and opportunity, hand != start.hand
    raise ValueError("no observable test for this deal")


def rollout(case, env, root, model, seed):
    """Sample freely from the given policy, including after a successful handoff."""
    start = obs = env.restore(root, seed=seed)
    rng = Random(seed ^ 0x1B07)
    for _ in range(4):
        i = rng.choices(range(len(obs.choices)), distribution(model, obs))[0]
        result = env.step(i)
        obs = result.observation
        if result.done:
            break
        reached, lost = milestone(case, start, obs)
        if reached:
            if case != 57:
                return True, False
            # The accepted extension asks for one more play and a fresh lead.
            j = rng.choices(range(len(obs.choices)), distribution(model, obs))[0]
            after = env.step(j)
            return True, (
                not after.done
                and after.observation.hand == (6, 7, 10)
                and not after.observation.table
            )
        if lost:
            break
    return False, False


def compare(results):
    base = results["ppo"]
    return {
        arm: {
            "hits": sum(r),
            "gained_vs_ppo": sum(x and not y for x, y in zip(r, base, strict=True)),
            "lost_vs_ppo": sum(y and not x for x, y in zip(r, base, strict=True)),
        }
        for arm, r in results.items()
    }


def evaluate(args):
    models, pool, roots, _ = load_inputs(args)
    rows = archive(args.out / "training.pt")
    cases = {r["case"]: r["moves"][0].obs for r in rows}
    output = {"draws": args.draws, "cases": {}}
    for i, obs in cases.items():
        env = AuditEnv(pool, players=len(obs.order))
        if env.restore(roots[i]) != obs:
            raise ValueError("root mismatch")
        results = {}
        for arm in ("ppo", "retention", "initial", "reviewed"):
            results[arm] = [
                rollout(i, env, roots[i], models[arm], 2**39 + i * 2**20 + k)
                for k in range(args.draws)
            ]
        for j in range(2 if i == 57 else 1):
            key = f"{i}-extension" if j else str(i)
            row = compare({arm: [r[j] for r in rs] for arm, rs in results.items()})
            output["cases"][key] = row
            print(key, row, flush=True)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "rollouts", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--draws", type=int, default=1024)
    args = p.parse_args()
    if not 1 <= args.draws <= 2**20:
        p.error("draws must be in [1, 2**20]")
    torch.set_num_threads(1)
    report = evaluate(args)
    (args.out / "strategy-goals.json").write_text(json.dumps(report, indent=2))
