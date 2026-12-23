"""Continue PPO with a fixed sequence of previously selected Astra prompts."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from vlm_rl.envs.blackjack import NAMES, Blackjack
from vlm_rl.intervention import Branch, Plan, Sampling, Segment, branch
from vlm_rl.ppo import PPO
from vlm_rl.rollout import collect, collect_many
from vlm_rl.training import Auxiliary, Batch, optimize

from .astra_evaluation import difference, plans
from .blackjack import evaluate
from .blackjack_plateau import load
from .selector_audit import write
from .wager_diagnostics import rollouts

CFG = PPO(gamma=1.0)
AUX = Auxiliary(
    alpha_actor=0.1, alpha_critic=0.05, alpha_entropy=0.001, beta_imitation=0.1
)


@dataclass(frozen=True, kw_only=True)
class Resampled(Branch):
    """Estimate first-action value across fresh draws, retaining independent PPO suffixes."""

    paired_gain: float
    paired_steps: int

    def advantage(self, gamma):
        if gamma != 1:
            raise ValueError("paired trials assume undiscounted blackjack profit")
        return self.paired_gain

    @property
    def env_steps(self):
        return super().env_steps + self.paired_steps


@torch.no_grad()
def replay(policy, item, start, repeats):
    row, request, action, _ = item

    # Reconstruct the snapshot and its public prefix without placing this replay in PPO.
    class Prefix:
        def __init__(self):
            self.history = iter(request.history)

        def act(self, obs):
            step = next(self.history, None)
            if step is None:
                return policy.act(obs)
            if step.obs != obs:
                raise ValueError("mismatched prefix")
            return step.action, step.log_prob, step.value

        def value(self, obs):
            return policy.value(obs)

    env = Blackjack()
    initial = int(row["seed"]) + 1000000 + 512 * int(row["batch"]) + int(row["episode"])
    b = len(request.history)
    original = collect(env, Prefix(), seed=initial, horizon=96, save_states=True)
    obs = original.rollout.steps[b].obs
    if obs != request.observation:
        raise ValueError("mismatched branch")
    result = branch(
        env,
        policy,
        lambda _: Plan((action,)),
        (original,),
        Segment(0, b, b + 1, 0.0),
        sampling=Sampling(controls=8, evaluations=8, training=2),
        seed=start,
    )
    if result.error:
        raise ValueError(result.error)
    if not repeats:
        return result, len(original.rollout.steps)
    seeds = range(start, start + repeats)
    control, c = rollouts(policy, obs, seeds, with_steps=True)
    guided, g = rollouts(policy, obs, seeds, action, with_steps=True)
    return Resampled(
        **vars(result), paired_gain=fmean(guided) - fmean(control), paired_steps=g + c
    ), len(original.rollout.steps)


def fit(directory, group, seed, mode, output, budget=0):
    policy = load(directory, 800)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    steps = updates = 0
    diagnostics = []
    while updates < len(group) or steps < budget:
        first = seed + 6000000 + updates * 512
        torch.manual_seed(first)
        originals = collect_many(Blackjack, policy, range(first, first + 512), 96)
        branches = ()
        if mode in ("standard", "resampled"):
            item = group[updates]
            result, replay_steps = replay(
                policy,
                item,
                2000000000 + seed * 1000 + updates * 1024,
                128 if mode == "resampled" else 0,
            )
            steps += replay_steps
            diagnostics.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "batch": updates,
                    "action": NAMES[item[2]],
                    "advantage": result.advantage(1.0),
                    "steps": result.env_steps,
                    "suffixes": len(result.training),
                }
            )
            branches = (result,)
        batch = Batch(originals, branches)
        steps += batch.env_steps
        optimize(policy, optimizer, batch, cfg=CFG, aux=AUX, epochs=4)
        updates += 1
    torch.save(
        {
            "rules": "standard",
            "architecture": "causal" if policy.causal else "encoder",
            "state": policy.state_dict(),
        },
        output / f"{mode}-{seed}.pt",
    )
    return policy, steps, updates, diagnostics


@torch.no_grad()
def codebook(policy):
    from vlm_rl.envs.blackjack import DOUBLE, SPLIT, SURRENDER

    from .wager_codebook import cases

    data = [(o, ev) for o, ev in cases() if SURRENDER in o.legal]
    logits, _ = policy(policy._inputs([o for o, _ in data]))
    result = {"correct": 0, "double": 0, "split": 0}
    for (_, ev), mode in zip(data, logits.argmax(-1).tolist(), strict=True):
        best = max(ev, key=ev.get)
        if ev[best] - ev[mode] < 1e-10:
            result["correct"] += 1
            result["double"] += int(best == DOUBLE)
            result["split"] += int(best == SPLIT)
    return result


@torch.no_grad()
def selected_accuracy(policy, group):
    # Check internalization, including whether previously correct decisions were lost.
    initial = [(row, req.observation) for row, req, _, _ in group if row["optimal"]]
    logits, _ = policy(policy._inputs([obs for _, obs in initial]))
    fixed = lost = 0
    for (row, _), a in zip(initial, logits.argmax(-1).tolist(), strict=True):
        old = row["mode"] == row["optimal"]
        new = NAMES[a] == row["optimal"]
        fixed += int(not old and new)
        lost += int(old and not new)
    return {"fixed": fixed, "lost": lost}


def trial(args):
    seed = args.seed
    group = plans(args.log)[seed]
    directory = args.root / f"plateau-{seed}"
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    weights = []
    budget = 0
    for mode in ("ppo", "standard", "resampled", "matched", "start"):
        if mode == "start":
            policy, steps, updates, log = load(directory, 800), 0, 0, []
        else:
            policy, steps, updates, log = fit(
                directory, group, seed, mode, output, budget if mode == "matched" else 0
            )
        if mode == "resampled":
            budget = steps
        weights.extend(log)
        start = seed + 8000000
        torch.manual_seed(start)
        scores = np.array(evaluate(Blackjack, policy, start, args.episodes, 96))
        if mode == "ppo":
            baseline = scores
        row = {
            "seed": seed,
            "mode": mode,
            "updates": updates,
            "steps": steps,
            "eval": len(scores),
            "positive": sum(r["advantage"] > 0 for r in log),
            **codebook(policy),
            **selected_accuracy(policy, group),
            **difference(baseline, scores),
        }
        print(row, flush=True)
        rows.append(row)
        np.save(output / f"{mode}-{seed}.npy", scores)
    write(output / f"transfer-{seed}.csv", rows)
    write(output / f"weights-{seed}.csv", weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=100000)
    p.add_argument("--output", type=Path, default=Path("runs/selected-test"))
    torch.set_num_threads(1)
    trial(p.parse_args())
