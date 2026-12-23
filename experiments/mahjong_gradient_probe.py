"""Compare loss gradients on the frozen Mahjong PPO encoder before any optimizer step."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.mahjong_mixed import load
from experiments.mahjong_ppo import play
from vlm_rl import ppo
from vlm_rl.envs.mahjong import open_yaku, opponents

TASKS = ("actor", "critic", "opponents", "open")


def gradient_rows(policy, paths, supervision, params, rng, cfg, train):
    """Same masks and loss weights as minibatch_update; keep the snapshot fixed."""
    steps = [s for path in paths for s in path.steps]
    n = len(steps)
    size = train["minibatch"]
    ignored = np.full(opponents.TARGET_SHAPE, -1, dtype=np.int8)
    old = torch.tensor([s.log_prob for s in steps])
    adv = old.new_tensor([a for path in paths for a in ppo.gae(path, cfg)])
    targets = adv + old.new_tensor([s.value for s in steps])
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    for ix in torch.randperm(n, generator=rng).tensor_split((n + size - 1) // size):
        batch = [steps[i] for i in ix.tolist()]
        obs = [s.obs for s in batch]
        logits, v, defense, calls = policy(
            policy._inputs(obs), predictions=True, call_predictions=True
        )
        dist = Categorical(logits=logits)
        logp = dist.log_prob(torch.tensor([s.action for s in batch]))
        terms = ppo.clipped_terms(
            logp, v, dist.entropy(), old[ix], adv[ix], targets[ix], cfg
        )
        opponent_losses = opponents.losses(
            defense, [supervision.get(id(o), ignored) for o in obs]
        )
        call_losses = open_yaku.losses(
            calls, [supervision.get(("open", id(o))) for o in obs]
        )
        losses = (
            terms.actor - cfg.entropy_coef * terms.entropy,
            cfg.value_coef * terms.critic,
            train["opponent_aux"] * sum(opponent_losses.values()),
            train["call_aux"] * sum(call_losses.values()),
        )
        gradients = []
        for i, term in enumerate(losses):
            g = torch.autograd.grad(term, params, retain_graph=i < len(losses) - 1)
            gradients.append(torch.cat([v.flatten() for v in g]))
        yield len(batch), torch.stack(gradients)


def summarize(rows):
    g = torch.stack(rows).double()
    norm = g.norm(dim=-1)
    result = {
        "batches": len(rows),
        "median_norm": dict(zip(TASKS, np.median(norm.numpy(), axis=0).tolist())),
    }
    for i, j in combinations(range(len(TASKS)), 2):
        denom = norm[:, i] * norm[:, j]
        valid = denom > 0
        if not valid.any():
            continue
        cos = ((g[:, i] * g[:, j]).sum(-1)[valid] / denom[valid]).numpy()
        result[f"{TASKS[i]}_{TASKS[j]}"] = {
            "valid": len(cos),
            "mean_cos": float(np.mean(cos)),
            "median_cos": float(np.median(cos)),
            "negative_fraction": float((cos < 0).mean()),
        }
    return result


def measure(checkpoint, start, batches):
    train = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    if train.get("architecture", "shared") != "shared":
        raise ValueError("gradient comparison requires a shared encoder")
    if not (train["minibatch"] and train["opponent_aux"] and train["call_aux"]):
        raise ValueError("expected minibatch PPO with both auxiliary losses")
    if not train["long"] or not train["round_rewards"]:
        raise ValueError("expected hanchan with round-by-round rewards")
    count = train["batch"]
    if max(start, train["seed"]) < min(
        start + batches * count, train["seed"] + train["updates"] * count
    ):
        raise ValueError("use held-out wall seeds")
    cfg = ppo.PPO(gamma=1.0, gae_lambda=train["gae_lambda"])
    rng = torch.Generator().manual_seed(start)
    policy = load(checkpoint)
    params = list(policy.encoder.requires_grad_(True).parameters())
    minis, whole = [], []
    total = 0
    for i in range(batches):
        labels = {}
        seed = start + i * count
        paths, _ = play(
            policy,
            range(seed, seed + count),
            game_type=169,
            round_rewards=True,
            supervision=labels,
        )
        weighted, n = 0, 0
        for size, g in gradient_rows(policy, paths, labels, params, rng, cfg, train):
            weighted = weighted + size * g
            n += size
            minis.append(g)
        whole.append(weighted / n)
        total += n
    return {
        "checkpoint": str(checkpoint),
        "start": start,
        "games": batches * count,
        "decisions": total,
        "minibatch": summarize(minis),
        "rollout_batch": summarize(whole),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=1000230000)
    parser.add_argument("--batches", type=int, default=4)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("expected positive batch count")
    torch.set_num_threads(1)
    print(json.dumps(measure(**vars(args)), indent=2, allow_nan=False))
