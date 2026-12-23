"""Matched PPO continuations for terminal reward or hand pooling ablations."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean, pstdev

import torch

from experiments.dalmuti_attention import HAND_POOL_MODES
from experiments.dalmuti_compare import LeagueDecisionEnv, update_policy
from experiments.dalmuti_goal_eval import load, load_league
from vlm_rl.rollout import collect_many

ARMS = ("base", "drop", "bottom", "matched")


def reward(n, start, place, arm):
    if not 1 <= place <= n or not 1 <= start <= n or arm not in ARMS:
        raise ValueError("invalid place or experiment")
    points = n - place
    if arm == "base":
        return float(points)
    if arm == "drop":
        return float(points - 5 * max(0, place - start))
    # Five extra points of penalty per place in the bottom two.
    tail = [x - 5 * max(0, 2 - x) for x in range(n)]
    if arm == "bottom":
        return float(tail[points])
    # Match the mean and SD under a uniform finish, separately for each table size.
    return fmean(range(n)) + (tail[points] - fmean(tail)) * pstdev(range(n)) / pstdev(
        tail
    )


class TrainingEnv(LeagueDecisionEnv):
    def reset(self, seed):
        self.initial_place = None
        return super().reset(seed)

    def _advance(self):
        if self.initial_place is None:
            self.initial_place = self._state.game.order.index(self.seat) + 1
        return super()._advance()


def training_path(rollout, start, arm):
    steps = rollout.steps
    if (
        not steps
        or not rollout.terminated
        or rollout.truncated
        or any(s.reward for s in steps[:-1])
    ):
        raise ValueError("expected one completed hand with only a terminal score")
    terminal = steps[-1]
    n = len(terminal.obs.order)
    place = n - int(terminal.reward)
    if terminal.reward != n - place:
        raise ValueError("expected integer placement points")
    last = replace(terminal, reward=reward(n, start, place, arm))
    return replace(rollout, steps=(*steps[:-1], last))


def attach_hand_pool(model, opt, mode):
    """Reuse Adam moments and settings, starting only the new projections at step 0."""
    if len(opt.param_groups) != 1:
        raise ValueError("expected one Adam group")
    group = opt.param_groups[0]
    model.add_hand_pool(mode)
    for head in (model.actor_hand, model.critic_hand):
        if head is not None:
            group["params"].extend(head.parameters())


def train(args):
    state = torch.load(args.source, weights_only=True, map_location="cpu")
    model = load(args.source)
    pool = load_league(args.source)
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(state["optimizer"])
    label = args.arm
    if args.hand_pool != "none":
        if args.arm != "base" or state.get("goals"):
            raise ValueError("use the base reward and an ordinary PPO checkpoint")
        attach_hand_pool(model, opt, args.hand_pool)
        label = args.hand_pool
    seed = 2**39 + args.seed * 2**24
    torch.manual_seed(seed)
    path = args.out / f"{label}-{args.seed}.pt"
    logs = []
    batch = state["episodes"]
    for u in range(1, args.updates + 1):
        offset = (u - 1) * batch
        envs = [TrainingEnv(pool, players=4 + (offset + i) % 5) for i in range(batch)]
        source = iter(envs)
        originals = collect_many(
            source.__next__,
            model,
            range(seed + offset, seed + offset + batch),
            643,
        )
        paths = [
            training_path(o.rollout, e.initial_place, args.arm)
            for o, e in zip(originals, envs, strict=True)
        ]
        norm = update_policy(model, opt, paths, state["microbatch"])
        logs.append(
            {
                "update": u,
                "grad": norm,
                "reward": fmean(t.steps[-1].reward for t in paths),
                "steps": sum(len(t.steps) for t in paths),
            }
        )
        index = state["update"] + u
        if index % state["league"]["interval"] == 0:
            pool.publish(index, model)
            print(label, args.seed, index, logs[-1], flush=True)
    torch.save(
        {
            "attention": model.config,
            "model": model.state_dict(),
            "goals": 0,
            "arm": label,
            "seed": args.seed,
            "source": str(args.source),
            "log": logs,
        },
        path,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--hand-pool", choices=HAND_POOL_MODES, default="none")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    train(args)
