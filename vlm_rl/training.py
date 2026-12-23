"""Finish all rollouts before updating the single shared policy."""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import Literal

import torch
from torch import Tensor

from . import ppo
from .intervention import Branch, Guide, Sampling, Trigger, branch
from .rollout import (
    ActorCritic,
    Branchable,
    Environment,
    Observation,
    Original,
    collect,
    collect_many,
)


@dataclass(frozen=True)
class Batch:
    originals: tuple[Original, ...]
    branches: tuple[Branch, ...]

    @property
    def env_steps(self) -> int:
        return sum(len(o.rollout.steps) for o in self.originals) + sum(
            b.env_steps for b in self.branches
        )


DEFAULT_SAMPLING = Sampling()
DEFAULT_PPO = ppo.PPO()


@torch.no_grad()
def collect_batch(
    env: Environment,
    policy: ActorCritic,
    *,
    seeds: Sequence[int],
    horizon: int,
    update: int,
    trigger: Trigger | None = None,
    guide: Guide | None = None,
    sampling: Sampling = DEFAULT_SAMPLING,
    factory: Callable[[], Environment] | None = None,
    key: Callable[[Observation], Hashable] | None = None,
) -> Batch:
    if not seeds:
        raise ValueError("at least one episode is required")
    enabled = (
        trigger is not None and trigger.budget > 0 and update >= trigger.warmup_updates
    )
    if enabled and (guide is None or not isinstance(env, Branchable)):
        raise ValueError("intervention requires a guide and a branchable environment")
    originals = (
        collect_many(factory, policy, seeds, horizon, enabled)
        if factory
        else tuple(
            collect(env, policy, seed=seed, horizon=horizon, save_states=enabled)
            for seed in seeds
        )
    )
    if not enabled:
        return Batch(originals, ())

    assert trigger is not None and guide is not None and isinstance(env, Branchable)
    rng = Random(seeds[0])
    branches = tuple(
        branch(
            env,
            policy,
            guide,
            originals,
            segment,
            sampling=sampling,
            seed=rng.getrandbits(64),
        )
        for segment in trigger.select(
            originals, update=update, key=key, policy=policy, seed=seeds[0]
        )
    )
    return Batch(originals, branches)


@dataclass(frozen=True)
class Auxiliary:
    alpha_actor: float = 0.0
    alpha_critic: float = 0.0
    alpha_entropy: float = 0.0
    beta_imitation: float = 0.0
    imitation_mode: Literal["reward", "goal", "goal_reward"] = "reward"

    def __post_init__(self):
        weights = (
            self.alpha_actor,
            self.alpha_critic,
            self.alpha_entropy,
            self.beta_imitation,
        )
        if any(x < 0 or not isfinite(x) for x in weights):
            raise ValueError("auxiliary coefficients must be nonnegative and finite")
        if self.imitation_mode not in ("reward", "goal", "goal_reward"):
            raise ValueError("unknown imitation mode")

    def imitation_weight(self, branch: Branch, gamma: float) -> float:
        """A goal label gates only the guide's imitation loss, never the RL reward."""
        if branch.error or not branch.guided:
            return 0.0
        if self.imitation_mode != "reward" and branch.goal_achieved is not True:
            return 0.0
        if self.imitation_mode == "goal":
            # Experimental: a locally successful strategy can still lose the deal.
            return 1.0
        return max(0.0, branch.advantage(gamma))


def guided_log_prob(policy, observations, actions):
    """Allow a policy to route admitted demonstrations to a dedicated expert."""
    if hasattr(policy, "guided_log_prob"):
        return policy.guided_log_prob(observations, actions)
    return policy.evaluate(observations, actions)[0]


def routing_loss(policy, rollouts):
    if hasattr(policy, "routing_loss"):
        steps = [s for r in rollouts for s in r.steps]
        obs = [s.obs for s in steps]
        if any(s.slot is not None for s in steps):
            return policy.routing_loss(obs, slots=[s.slot for s in steps])
        return policy.routing_loss(obs)
    return None


def objective(
    policy: ActorCritic, batch: Batch, cfg: ppo.PPO, aux: Auxiliary
) -> Tensor:
    base = ppo.terms(policy, [o.rollout for o in batch.originals], cfg)
    total = base.combine(1, cfg.value_coef, cfg.entropy_coef)
    balance = routing_loss(policy, [o.rollout for o in batch.originals])
    if balance is not None:
        total = total + balance

    # Average transitions within a suffix, suffixes within a branch, then branches.
    groups = [b.training for b in batch.branches if b.training]
    if groups and (aux.alpha_actor or aux.alpha_critic or aux.alpha_entropy):
        suffixes = [r for group in groups for r in group]
        weights = [1 / (len(groups) * len(group)) for group in groups for _ in group]
        extra = ppo.terms(policy, suffixes, cfg, weights=weights)
        total = total + extra.combine(
            aux.alpha_actor, aux.alpha_critic, aux.alpha_entropy
        )

    if aux.beta_imitation:
        valid = [b for b in batch.branches if not b.error]
        for b in valid:
            weight = aux.imitation_weight(b, cfg.gamma)
            if weight:
                logp = guided_log_prob(
                    policy, [s.obs for s in b.guided], [s.action for s in b.guided]
                )
                total = total - aux.beta_imitation * weight * logp.mean() / len(valid)
    return total


def train_step(
    env: Environment,
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int = 4,
    cfg: ppo.PPO = DEFAULT_PPO,
    aux: Auxiliary = Auxiliary(),
    **collection,
) -> Batch:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    # eval() fixes dropout and batch-norm behavior while retaining gradients.
    if isinstance(policy, torch.nn.Module):
        policy.eval()
    batch = collect_batch(env, policy, **collection)
    optimize(policy, optimizer, batch, cfg=cfg, aux=aux, epochs=epochs)
    return batch


def optimize(
    policy, optimizer, batch: Batch, *, cfg: ppo.PPO, aux: Auxiliary, epochs: int
):
    """Update only after all original and auxiliary samples have been collected."""
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(policy, batch, cfg, aux)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        optimizer.step()
        if hasattr(policy, "after_update"):
            policy.after_update()
