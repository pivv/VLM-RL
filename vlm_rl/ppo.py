"""Full-batch PPO. Each input rollout starts its own GAE trace."""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from .rollout import ActorCritic, Rollout


@dataclass(frozen=True)
class PPO:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01

    def __post_init__(self):
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if not 0 <= self.clip < 1:
            raise ValueError("clip must be in [0, 1)")


def gae(rollout: Rollout, cfg: PPO) -> list[float]:
    next_value = 0.0 if rollout.terminated else rollout.bootstrap
    acc = 0.0
    advantages = []
    for step in reversed(rollout.steps):
        delta = step.reward + cfg.gamma * next_value - step.value
        acc = delta + cfg.gamma * cfg.gae_lambda * acc
        advantages.append(acc)
        next_value = step.value
    return advantages[::-1]


@dataclass(frozen=True)
class Terms:
    actor: Tensor
    critic: Tensor
    entropy: Tensor

    def combine(self, actor: float, critic: float, entropy: float) -> Tensor:
        return actor * self.actor + critic * self.critic - entropy * self.entropy


def terms(
    policy: ActorCritic,
    rollouts: Sequence[Rollout],
    cfg: PPO,
    *,
    weights: Sequence[float] | None = None,
) -> Terms:
    """Default to a transition mean. Optional weights give each rollout its total mass."""
    steps = [s for r in rollouts for s in r.steps]
    if not steps:
        raise ValueError("PPO needs policy samples")
    obs, actions = [s.obs for s in steps], [s.action for s in steps]
    if any(s.slot is not None for s in steps):
        if not hasattr(policy, "evaluate_routed") or any(s.slot is None for s in steps):
            raise ValueError("joint PPO requires a recorded strategy on every step")
        logp, values, entropy = policy.evaluate_routed(
            obs, actions, [s.slot for s in steps]
        )
    else:
        logp, values, entropy = policy.evaluate(obs, actions)
    if any(x.shape != (len(steps),) for x in (logp, values, entropy)):
        raise ValueError("expected one log probability, value and entropy per action")
    old_logp = logp.new_tensor([s.log_prob for s in steps])
    advantages = values.new_tensor([a for r in rollouts for a in gae(r, cfg)])
    targets = advantages + values.new_tensor([s.value for s in steps])
    if weights is None:
        return clipped_terms(logp, values, entropy, old_logp, advantages, targets, cfg)
    mass = values.new_tensor(
        [
            weight / len(r.steps)
            for r, weight in zip(rollouts, weights, strict=True)
            for _ in r.steps
        ]
    )
    return clipped_terms(
        logp, values, entropy, old_logp, advantages, targets, cfg, mass
    )


def clipped_terms(logp, values, entropy, old_logp, advantages, targets, cfg, mass=None):
    """The same surrogate for whole rollouts and minibatches with precomputed GAE."""
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
    actor = -(ratio * advantages).minimum(clipped * advantages)
    critic = (values - targets).square()
    if mass is None:
        return Terms(actor.mean(), critic.mean(), entropy.mean())
    return Terms(actor @ mass, critic @ mass, entropy @ mass)
