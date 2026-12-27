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


def segmented_gae(
    reward: Tensor,
    value: Tensor,
    ends: Tensor,
    bootstrap: Tensor,
    cfg: PPO,
) -> Tensor:
    """Inclusive reverse scan on a flat device buffer, one trace per seat/path.

    ends contains exclusive offsets of non-empty paths. Caller substitutes
    zero for terminal bootstrap and V(next) for time limits and window cuts.
    Compute in double precision to match the rollout's Python floats.
    """
    import torch

    if (
        reward.ndim != 1
        or reward.shape != value.shape
        or ends.ndim != 1
        or ends.shape != bootstrap.shape
    ):
        raise ValueError("invalid GAE segments")
    if not reward.numel():
        return reward
    next_v = value.roll(-1)
    next_v.index_copy_(0, ends - 1, bootstrap)
    delta = reward + cfg.gamma * next_v - value
    trace_end = torch.zeros_like(value, dtype=torch.long)
    trace_end.index_fill_(0, ends - 1, 1)
    segment = trace_end.flip(0).cumsum(0).flip(0)
    discount = cfg.gamma * cfg.gae_lambda
    offset = 1
    while offset < value.numel() and discount:
        # Read both operands before overwriting the shorter suffixes.
        valid = segment[:-offset] == segment[offset:]
        delta[:-offset] = torch.where(
            valid, delta[:-offset] + discount * delta[offset:], delta[:-offset]
        )
        offset *= 2
        discount *= discount
    return delta


def rollout_targets(
    paths, steps, cfg, value_lambda, *, device, rewards=None, values=None
):
    """Prepare both PPO traces on device. Paths are in flattened rollout order."""
    import torch

    value_cfg = (
        cfg
        if value_lambda is None or value_lambda == cfg.gae_lambda
        else PPO(gamma=cfg.gamma, gae_lambda=value_lambda)
    )
    active = [r for r in paths if r.steps]
    lengths = torch.tensor(
        [len(r.steps) for r in active], device=device, dtype=torch.long
    )
    ends = lengths.cumsum(0)
    if values is not None:
        if (
            values.shape != (len(steps),)
            or rewards is None
            or rewards.shape != values.shape
            or rewards.device != values.device
        ):
            raise ValueError("incorrect on-device PPO records")
        value = values.detach().double()
        reward = rewards.detach().double()
    elif rewards is None:
        rv = torch.tensor(
            [(s.reward, s.value) for s in steps], device=device, dtype=torch.float64
        ).reshape(-1, 2)
        reward, value = rv.unbind(1)
    else:
        value = torch.tensor(
            [s.value for s in steps], device=device, dtype=torch.float64
        )
        if rewards.shape != value.shape or rewards.device != value.device:
            raise ValueError("incorrect on-device reward shape or device")
        reward = rewards.detach().to(value.dtype)
    bootstrap = value.new_tensor([0.0 if r.terminated else r.bootstrap for r in active])
    advantage = segmented_gae(reward, value, ends, bootstrap, cfg)
    returns = (
        advantage
        if value_cfg is cfg
        else segmented_gae(reward, value, ends, bootstrap, value_cfg)
    )
    return advantage.float(), returns.float(), returns.float() + value.float()
