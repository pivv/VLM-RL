"""Collect complete episodes or capped fragments under a fixed feed-forward policy."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

# Adapters own observation encoding, action conversion and snapshot representation.
Observation = Any
Action = Any
Snapshot = Any


@dataclass(frozen=True)
class Outcome:
    observation: Observation
    reward: float
    terminated: bool = False
    truncated: bool = False

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class Environment(Protocol):
    def reset(self, seed: int) -> Observation: ...
    def step(self, action: Action) -> Outcome: ...


@runtime_checkable
class Branchable(Environment, Protocol):
    def valid_action(self, action: Action) -> bool: ...

    def snapshot(self) -> Snapshot:
        """Independent pre-action state including RNG, clock and wrappers."""
        ...

    def restore(self, snapshot: Snapshot, *, seed: int | None = None) -> Observation:
        """Restore exactly by default. A seed resamples future environment noise only."""
        ...


class ActorCritic(Protocol):
    def act(self, obs: Observation) -> tuple[Action, float, float]:
        """Sample action and return its joint log probability and V(obs)."""
        ...

    def value(self, obs: Observation) -> float: ...

    def evaluate(
        self, observations: Sequence[Observation], actions: Sequence[Action]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable joint log probabilities, values and entropies, each [N]."""
        ...


@dataclass(frozen=True)
class PolicyStep:
    obs: Observation
    action: Action
    reward: float
    log_prob: float
    value: float
    # A sampled internal decision is part of the PPO likelihood, never an env action.
    slot: int | None = None


@dataclass(frozen=True)
class Rollout:
    steps: tuple[PolicyStep, ...]
    bootstrap: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Original:
    rollout: Rollout
    snapshots: tuple[Snapshot, ...]
    horizon: int


@torch.no_grad()
def continue_policy(
    env: Environment,
    policy: ActorCritic,
    state: Outcome,
    remaining: int,
    *,
    capture: list[Snapshot] | None = None,
) -> Rollout:
    steps = []
    while not state.done and len(steps) < remaining:
        if capture is not None:
            if not isinstance(env, Branchable):
                raise TypeError("save_states requires snapshot and restore")
            capture.append(env.snapshot())
        obs = state.observation
        if hasattr(policy, "act_routed_batch"):
            action, log_prob, value, slot = policy.act_routed_batch([obs])[0]
        else:
            action, log_prob, value = policy.act(obs)
            slot = None
        state = env.step(action)
        steps.append(PolicyStep(obs, action, state.reward, log_prob, value, slot))

    bootstrap = 0.0 if state.terminated else policy.value(state.observation)
    return Rollout(
        tuple(steps), bootstrap, state.terminated, state.truncated or not state.done
    )


def collect(
    env: Environment,
    policy: ActorCritic,
    *,
    seed: int,
    horizon: int,
    save_states: bool = False,
) -> Original:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    snapshots = []
    rollout = continue_policy(
        env,
        policy,
        Outcome(env.reset(seed), 0.0),
        horizon,
        capture=snapshots if save_states else None,
    )
    return Original(rollout, tuple(snapshots), horizon)


class BatchedPolicy(ActorCritic, Protocol):
    def act_batch(
        self, observations: Sequence[Observation]
    ) -> Sequence[tuple[Action, float, float]]: ...


@torch.no_grad()
def collect_many(
    factory,
    policy: BatchedPolicy,
    seeds: Sequence[int],
    horizon: int,
    save_states: bool = False,
) -> tuple[Original, ...]:
    """Synchronous independent episodes, one model forward per active time step."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    envs = [factory() for _ in seeds]
    states = [
        Outcome(env.reset(seed), 0.0) for env, seed in zip(envs, seeds, strict=True)
    ]
    paths = [[] for _ in seeds]
    snapshots = [[] for _ in seeds]
    for _ in range(horizon):
        active = [i for i, s in enumerate(states) if not s.done]
        if not active:
            break
        observations = [states[i].observation for i in active]
        if hasattr(policy, "act_routed_batch"):
            actions = policy.act_routed_batch(observations)
        else:
            actions = ((*row, None) for row in policy.act_batch(observations))
        for i, (action, log_prob, value, slot) in zip(active, actions, strict=True):
            if save_states:
                snapshots[i].append(envs[i].snapshot())
            obs = states[i].observation
            states[i] = envs[i].step(action)
            paths[i].append(
                PolicyStep(obs, action, states[i].reward, log_prob, value, slot)
            )
    originals = []
    for i, s in enumerate(states):
        bootstrap = 0.0 if s.terminated else policy.value(s.observation)
        rollout = Rollout(
            tuple(paths[i]), bootstrap, s.terminated, s.truncated or not s.done
        )
        originals.append(Original(rollout, tuple(snapshots[i]), horizon))
    return tuple(originals)
