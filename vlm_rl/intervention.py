"""Post-rollout selection and counterfactual execution before any update."""

import itertools
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean
from typing import Literal

import torch

from .rollout import (
    Action,
    ActorCritic,
    Branchable,
    Observation,
    Original,
    Outcome,
    PolicyStep,
    Rollout,
    Snapshot,
    continue_policy,
)


@dataclass(frozen=True)
class Request:
    observation: Observation
    history: tuple[PolicyStep, ...]
    horizon: int


@dataclass(frozen=True)
class Plan:
    actions: tuple[Action, ...]
    strategy: str = ""


Guide = Callable[[Request], Plan]


@dataclass(frozen=True)
class Segment:
    episode: int
    b: int
    t: int
    score: float


@dataclass(frozen=True)
class Trigger:
    target: float
    max_change: float
    windows: tuple[int, ...] = (8, 16, 32, 64, 128)
    budget: int = 1
    warmup_updates: int = 10
    eligible: Callable[[Observation, int], bool] | None = None
    metric: Literal["value", "gap", "random", "entropy"] = "value"

    # If omitted, use the entire detection window as in the original design.
    plan_length: int | None = None

    def __post_init__(self):
        if self.metric not in ("value", "gap", "random", "entropy"):
            raise ValueError("unknown selection metric")
        if not self.windows or min(self.windows) < 1:
            raise ValueError("windows must be positive")
        if self.plan_length is not None and not 1 <= self.plan_length <= min(
            self.windows
        ):
            raise ValueError("plan length must fit every detection window")
        if self.budget < 0 or self.warmup_updates < 0:
            raise ValueError("budget and warmup must be nonnegative")
        if (
            not isfinite(self.target)
            or not isfinite(self.max_change)
            or self.max_change <= 0
        ):
            raise ValueError("need a finite target and a positive, finite change scale")

    @torch.no_grad()
    def candidates(
        self,
        originals: Sequence[Original],
        *,
        policy: ActorCritic | None = None,
        seed: int = 0,
    ) -> list[Segment]:
        """Score all qualifying decisions before budget and diversity constraints."""
        candidates = []
        rng = Random(seed)
        for episode, original in enumerate(originals):
            steps = original.rollout.steps
            values = [step.value for step in steps]
            if self.metric == "entropy":
                if policy is None:
                    raise ValueError("entropy selection requires the rollout policy")
                _, _, entropy = policy.evaluate(
                    [s.obs for s in steps], [s.action for s in steps]
                )
                entropies = entropy.tolist()
            if not all(map(isfinite, values)):
                raise ValueError("nonfinite critic value")
            variation = [0.0]
            for a, b in itertools.pairwise(values):
                variation.append(variation[-1] + abs(b - a))
            for k in self.windows:
                length = self.plan_length or k
                # Only the plateau metric needs a nonterminal V(t). Other
                # metrics can select a decision even if its action ended play.
                stop = len(values) + int(self.metric != "value")
                for t in range(k, stop):
                    if self.eligible is not None and not self.eligible(
                        steps[t - k].obs, length
                    ):
                        continue
                    if self.metric == "value":
                        change = (variation[t] - variation[t - k]) / k
                    if self.metric == "gap":
                        score = self.target - values[t - k]
                        if score <= 0:
                            continue
                    elif self.metric == "random":
                        score = rng.random()
                    elif self.metric == "entropy":
                        score = entropies[t - k]
                    elif change <= self.max_change and self.target > values[t]:
                        gap = self.target - values[t]
                        score = gap / (gap + self.max_change + change)
                    else:
                        continue
                    candidates.append(Segment(episode, t - k, t - k + length, score))

        return candidates

    def select(
        self,
        originals: Sequence[Original],
        *,
        update: int,
        policy: ActorCritic | None = None,
        seed: int = 0,
        key: Callable[[Observation], Hashable] | None = None,
    ) -> list[Segment]:
        if update < self.warmup_updates or not self.budget:
            return []
        candidates = self.candidates(originals, policy=policy, seed=seed)
        chosen: list[Segment] = []
        seen = set()
        for s in sorted(candidates, key=lambda c: c.score, reverse=True):
            if any(c.episode == s.episode and c.b < s.t and s.b < c.t for c in chosen):
                continue
            if key is not None:
                identity = key(originals[s.episode].rollout.steps[s.b].obs)
                if identity in seen:
                    continue
                seen.add(identity)
            chosen.append(s)
            if len(chosen) == self.budget:
                break
        return chosen


@dataclass(frozen=True)
class GuidedStep:
    obs: Observation
    action: Action
    reward: float


@dataclass(frozen=True)
class Sampling:
    evaluations: int = 4
    controls: int = 4
    training: int = 1

    def __post_init__(self):
        if min(self.controls, self.evaluations) < 1 or self.training < 0:
            raise ValueError(
                "need evaluation and control samples, and nonnegative training count"
            )


def discounted(steps: Sequence[PolicyStep | GuidedStep], gamma: float) -> float:
    return sum(gamma**i * step.reward for i, step in enumerate(steps))


@dataclass(frozen=True)
class Branch:
    segment: Segment
    guided: tuple[GuidedStep, ...]
    controls: tuple[Rollout, ...]
    evaluations: tuple[Rollout, ...]
    training: tuple[Rollout, ...]
    error: str | None = None
    strategy: str = ""
    # Set before the policy resumes. None means there was no conclusive judgment.
    goal_achieved: bool | None = None

    def guided_return(self, gamma: float) -> float:
        if self.error:
            raise ValueError(self.error)
        value = (
            fmean(discounted(r.steps, gamma) for r in self.evaluations)
            if self.evaluations
            else 0.0
        )
        return discounted(self.guided, gamma) + gamma ** len(self.guided) * value

    def advantage(self, gamma: float) -> float:
        control = fmean(discounted(r.steps, gamma) for r in self.controls)
        return self.guided_return(gamma) - control

    @property
    def env_steps(self) -> int:
        return len(self.guided) + sum(
            len(r.steps) for r in self.controls + self.evaluations + self.training
        )


@torch.no_grad()
def branch(
    env: Branchable,
    policy: ActorCritic,
    guide: Guide,
    originals: Sequence[Original],
    segment: Segment,
    *,
    sampling: Sampling,
    seed: int,
) -> Branch:
    original = originals[segment.episode]
    b, t = segment.b, segment.t
    if not 0 <= b < t <= len(original.rollout.steps):
        raise ValueError("expected 0 <= b < t <= episode length")
    if len(original.snapshots) != len(original.rollout.steps):
        raise ValueError("collect with save_states=True before branching")

    rng = Random(seed)
    start = original.snapshots[b]

    def repeat(snapshot: Snapshot, remaining: int, count: int) -> tuple[Rollout, ...]:
        runs = []
        for _ in range(count):
            obs = env.restore(snapshot, seed=rng.getrandbits(32))
            runs.append(continue_policy(env, policy, Outcome(obs, 0.0), remaining))
        return tuple(runs)

    controls = repeat(start, original.horizon - b, sampling.controls)
    state = Outcome(env.restore(start, seed=rng.getrandbits(32)), 0.0)
    guided = []

    def reject(reason: str) -> Branch:
        # Keep incurred costs, but exclude the entire invalid attempt from learning.
        return Branch(segment, tuple(guided), controls, (), (), error=reason)

    try:
        plan = guide(Request(state.observation, original.rollout.steps[:b], t - b))
    except (ValueError, TimeoutError) as exc:
        return reject(f"guide failed: {exc}")
    if (
        not isinstance(plan, Plan)
        or not isinstance(plan.actions, tuple)
        or len(plan.actions) != t - b
    ):
        return reject("expected a plan with exactly K actions")
    for action in plan.actions:
        if not env.valid_action(action):
            return reject("invalid action in current state")
        obs = state.observation
        state = env.step(action)
        guided.append(GuidedStep(obs, action, state.reward))
        if state.done:
            break

    evaluations = training = ()
    if not state.done and t < original.horizon:
        end = env.snapshot()
        evaluations = repeat(end, original.horizon - t, sampling.evaluations)
        training = repeat(end, original.horizon - t, sampling.training)
    return Branch(
        segment, tuple(guided), controls, evaluations, training, strategy=plan.strategy
    )
