"""Bound the public retrospective context without copying the episode prefix."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .rollout import Action, Observation, PolicyStep


@dataclass(frozen=True)
class Window:
    start: int
    stop: int
    candidate: int  # local index
    episode_length: int

    @classmethod
    def around(cls, length: int, candidate: int, *, before: int, after: int):
        if min(before, after) < 0 or not 0 <= candidate < length:
            raise ValueError("invalid context bounds")
        start = max(0, candidate - before)
        return cls(start, min(length, candidate + after + 1), candidate - start, length)

    def absolute(self, local: int):
        if type(local) is not int or not 0 <= local < self.stop - self.start:
            raise ValueError("outside the disclosed window")
        return self.start + local

    def extract(self, sequence: Sequence, render):
        if len(sequence) != self.episode_length:
            raise ValueError("episode length mismatch")
        return [render(sequence[i]) for i in range(self.start, self.stop)]


@dataclass(frozen=True)
class StrategyContext:
    """An environment supplies player-visible facts, bounded memory and action labels.

    Renderers receive only the observation at that decision. Selector statistics,
    rewards, snapshots and the policy itself stay on the training side.
    """

    observe: Callable[[Observation], dict]
    memory: Callable[[Observation], dict]
    actions: Callable[[Observation], Mapping[Action, str]]

    def _view(self, obs):
        labels = self.actions(obs)
        if not labels or len(set(labels.values())) != len(labels):
            raise ValueError("expected distinct legal action labels")
        return {**self.observe(obs), "memory": self.memory(obs)}, labels

    def review(self, steps: Sequence[PolicyStep], candidate: int, *, before=1):
        """Retrospective review through the candidate, never its outcome."""
        window = Window.around(len(steps), candidate, before=before, after=0)

        def render(step):
            view, labels = self._view(step.obs)
            return dict(
                view, legal_actions=list(labels.values()), played=labels[step.action]
            )

        rows = window.extract(steps, render)
        allowed = [i for i, row in enumerate(rows) if len(row["legal_actions"]) > 1]
        if not allowed:
            raise ValueError("no decision to review")
        return window, {
            "candidate": window.candidate,
            "allowed_b": allowed,
            "trajectory": rows,
        }

    def handoff(self, obs, guided_moves: Sequence[str]):
        """Recompute from the live branch, excluding even the sampled PPO proposal."""
        view, labels = self._view(obs)
        return dict(view, legal=list(labels.values()), guided_moves=list(guided_moves))

    def assessment(self, obs, guided_moves: Sequence[str], stop: str):
        """Observe a forced end of guidance, even if no further action is legal."""
        if stop not in ("terminal", "cap"):
            raise ValueError("expected a terminal state or intervention cap")
        return {
            **self.observe(obs),
            "memory": self.memory(obs),
            "guided_moves": list(guided_moves),
            "stop": stop,
        }
