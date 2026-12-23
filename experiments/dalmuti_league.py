"""Small historical self-play league. Pool changes only between PPO updates."""

from copy import deepcopy
from random import Random

import torch

from vlm_rl.envs.dalmuti import DalmutiEnv


def max_card_counts(obs):
    """Empty on setup. Otherwise a legal pass has size zero, jesters count as cards."""
    if obs.choices[0].kind not in ("play", "pass"):
        return ()
    return tuple(len(a.cards) for a in obs.choices)


def opponent_probs(actor, states, rngs, counts):
    """Let the frozen policy break ties among the largest legal plays."""
    if rngs is not None and hasattr(actor, "sampled_logits"):
        logits = actor.sampled_logits(states, rngs)
    else:
        logits, _ = actor(actor._inputs(states))
    if any(counts):
        blocked = []
        for sizes in counts:
            cap = max(sizes, default=0)
            blocked.append(
                [n < cap for n in sizes] + [False] * (logits.size(1) - len(sizes))
            )
        logits = logits.masked_fill(
            torch.tensor(blocked, device=logits.device), -torch.inf
        )
    return logits.softmax(-1).tolist()


class League:
    def __init__(self, capacity=8, *, max_cards_opponent=False):
        if capacity < 2:
            raise ValueError("need room for a latest and a historical opponent")
        self.capacity = capacity
        self.max_cards_opponent = max_cards_opponent
        self.models = {}

    def max_cards_seat(self, seed, players, seat):
        if not self.max_cards_opponent:
            return None
        # Independent of lineup draws, the deal, and the strategy/action RNG.
        return (seat + Random(seed ^ 0xCA4D).randrange(1, players)) % players

    def publish(self, generation, policy):
        if self.models and generation <= max(self.models):
            raise ValueError("generation numbers must increase")
        self.models[generation] = deepcopy(policy).eval().requires_grad_(False)
        if len(self.models) > self.capacity:
            del self.models[min(self.models)]

    def state(self, interval):
        return {
            "capacity": self.capacity,
            "interval": interval,
            **({"max_cards_opponent": True} if self.max_cards_opponent else {}),
            "models": {
                generation: m.state_dict() for generation, m in self.models.items()
            },
        }

    def load_models(self, models, template):
        if self.models or not 1 <= len(models) <= self.capacity:
            raise ValueError("invalid league restore")
        for generation in sorted(models):
            self.publish(generation, template)
            self.models[generation].load_state_dict(models[generation])

    def lineup(self, seed, players, seat):
        """Include the latest published generation and spread repeats across seats."""
        rng = Random(seed ^ 0x1EA6)
        generations = list(self.models)
        opponents = [generations[-1]]
        remaining = generations[:-1]
        rng.shuffle(remaining)
        opponents.extend(remaining[: players - 2])
        while len(opponents) < players - 1:
            rng.shuffle(generations)
            opponents.extend(generations[: players - 1 - len(opponents)])
        rng.shuffle(opponents)
        opponents.insert(seat, None)
        return tuple(opponents)


class LeagueEnv(DalmutiEnv):
    def __init__(self, league, **kwargs):
        self.league = league
        super().__init__(opponent=self._act, **kwargs)

    def reset(self, seed):
        self.lineup = self.league.lineup(seed, self.config["players"], self.seat)
        self.max_cards_seat = self.league.max_cards_seat(
            seed, self.config["players"], self.seat
        )
        return super().reset(seed)

    def _opponent_input(self, obs, rng):
        return self.league.models[self.lineup[obs.seat]], obs

    @torch.inference_mode()
    def _act(self, obs, rng):
        if len(obs.choices) == 1:
            return 0
        model, state = self._opponent_input(obs, rng)
        counts = max_card_counts(obs) if obs.seat == self.max_cards_seat else ()
        probs = opponent_probs(model, [state], [rng], [counts])[0]
        # Use the environment RNG so restoration never rewinds the learner.
        return rng.choices(range(len(obs.choices)), probs)[0]

    def snapshot(self):
        base = super().snapshot(), self.lineup
        return base if self.max_cards_seat is None else (*base, self.max_cards_seat)

    def restore(self, snapshot, *, seed=None):
        state, lineup, *role = snapshot
        if bool(role) != self.league.max_cards_opponent:
            raise ValueError("snapshot uses a different opponent rule")
        if any(g is not None and g not in self.league.models for g in lineup):
            raise ValueError("opponent generation expired")
        obs = super().restore(state, seed=seed)
        self.lineup = lineup
        self.max_cards_seat = role[0] if role else None
        return obs
