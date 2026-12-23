"""Wall-clock bounded port of the original root search for offline matches."""

import signal
from time import perf_counter

import numpy as np
import torch

from legacy.mahjong.inference.search import LegacyRollouts


class SearchDeadline(Exception):
    pass


def _expire(*_):
    raise SearchDeadline


def puct(prior, evaluate, deadline, simulations=100, width=5):
    """Legacy cpuct=1. Keep priors before top-k filtering and back up only finished games."""
    prior = np.asarray(prior, dtype=float)
    if not np.isfinite(prior).all() or np.min(prior) < 0 or not prior.any():
        raise ValueError("invalid search prior")
    allowed = prior > 0
    allowed[np.argsort(prior)[:-width]] = False
    n = np.zeros(len(prior), dtype=int)
    q = np.zeros(len(prior))
    if allowed.sum() > 1 and deadline > perf_counter():
        # Only used in the main thread of a dedicated Linux experiment worker.
        old = signal.signal(signal.SIGALRM, _expire)
        try:
            try:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, deadline - perf_counter())
                )
                for i in range(simulations):
                    u = q + prior * np.sqrt(i + 1e-8) / (1 + n)
                    a = int(np.argmax(np.where(allowed, u, -np.inf)))
                    v = evaluate(a)
                    if perf_counter() >= deadline:
                        break
                    if not np.isfinite(v):
                        raise ValueError("non-finite virtual rollout")
                    n[a] += 1
                    q[a] += (v - q[a]) / n[a]
            finally:
                # The alarm can also arrive while cancelling an expired timer.
                signal.setitimer(signal.ITIMER_REAL, 0)
        except SearchDeadline:
            pass
        finally:
            signal.signal(signal.SIGALRM, old)
    return n, q


class TimedSearch(LegacyRollouts):
    def __init__(self, models, seconds=5.0, simulations=100):
        super().__init__(models)
        self.seconds = seconds
        self.simulations = simulations

    def get_action_prob(self, iplayer, mahjong_board, events, probs):
        inputs = self.rollout_inputs()
        kind = events[0][0][0]
        if kind == "n":
            kind = events[0][0][1]
        stop = self.deadline
        if kind == "defg" and self.can_reach:
            # The actual action is (discard, reach flag). Both use ONE clock.
            stop -= max(0.0, stop - perf_counter()) / 3

        def rollout(a):
            return self.virtual_compete(
                iplayer,
                mahjong_board,
                events[a],
                self.netHand,
                self.netThrown0,
                self.netThrown1,
                self.netRank,
                inputs,
                int(np.random.randint(2**32)),
            )

        prior = np.asarray(probs, dtype=float)
        n, q = puct(prior, rollout, stop, self.simulations)
        self.searches.append(
            {
                "kind": kind,
                "visits": n.tolist(),
                "q": q.tolist(),
                "prior": prior.tolist(),
                "greedy": int(np.argmax(prior)),
                "chosen": int(np.argmax(n if n.any() else prior)),
            }
        )
        return n / n.sum() if n.any() else prior / prior.sum()

    @torch.inference_mode()
    def decide(self, table):
        start = perf_counter()
        self.deadline = start + self.seconds - min(0.08, self.seconds * 0.05)
        self.searches = []
        self.can_reach = any(c.kind == "riichi" for c in table.choices)
        events = self.play(table.turn, table.board, table._state.offer)
        return table._events.index(events), self.searches
