import math

import pytest
import torch

from experiments.policy import WagerTransformer
from experiments.wager_codebook import cases
from experiments.wager_diagnostics import audit_selection, inspect, rollouts, summarize
from vlm_rl.envs.blackjack import DOUBLE, SPLIT, STAND, SURRENDER, Blackjack


def initial_plays():
    return [(obs, ev) for obs, ev in cases() if SURRENDER in obs.legal]


def test_restored_mask_and_codebook_agree_for_every_initial_play():
    env = Blackjack()
    for obs, ev in initial_plays():
        assert env.restore((obs, False, None), seed=12) == obs
        assert set(ev) == set(obs.legal)


def test_entropy_uses_legal_action_count_and_selector_excludes_terminal_double():
    policy = WagerTransformer().eval()
    with torch.no_grad():
        policy.actor.weight.zero_()
        policy.actor.bias.zero_()
    states = initial_plays()
    rows = inspect(policy, states)
    for (obs, _), row in zip(states, rows, strict=True):
        assert row["entropy"] == pytest.approx(math.log(len(obs.legal)))
        assert row["relative_entropy"] == pytest.approx(1.0)
    grouped = list(summarize(rows))
    assert [r["cells"] for r in grouped] == [96, 444, 52, 48]
    assert grouped[-1]["p_action"] == pytest.approx(0.2)
    report = list(audit_selection(policy, states, rows, 12, 128))
    played = next(
        r for r in report if r["action"] == "double_down" and r["condition"] == "played"
    )
    assert played["visits"] > 0 and played["candidate"] == 0


def test_only_the_first_action_is_forced():
    class Stand:
        def act_batch(self, observations):
            assert all(len(obs.hands) > 1 for obs in observations)
            return [(STAND, 0.0, 0.0) for _ in observations]

    obs = Blackjack().reset(938)
    assert obs.hands == ((8, 8),)
    for action in [DOUBLE, SPLIT]:
        expected = []
        for seed in range(20):
            env = Blackjack()
            env.restore((obs, False, None), seed=seed)
            outcome = env.step(action)
            while not outcome.done:
                outcome = env.step(STAND)
            expected.append(outcome.reward)
        assert rollouts(Stand(), obs, range(20), action) == expected
