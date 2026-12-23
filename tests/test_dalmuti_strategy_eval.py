from random import Random
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_strategy_eval import (
    aggregate,
    learned_actions,
    likelihoods,
    recorded,
    trace,
)
from experiments.dalmuti_strategy_goals import compare, milestone
from experiments.dalmuti_strategy_transfer import opportunities
from vlm_rl.envs.dalmuti import PASS, Action, DalmutiGame, plays
from vlm_rl.rollout import Outcome


class FixedPolicy:
    def _inputs(self, obs):
        return obs

    def __call__(self, inputs):
        return torch.tensor(inputs).log(), None


def test_full_sequence_probability_counts_infeasible_and_duplicate_paths():
    # A forced first move would overstate the probability fourfold.
    path = [((0.75, 0.25), 1), ((0.6, 0.4), 0)]
    probs = likelihoods({"fixed": FixedPolicy()}, [path, None, path])
    assert probs["fixed"] == pytest.approx(0.25 * 0.6 * 2 / 3)
    assert likelihoods({"fixed": FixedPolicy()}, [None]) == {"fixed": 0}


def test_recorded_ranks_and_loss_match_the_whole_demonstration():
    class State(tuple):
        choices = (PASS, Action("play", (1,)))

    step = SimpleNamespace(obs=State((0.25, 0.75)), action=0)
    end = SimpleNamespace(obs=State((0.75, 0.25)), action=0)
    demo = SimpleNamespace(case=1, steps=[step, end], weight=0.5)
    models = {"fixed": FixedPolicy()}
    result = learned_actions([demo, demo], models)
    assert len(result["actions"]) == 2
    assert result["weighted_nll"]["fixed"] == pytest.approx(
        -torch.tensor([0.25, 0.75]).log().mean().item()
    )
    rows = recorded([{"moves": demo.steps, "repeat": 0}], models)
    assert rows[0]["models"]["fixed"]["ranks"] == [2, 1]


def test_fresh_response_requires_same_action_even_if_the_index_changes():
    single = Action("play", (3,))
    obs = SimpleNamespace(choices=(PASS, single))
    next_obs = SimpleNamespace(choices=(single,))
    env = SimpleNamespace(
        restore=lambda root, seed: obs, step=lambda idx: Outcome(next_obs, 0)
    )
    assert trace(env, None, [PASS, single], 1) == [(obs, 0), (next_obs, 0)]
    assert trace(env, None, [PASS, PASS], 1) is None
    env.step = lambda idx: Outcome(next_obs, 0, terminated=True)
    assert trace(env, None, [PASS, single], 1) is None


def test_weight_once_per_deal_and_pair_autonomous_trials():
    a = {"id": 1, "prob": {"base": 0.1, "model": 0.5}}
    b = {"id": 2, "prob": {"base": 0.5, "model": 0.3}}
    assert aggregate([a, a, b], "base", "model") == {
        "cases": 2,
        "up": 1,
        "equal": 0,
        "base": 0.3,
        "model": 0.4,
    }
    assert compare({"ppo": [True, False, False], "new": [False, True, True]})[
        "new"
    ] == {"hits": 2, "gained_vs_ppo": 2, "lost_vs_ppo": 1}


def state(hand, table=()):
    return SimpleNamespace(hand=hand, table=table, choices=plays(hand, table))


def test_strategic_opportunity_is_independent_of_exact_pass_count():
    start = state((8, 8, 8, 9, 11, 11, 11, 12, 12, 12), (11, 11))
    assert milestone(85, start, start) == (False, False)
    assert milestone(85, start, state(start.hand, (10,))) == (True, False)
    assert milestone(85, start, state(start.hand, (10, 10, 10))) == (True, False)
    assert milestone(85, start, state(start.hand[1:], (10,))) == (False, True)


def test_proxy_for_preserving_triples_only_when_all_plays_split_them():
    assert list(opportunities(state((8, 8, 8, 9, 11, 11, 11), (11, 11)))) == [
        ("85_pass", PASS)
    ]
    assert not list(opportunities(state((8, 8, 8, 9, 9), (11, 11))))
    assert not list(opportunities(state((8, 8, 8, 13), (11, 11))))


def test_out_of_sample_probes_are_all_available_moves():
    rng = Random(47)
    for seed in range(20):
        game = DalmutiGame(4 + seed % 5, seed=seed)
        while game.turn is not None:
            obs = game.observe(game.turn)
            for _, action in opportunities(obs):
                assert action in obs.choices
            game.play(rng.randrange(len(game.choices)))
