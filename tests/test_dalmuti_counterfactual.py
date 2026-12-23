from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_counterfactual import Continuation, Root, evaluate
from experiments.dalmuti_counterfactual_report import (
    detection,
    extremes,
    gain,
    qualifies,
)
from experiments.dalmuti_counterfactual_selector import bundle_prob, proposal
from vlm_rl.envs.dalmuti import PASS, Action, DalmutiGame


class Uniform:
    def _inputs(self, obs):
        return obs

    def __call__(self, obs):
        scores = torch.full((len(obs), max(len(o.choices) for o in obs)), -torch.inf)
        for j, o in enumerate(obs):
            scores[j, : len(o.choices)] = 0
        return scores, torch.zeros(len(obs))


def test_first_move_controls_share_randomness_and_leave_game_unchanged():
    g = DalmutiGame(6, seed=199)
    before = deepcopy(g)
    root = Root(2, 4, g, 0)
    preds = ([1.0] + [0.0] * (len(g.choices) - 1), 0.4)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        r = evaluate(Uniform(), root, preds, 3)
        assert r == evaluate(Uniform(), root, preds, 3)
    finally:
        torch.set_num_threads(old)
    assert gain(r["trials"]) == gain(r["trials"], "mode") == 0
    assert all(t["values"][0] == 0.4 and 1 <= t["ppo"] <= 6 for t in r["trials"])
    assert g.observe(g.turn) == before.observe(before.turn)
    assert g.hands == before.hands and g.rng.getstate() == before.rng.getstate()
    assert (
        not {"seed", "hands", "actions_after", "ppo"}
        & proposal(root, [])["state"].keys()
    )


def test_finishing_move_needs_no_suffix_or_bootstrap():
    g = DalmutiGame(6, seed=60)
    g.hands[g.turn] = (5,)
    g._lead(g.turn)
    path = Continuation(g, 0, 128)
    assert path.next_obs() is None and path.rank() == 1
    assert path.values == [] and g.finished == []


def test_anchor_requires_future_values_at_that_exact_root():
    assert qualifies([0.4, 0.4, 0.4])
    assert not qualifies([0.1, 0.7, 0.7, 0.7])
    assert not qualifies([0.9, 0.9, 0.9])
    assert not qualifies([0.2, 0.2])


def test_control_for_trigger_does_not_define_its_own_gain_label():
    rows = [
        {
            "astra": "pass",
            "mode": "play 1",
            "trials": [
                {"ppo": 4, "astra": 1, "values": [0.2, 0.2, 0.2]},
                {"ppo": 1, "astra": 2, "values": [0.3, 0.6, 0.8]},
            ],
        }
    ]
    rates = detection(rows)
    assert rates["high"]["hits"] == 0 and rates["others"]["hits"] == 1


def test_rare_bundle_score_excludes_tax_and_forced_sets():
    triple = Action("play", (10, 10, 10))
    o = SimpleNamespace(choices=(PASS, triple, Action("play", (6, 6, 13))))
    assert bundle_prob(o, [0.95, 0.04, 0.01]) == pytest.approx(0.05)
    assert bundle_prob(SimpleNamespace(choices=(triple,)), [1]) is None


def test_holdout_selection_is_per_deal_and_requires_disagreement():
    rows = [
        {"deal": i, "mode": "p", "astra": a, "trials": [{"ppo": p, "astra": q}]}
        for i, a, p, q in [
            (0, "a", 4, 1),
            (0, "a", 5, 1),
            (1, "a", 1, 4),
            (2, "p", 6, 1),
        ]
    ]
    assert extremes(rows, 4) == [1, 2]
