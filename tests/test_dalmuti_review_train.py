from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_goal_eval import evaluate
from experiments.dalmuti_league import League
from experiments.dalmuti_rehearsal import Rehearsal
from experiments.dalmuti_review_eval import SharedOpponent, play
from experiments.dalmuti_review_train import Demonstration, ReviewLoss, select


def candidate(mode="extend", *, score=0.8, achieved=True):
    return {
        "case": 1,
        "repeat": 0,
        "mode": mode,
        "moves": ("first", "second"),
        "control": 0.2,
        "handoff": 0.5,
        "achieved": True,
        "alternatives": [{"moves": ("third",), "score": score, "achieved": achieved}],
    }


def test_incremental_gain_only_applies_to_added_moves():
    row = candidate()
    selected = select([row], reviewed=True)
    assert len(selected) == 2
    by_kind = {d.kind: d for d in selected}
    base, extension = by_kind["initial"], by_kind["extend"]
    assert base.steps == ("first", "second") and extension.steps == ("third",)
    assert base.weight == pytest.approx(0.3) and extension.weight == pytest.approx(0.3)
    assert select([row], reviewed=False) == [base]
    # A revision starts over at the original decision.
    (revision,) = select([candidate("revise")], reviewed=True)
    assert revision.steps == ("third",) and revision.weight == pytest.approx(0.6)


def test_imitation_requires_achieved_goal_and_positive_actual_gain():
    row = candidate(score=0.4)
    assert [d.kind for d in select([row], reviewed=True)] == ["initial"]
    row["achieved"] = False
    assert not select([row], reviewed=True)
    row["alternatives"] = [
        candidate(achieved=False)["alternatives"][0],
        candidate(score=0.49)["alternatives"][0],
    ]
    assert not select([row], reviewed=True)
    # Improving over a poor handoff is insufficient if PPO was better.
    row["handoff"] = 0.05
    row["alternatives"] = [candidate(score=0.1)["alternatives"][0]]
    assert not select([row], reviewed=True)
    with pytest.raises(ValueError, match="normalized"):
        select([candidate(score=float("nan"))], reviewed=True)


def test_mass_is_independent_of_duplicate_trials_and_rollout_counts():
    row = candidate()
    twice = {**row, "alternatives": row["alternatives"] * 2}
    for records in ([row], [twice], [twice] * 5):
        assert sum(d.weight for d in select(records, reviewed=True)) == pytest.approx(
            0.6
        )
    null = {**row, "case": 2, "achieved": False, "alternatives": []}
    assert sum(d.weight for d in select([twice, null], reviewed=True)) == pytest.approx(
        0.3
    )


def test_demo_averages_over_steps_and_does_not_use_critic_or_ppo_ratio():
    actor = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    value = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
    steps = [SimpleNamespace(obs=i, action=2) for i in range(3)]
    samples = [
        Demonstration(1, 0, "initial", steps[:2], 0.4),
        Demonstration(2, 0, "extend", steps[2:], 0.3),
    ]
    extra = ReviewLoss(None, [], samples, protect=False)
    model = SimpleNamespace(evaluate=lambda obs, actions: (actor[obs], value, None))
    loss = extra(model, 0, 0, 2)
    loss.backward()
    torch.testing.assert_close(actor.grad, torch.tensor([-0.04, -0.04, -0.06]))
    assert value.grad is None


def test_anchor_uses_frozen_policy_and_values_without_historical_returns():
    class Model:
        def __init__(self, x):
            self.logits = torch.tensor([[x, 0.0]], requires_grad=True)
            self.value = torch.tensor([x], requires_grad=True)

        def _inputs(self, obs):
            return obs

        def __call__(self, obs):
            return self.logits, self.value

    steps = [SimpleNamespace(obs=SimpleNamespace(choices=[1, 2]))]
    old, new = Model(0.0), Model(1.0)
    anchor = Rehearsal(old, [SimpleNamespace(steps=steps)], 4.0, value_weight=0.25)
    loss = anchor(new, 0, 0, 1)
    loss.backward()
    assert new.logits.grad[0, 0] > 0 and new.value.grad.item() == pytest.approx(0.5)
    assert old.logits.grad is None and old.value.grad is None


@pytest.mark.parametrize("with_pool", [False, True])
def test_paired_evaluation_matches_existing_sampler(with_pool):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(713)
        actors = {key: TableAttention("split", 16, 2).eval() for key in ["a", "b"]}
        pool = None
        if with_pool:
            pool = League()
            for i, m in enumerate(actors.values()):
                pool.publish(i, m)
        expected = {
            k: evaluate(m, pool, "policy", 6, batch=4, seed=256)["outcomes"]
            for k, m in actors.items()
        }
        if pool:
            pool.models = {k: SharedOpponent(m) for k, m in pool.models.items()}
        actual = play(actors, pool, 256, 6, 4)
        assert {k: v["outcomes"] for k, v in actual.items()} == expected
    finally:
        torch.set_num_threads(threads)
