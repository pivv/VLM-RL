import json
from types import SimpleNamespace

import pytest
import torch

from experiments.blackjack_prompt import make_guide, prompt
from experiments.policy import WagerTransformer
from vlm_rl.envs.blackjack import (
    DECLINE,
    DOUBLE,
    HIT,
    INSURE,
    SPLIT,
    STAND,
    SURRENDER,
    Blackjack,
)
from vlm_rl.intervention import Request, Trigger
from vlm_rl.rollout import PolicyStep, collect_many
from vlm_rl.training import collect_batch


def deal(*cards):
    env = Blackjack()
    env.draw = iter(cards).__next__
    env.reset(0)
    return env


@pytest.mark.parametrize(
    "cards,action,profit",
    [
        ((5, 6, 6, 10, 10, 10), DOUBLE, 2),
        ((10, 6, 6, 10), DOUBLE, -2),
        ((5, 6, 9, 8, 10), DOUBLE, 0),
        ((10, 6, 6), SURRENDER, -0.5),
        ((1, 10, 6), STAND, 1.5),
        ((10, 1, 10, 1), STAND, 0),
        ((10, 9, 10, 1), STAND, -1),
        ((10, 8, 1, 10), INSURE, 0),
        ((10, 8, 1, 10), DECLINE, -1),
        ((10, 1, 1, 10), INSURE, 1),
        ((10, 1, 1, 9), INSURE, 1),
        ((1, 1, 6, 10, 10, 10, 10), SPLIT, 2),
        ((10, 7, 6, 1), STAND, 0),
    ],
)
def test_net_profit(cards, action, profit):
    env = deal(*cards)
    result = env.step(action)
    assert (
        result.terminated and result.reward == profit and not result.observation.legal
    )
    with pytest.raises(ValueError):
        env.step(STAND)


def test_split_double_one_dealer():
    env = deal(8, 8, 6, 3, 10, 10, 10, 10)
    first = env.step(SPLIT)
    assert first.reward == 0 and first.observation.hands == ((8, 3), (8,))
    assert first.observation.legal == (STAND, HIT, DOUBLE)
    second = env.step(DOUBLE)
    assert second.reward == 0 and second.observation.active == 1
    assert second.observation.bets == (2, 1)
    assert env.step(STAND).reward == 3


def test_split_mixed_and_bust():
    env = deal(8, 8, 9, 9, 10, 10, 8)
    env.step(SPLIT)
    assert env.step(HIT).reward == 0
    assert env.step(STAND).reward == 0


def test_resplit_limit_and_actions_after_hit():
    env = deal(2, 2, 6, 2, 2, 2, 4)
    for _ in range(3):
        obs = env.step(SPLIT).observation
    assert len(obs.hands) == 4 and SPLIT not in obs.legal
    assert env.step(HIT).observation.legal == (STAND, HIT)


def test_peek_before_late_surrender_and_insurance_cost():
    env = deal(7, 9, 1, 9)
    assert env.observation().legal == (INSURE, DECLINE)
    assert SURRENDER in env.step(INSURE).observation.legal
    assert env.step(SURRENDER).reward == -1
    env = deal(10, 8, 1, 2, 10, 7)
    env.step(DECLINE)
    # After the failed peek, skip the impossible ten and use seven.
    assert env.step(STAND).reward == 0


def test_split_snapshot_and_invalid_action():
    env = Blackjack()
    env.reset(938)
    first = env.step(SPLIT)
    snapshot = env.snapshot()
    with pytest.raises(ValueError):
        env.step(SURRENDER)
    assert snapshot == env.snapshot()
    second = env.step(DOUBLE)
    result = env.step(STAND) if not second.done else None
    assert env.restore(snapshot) == first.observation
    assert env.step(DOUBLE) == second
    if result:
        assert env.step(STAND) == result


@pytest.mark.parametrize("causal", [True, False])
def test_policy_masks_rollouts_and_training(causal):
    torch.manual_seed(1)
    policy = WagerTransformer(causal=causal).eval()
    runs = collect_many(Blackjack, policy, range(96), 96)
    steps = [s for r in runs for s in r.rollout.steps]
    assert all(s.action in s.obs.legal for s in steps)
    obs = [s.obs for s in steps]
    inputs = policy._inputs(obs)
    logits, _ = policy(inputs)
    assert torch.equal(torch.isfinite(logits), inputs[2])
    lp, v, h = policy.evaluate(obs, [s.action for s in steps])
    torch.testing.assert_close(lp, torch.tensor([s.log_prob for s in steps]))
    (lp + v + h).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters())


def test_public_trajectory_prompt_without_background():
    env = Blackjack()
    start = env.reset(938)
    current = env.step(SPLIT).observation
    request = Request(current, (PolicyStep(start, SPLIT, 0.0, -3.1234, 42.7),), 1)
    data = json.loads(prompt(request))
    assert "background" not in data
    assert data["trajectory"] == [
        {
            "state": json.loads(prompt(Request(start, (), 1)))["current"],
            "action": "split",
            "reward": 0,
        }
    ]
    assert data["current"]["hands"] == [[8, 10], [8]]
    assert data["current"]["legal_actions"] == ["stand", "hit", "double_down"]
    assert "42.7" not in prompt(request) and "-3.1234" not in prompt(request)


@pytest.mark.parametrize("name,action", [("split", SPLIT), ("double_down", DOUBLE)])
def test_one_decision_original_can_branch_with_astra(name, action):
    pytest.importorskip("openai")

    class Stand:
        def act(self, obs):
            return STAND, 0.0, 0.0

    guide = make_guide(True, 1)
    requests = []

    def respond(**payload):
        requests.append(payload)
        return SimpleNamespace(
            status="completed",
            usage=None,
            output_text=json.dumps({"actions": [name], "strategy": "Test effect."}),
        )

    guide.client = SimpleNamespace(responses=SimpleNamespace(create=respond))
    batch = collect_batch(
        Blackjack(),
        Stand(),
        seeds=[938],
        horizon=96,
        update=2,
        trigger=Trigger(
            0.5,
            0.1,
            (1,),
            warmup_updates=2,
            metric="gap",
            eligible=lambda obs, k: action in obs.legal,
        ),
        guide=guide,
    )
    assert len(batch.originals[0].rollout.steps) == 1
    (branch,) = batch.branches
    assert branch.guided[0].action == action and branch.strategy == "Test effect."
    assert branch.error is None and len(requests) == 1
    data = json.loads(requests[0]["input"])
    assert data["trajectory"] == []
    schema = requests[0]["text"]["format"]["schema"]
    assert (
        schema["properties"]["actions"]["items"]["enum"]
        == data["current"]["legal_actions"]
    )
    assert "strategy" in schema["required"]


def test_held_out_rule_answers_and_codebook():
    from pathlib import Path

    from experiments.astra_rules import grade, payload
    from experiments.wager_codebook import cases, initial_values, stand
    from vlm_rl.envs.blackjack import NAMES

    path = Path(__file__).resolve().parents[1] / "docs/blackjack/astra_rules.json"
    response = json.loads(path.read_text())
    assert grade(response["answers"]) == response["grade"]
    assert "background" not in json.loads(payload()["input"])
    assert sum(SURRENDER in obs.legal for obs, _ in cases()) == 540
    assert sum(INSURE in obs.legal for obs, _ in cases()) == 55
    assert stand(21, 10) > 0
    best = []
    for a, b, up in [(5, 6, 6), (8, 8, 6), (10, 10, 6), (10, 6, 10)]:
        values = initial_values(a, b, up)
        assert set(values) == set(deal(a, b, up, 7).observation().legal)
        best.append(NAMES[max(values, key=values.get)])
    assert best == response["answers"]["decisions"]
    assert initial_values(1, 1, 6)[SPLIT] == pytest.approx(
        2 * sum(stand(11 + c, 6) for c in (*range(1, 11), 10, 10, 10)) / 13
    )


def test_plateau_proxy_requires_room_and_stability():
    from experiments.blackjack_plateau import persistent

    assert persistent([0.18, 0.17, 0.17, 0.175, 0.18])
    assert not persistent([0.01] * 5)
    assert not persistent([0.18, 0.17, 0.10, 0.13, 0.18])


def test_call_cadence_after_warmup(monkeypatch, capsys):
    from experiments import blackjack
    from vlm_rl.intervention import Plan

    class LocalGuide:
        calls = input_tokens = cached_tokens = output_tokens = 0
        model = "local-test"

        def __call__(self, request):
            self.calls += 1
            return Plan((request.observation.legal[0],))

    guide = LocalGuide()
    monkeypatch.setattr(blackjack, "make_guide", lambda *args: guide)
    metrics = blackjack.run(
        mode="astra",
        seed=12,
        updates=9,
        episodes=16,
        eval_episodes=10,
        calls=3,
        metric="random",
        horizon=1,
        call_interval=2,
        device="cpu",
    )
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [row["update"] for row in rows[:-1]] == [2, 4, 6]
    assert metrics["calls"] == 3


def test_double_draws_one_card_and_resolves_dealer_even_below_17():
    # Hard 11 + 3 = 14. A normal hit would leave the choice to the player.
    # Dealer's 6 + 10 must still draw the last 10 and bust.
    cards = (5, 6, 6, 3, 10, 10)
    hit = deal(*cards).step(HIT)
    doubled = deal(*cards).step(DOUBLE)
    assert hit.observation.hands == doubled.observation.hands == ((5, 6, 3),)
    assert not hit.done and hit.observation.legal == (STAND, HIT)
    assert doubled.observation.bets == (2,)
    assert doubled.terminated and doubled.reward == 2
