from types import SimpleNamespace

import pytest
import torch

from experiments.blackjack_prompt import prompt
from experiments.codebook import STATES, action_values
from experiments.policy import BlackjackTransformer
from vlm_rl.envs.blackjack import BasicBlackjack as Blackjack
from vlm_rl.envs.blackjack import score
from vlm_rl.intervention import Request, Trigger
from vlm_rl.rollout import collect_many
from vlm_rl.transformer import PatchTransformer


def test_score_ace_and_rng_snapshot():
    assert score((1, 1)) == (12, True)
    assert score((1, 1, 10)) == (12, False)
    env = Blackjack()
    obs = env.reset(777)
    state = env.snapshot()
    expected = env.step(1)
    assert env.restore(state) == obs
    assert env.step(1) == expected


def test_codebook_reference():
    assert len(set(STATES)) == 280
    for obs, hit in [
        ((16, 10, 0), True),
        ((16, 6, 0), False),
        ((18, 9, 1), True),
        ((18, 7, 1), False),
    ]:
        stand_ev, hit_ev = action_values(*obs)
        assert (hit_ev > stand_ev) == hit


@pytest.mark.parametrize("causal", [False, True])
def test_frozen_policy_agrees_with_optimization(causal):
    policy = BlackjackTransformer(causal=causal).eval()
    original = collect_many(Blackjack, policy, range(16), 22)
    selected = Trigger(1, 0.1, windows=(1,), metric="entropy").select(
        original, policy=policy, update=20
    )
    assert len(selected) == 1
    steps = [s for o in original for s in o.rollout.steps]
    lp, v, h = policy.evaluate([s.obs for s in steps], [s.action for s in steps])
    torch.testing.assert_close(lp, torch.tensor([s.log_prob for s in steps]))
    torch.testing.assert_close(v, torch.tensor([s.value for s in steps]))
    assert h.shape == lp.shape


def test_pixel_input_uses_same_interface():
    policy = PatchTransformer(6)
    obs = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    assert policy.tokenize(obs).shape == (2, 49, 64)
    logp, v, h = policy.evaluate(obs, [1, 2])
    assert logp.shape == v.shape == h.shape == (2,)
    (logp + v + h).mean().backward()
    assert policy.patches.weight.grad is not None


def test_structured_api_and_budget():
    pytest.importorskip("openai")
    from vlm_rl.astra import AstraGuide

    requests = []

    def respond(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            status="completed", usage=None, output_text='{"actions":["hit"]}'
        )

    guide = AstraGuide(
        prompt,
        {"stand": 0, "hit": 1},
        max_calls=1,
        client=SimpleNamespace(responses=SimpleNamespace(create=respond)),
    )
    request = Request((16, 10, 1), (), 1)
    assert guide(request).actions == (1,)
    assert requests[0]["model"] == "gpt-6.3-astra"
    assert requests[0]["text"]["format"]["strict"]
    assert "16" in requests[0]["input"]
    with pytest.raises(ValueError, match="budget"):
        guide(request)
    assert len(requests) == 1


def test_public_histories_can_flip_optimal_action_in_one_deck():
    from experiments.counting_probe import probe

    stand, hit = probe((10,) * 12)
    assert hit > stand
    stand, hit = probe((2, 3, 4) * 4)
    assert stand > hit


def test_exact_evaluation_and_always_hit_bust():
    from experiments.codebook import exact_outcome

    assert exact_outcome([1.0] * len(STATES)) == pytest.approx((0, -1))
    optimal = [int(hit > stand) for stand, hit in (action_values(*s) for s in STATES)]
    assert exact_outcome(optimal) == pytest.approx((0.429457108, -0.046555977))
