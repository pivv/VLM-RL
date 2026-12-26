from dataclasses import replace

import numpy as np
import torch

from experiments.mahjong_context_probe import gradients, sensitivity, swap_scores
from vlm_rl.rollout import PolicyStep, Rollout

from .test_hand_forecast import views
from .test_placement import policy


def test_score_swap_is_paired_and_preserves_the_original_and_offer():
    model = policy()
    raw, _, won = views()
    original = model.encode(raw)
    assert swap_scores(original) is None
    scores = (390, 190, 210, 210)
    encoded = model.encode(replace(raw, scores=scores))
    snapshot = encoded.state.copy()
    swapped = swap_scores(encoded)
    assert swapped.state[0] == snapshot[1]
    np.testing.assert_array_equal(encoded.state, snapshot)
    np.testing.assert_array_equal(swapped.state[4:], snapshot[4:])
    assert swapped.choices is encoded.choices
    assert swap_scores(model.encode(replace(won, scores=scores))) is None
    poor = model.encode(replace(raw, scores=(3, 497, 250, 250)))
    assert swap_scores(poor) is None
    result = sensitivity(model, [encoded, original])
    assert result["n"] == 1 and 0 <= result["mean_tv"] <= 1


def test_gradients_reach_separate_score_projections_without_an_optimizer_step():
    model = policy()
    obs = [model.encode(replace(o, scores=(400, 200, 200, 200))) for o in views()[:2]]
    with torch.no_grad():
        logits, v = model(model._inputs(obs))
    steps = tuple(
        PolicyStep(o, 0, float(i), float(lp[0]), float(x))
        for i, (o, lp, x) in enumerate(zip(obs, logits.log_softmax(-1), v, strict=True))
    )
    targets = np.zeros(model.opponents.target_shape, dtype=np.int8)
    labels = [(targets, None, None, i) for i in range(len(obs))]
    results = gradients(
        model,
        [Rollout(steps, 0.0, True, False)],
        labels,
        {"gae_lambda": 0.8, "value_lambda": 0.95, "minibatch": 2, "call_aux": 0.1},
        1337,
    )
    for src, dest in (
        ("ppo", "actor"),
        ("value", "critic"),
        ("observer", "public"),
        ("rank", "actor"),
    ):
        assert results[src][dest + ".scores"] > 0
        assert all(
            results[src][k] is None for k in {"actor", "critic", "public"} - {dest}
        )
    assert all(p.grad is None for p in model.parameters())
