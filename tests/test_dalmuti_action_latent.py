from dataclasses import replace

import pytest
import torch

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_action_latent import (
    focus,
    inspect_batch,
    paired_geometry,
    radius,
    ranked,
)
from experiments.dalmuti_dual import SampledHandPolicy
from vlm_rl.envs.dalmuti import JESTER, Action, plays


def states():
    observations = list(openings(2, 77))
    for o, hand in zip(
        observations,
        [(5, 8) + (12,) * 5 + (JESTER,), (8, 9, 10) + (12,) * 6],
        strict=True,
    ):
        yield replace(o, hand=hand, choices=plays(hand, ()))


@torch.inference_mode()
def test_trace_uses_real_queries_gate_and_logits():
    model = SampledHandPolicy(width=16, layers=1, decoder_layers=2).eval()
    obs = list(states())
    response = replace(
        obs[0],
        table=(11,),
        last_player=obs[0].order[-1],
        choices=plays(obs[0].hand, (11,)),
    )
    obs.append(response)
    scores, _ = model(model._inputs(obs))
    z, p = inspect_batch(model, obs)
    torch.testing.assert_close(p, scores.softmax(-1))
    assert z["final"].shape == (
        sum(a.kind == "play" for o in obs for a in o.choices),
        32,
    )
    torch.testing.assert_close(z["residual1"], z["query"] + z["delta1"])
    torch.testing.assert_close(z["residual2"], z["block1"] + z["delta2"])
    a, b, c = [
        obs[0].choices.index(Action("play", cards))
        for cards in ((12,) * 4, (12,) * 5, (12,) * 4 + (JESTER,))
    ]
    for q in z.values():
        torch.testing.assert_close(q[a, :16], q[c, :16])
        torch.testing.assert_close(q[a, 16:], q[b, 16:])
    assert not torch.equal(z["query"][a, :16], z["query"][b, :16])
    assert not torch.equal(z["query"][a, 16:], z["query"][c, 16:])
    other = len(obs[0].choices) + obs[1].choices.index(Action("play", (12,) * 5))
    torch.testing.assert_close(z["query"][b], z["query"][other])
    assert not torch.equal(z["delta1"][b], z["delta1"][other])
    result = focus(model, obs[:2])
    assert result["geometry"]["query"]["same_action_gap"] == 0
    assert result["geometry"]["delta1"]["same_action_gap"] > 0
    torch.testing.assert_close(torch.tensor(result["p4_p5"])[0], p[0, [a, b]])
    assert all(not block.cross._forward_hooks for block in model.decoder.blocks)
    torch.testing.assert_close(model(model._inputs(obs))[0], scores)


def test_distance_in_full_space_and_one_vote_per_deal():
    z = torch.tensor(
        [
            [0.0, 0.0, 9.0, 9.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [3.0, 6.0, 0.0, 0.0],
        ]
    )
    m = paired_geometry(z, torch.tensor([[0, 1], [2, 3]]))
    assert m["same_state_gap"] == 5
    assert m["same_action_gap"] == 2
    assert m["explained"] == pytest.approx(1)
    d = radius(
        torch.tensor([[0.0], [0.1], [3.0], [4.0]]),
        torch.tensor([[0.0]]),
        [8, 8, 1, 3],
        k=2,
    )
    assert d.item() == pytest.approx(1.5)
    rows = {(i, 0): {"actions": ["a", "b"]} for i in (1, 2)}
    top = ranked(rows, {(1, 0, 0): 2, (1, 0, 1): 3, (2, 0, 1): 1}, 2)
    assert [(r["deal"], r["action"]) for r in top] == [(1, "b"), (2, "b")]
