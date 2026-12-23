from dataclasses import replace

import pytest
import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_pair_advice import build, pilot, request
from experiments.dalmuti_pair_learning import families
from experiments.dalmuti_pair_policy import fit, load_pair, shift
from vlm_rl.envs.dalmuti import DalmutiGame, plays


def observation():
    game = DalmutiGame(seed=33)
    while game.choices[0].kind != "play":
        game.play(0)
    return game.observe(game.turn)


def test_advisor_sees_public_information_only_before_feedback():
    obs = observation()
    item = request(obs, 0, 1)
    assert "pilot" not in item["plan"]
    assert "hands" not in item["state"]
    assert len(item["state"]["legal"]) == len(obs.choices)
    assert "Compare the two" not in build("play", [item])["instructions"]
    assert (
        "Compare the two"
        in build("play", [request(obs, i, 2) for i in range(2)])["instructions"]
    )
    row = {"keep": [1] * 32 + [4], "spend": [2] * 32 + [1], "seed": 99}
    result = pilot(row, True)
    assert result["mean_place"] == {"keep": 1, "spend": 2}
    assert "seed" not in result


def test_placement_fit_matches_orientation_and_leaves_other_decisions_unchanged(
    tmp_path,
):
    model = TableAttention("split", width=8, layers=2).eval()
    lead = observation()
    a, b = families(lead)[0][:2]
    table = (12,)
    follow = replace(lead, table=table, choices=plays(lead.hand, table))
    inputs = [lead, follow]
    logits, v = model(model._inputs(inputs))
    for contextual in (False, True):
        policy = fit(model, [(0, lead, a, b, [1, 1], [4, 3])], contextual)
        changed, values = policy(policy._inputs(inputs))
        assert torch.equal(v, values)
        assert torch.equal(logits[1], changed[1])
        assert changed[0, a] - changed[0, b] > logits[0, a] - logits[0, b]
        for group in families(lead):
            torch.testing.assert_close(
                changed[0, group].logsumexp(0), logits[0, group].logsumexp(0)
            )
        path = tmp_path / "pair.pt"
        torch.save({"attention": model.config, "model": policy.state_dict()}, path)
        loaded = load_pair(path)
        torch.testing.assert_close(loaded(loaded._inputs(inputs))[0], changed)
    with pytest.raises(ValueError):
        fit(model, [(0, lead, a, a, [1], [3])], True)


def test_offset_of_pair_scores_cancels():
    logits = torch.tensor([[2.0, -1.0, 0.5]])
    q = torch.tensor([[0.1, -0.2, 0.2]])
    torch.testing.assert_close(shift(logits, q), shift(logits, q + 1))


def test_greedy_picks_learned_score_inside_family_preserving_mass():
    from experiments.dalmuti_pair_policy import concentrate

    logits = torch.tensor([1.0, 3.0, -2.0])
    out = concentrate(logits, torch.tensor([0.0, 0.1, 0.2]))
    assert torch.isneginf(out[:2]).all()
    torch.testing.assert_close(out[2], logits.logsumexp(0))
