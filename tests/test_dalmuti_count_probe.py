from dataclasses import replace

import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_count_probe import activations, count_metrics, readout
from experiments.dalmuti_world import encode
from vlm_rl.envs.dalmuti import DalmutiGame, plays


def test_diagnostics_match_frozen_transformer_and_ignore_padding():
    game = DalmutiGame(seed=93)
    while game.choices[0].kind != "play":
        game.play(0)
    lead = game.observe(game.turn)
    hand = (9, 12, 12, 12, 13)
    lead = replace(lead, hand=hand, choices=plays(hand, ()))
    response = replace(
        lead, table=(12,), last_player=lead.order[-1], choices=plays(hand, (12,))
    )
    obs = [lead, response]
    model = TableAttention(
        "split",
        width=8,
        layers=2,
        play_features=True,
        seat_features=True,
        hand_pool="both",
    ).eval()
    with torch.no_grad():
        model.actor_hand.weight.copy_(torch.eye(8) * 0.25)
        model.critic_hand.weight.fill_(0.1)
    out = activations(model, obs)
    x = model._inputs(obs)
    logits, value = model(x)
    torch.testing.assert_close(out["logit"][:, 0], logits[0, : len(lead.choices)])
    torch.testing.assert_close(out["cls"], model.encode(x))
    torch.testing.assert_close(out["pooled"], encode(model, [(o, 0) for o in obs])[0])
    torch.testing.assert_close(out["value"][:, 0], value)
    torch.testing.assert_close(
        out["value"], model.critic(out["cls"]) + out["critic_sum"]
    )
    torch.testing.assert_close(out["actor_sum"], model.actor_hand(out["hand_sum"]))
    assert out["counts"][:, 11].tolist() == [3, 3]
    assert out["length"].tolist() == [len(a.cards) for a in lead.choices]
    assert out["held"].tolist() == [hand.count(a.cards[0]) for a in lead.choices]
    # Three twelves plus a jester use four cards, only three of which are twelves.
    assert out["held"][out["length"] == 4].tolist() == [3]
    assert len(out["copies"]) == 2 * len(hand)
    assert not out["pair_diff"].eq(0).any()
    assert not out["hidden"].requires_grad


def test_rare_twelves_are_scored_on_actual_holdings_only():
    counts = torch.zeros(3, 13)
    counts[:, 11] = torch.tensor([4, 5, 6])
    estimate = counts.clone()
    estimate[:, 11] = torch.tensor([5, 4, 6])
    rare = count_metrics(counts, estimate)["five_plus_twelves"]
    assert rare == {"n": 2, "correct": 1, "mae": 0.5}


def test_probe_fits_only_training_statistics():
    x = torch.arange(10).float().view(-1, 1)
    y = x[:, 0] * 2 + 3
    q = torch.tensor([[2.0], [13.0]])
    torch.testing.assert_close(
        readout(x, y, q, 0.0), torch.tensor([7.0, 29.0]).double()
    )
