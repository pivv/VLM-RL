from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from vlm_rl.envs.mahjong import dora_forecast as df
from vlm_rl.envs.mahjong import wu_link, wu_suits


def test_hidden_bonuses_before_discard_and_stacked_indicators():
    players = [
        SimpleNamespace(hand=hand, pons=[[18, 19, 17]])
        for hand in ([88], [52, 53], [16, 17], [])
    ]
    view = SimpleNamespace(seat=2, indicators=[12, 13, 48], game_type=169)
    board = SimpleNamespace(players=players)
    codes = df.target(board, view)
    assert codes == (4 | 32, 0, 128, 2 | 64)
    amount, reds = df.labels(torch.tensor([codes]))
    assert amount.tolist() == [[4, 0, 0, 2]]
    assert reds.tolist() == [[[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 0]]]
    view.game_type |= 2
    assert df.target(board, view) == (260, 256, 256, 258)
    old = torch.zeros((1, wu_link.WIDTH - 4), dtype=torch.int16)
    assert (wu_link.dora_targets(old) == -1).all()
    assert (wu_link.concealed_targets(old) == 0).all()


def test_public_red_mask_missing_and_count_control():
    head = df.DoraHead(8)
    events = torch.zeros((2, 3, 12), dtype=torch.long)
    events[:, 0:2, :2] = torch.tensor([2, 4])  # two 4m indicators
    events[0, 2, :2] = torch.tensor([3, 39])  # exposed red 5m
    mult = torch.zeros(2, 34)
    mult[:, 4] = 2
    seen = torch.zeros_like(mult)
    seen[0, 4] = 0.75
    seen[1, 4] = 1.0
    faces = torch.randn(2, 4, 34, 8, requires_grad=True)
    raw = head(faces, torch.randn(2, 4, 8), mult, seen, events)
    bonus, red = df.estimates(raw)
    assert (raw[0, :, 3:21] == df.MASK).all()
    assert (bonus[0] <= 2).all() and not bonus[1].any()
    assert not red[0, :, 0].any() and (red.sum(1) <= 1).all()
    assert not bonus.requires_grad and not red.requires_grad
    logits = torch.full((2, 4, 34, 5), -1e4)
    logits[..., 1] = 0
    assert (df.from_counts(logits, events) == 2).all()
    missing = torch.full((2, 4), -1, dtype=torch.int16)
    assert sum(df.losses(raw, missing).values()) == 0
    disabled = torch.full_like(missing, 256)
    assert df.losses(raw, disabled)["red_owner"] == 0
    truth = missing.clone()
    truth[0] = torch.tensor([2, 64, 0, 0])
    loss = sum(df.losses(raw, truth).values())
    loss.backward()
    assert loss.isfinite() and not faces.grad[1].any()
    assert faces.grad[0, :, 4].abs().sum() > 0
    assert faces.grad[0, :, 13].abs().sum() > 0


def test_actor_bonus_channels_back_in_actor_suit_order():
    raw = torch.zeros(1, 4, 24, requires_grad=True)
    scores = SimpleNamespace(contribution=torch.zeros(1, 3, 14, requires_grad=True))
    suits = wu_suits.View(torch.tensor([[2, 0, 1]]))
    inputs = df.actor_inputs(raw, torch.tensor([[39, 48]]), scores, suits)
    assert inputs.shape == (1, 4, 7) and not inputs.requires_grad
    assert inputs[0, 1].tolist() == pytest.approx([0.5, 0.2, 0, 0, 0.2 / 3, 0.5, 0.5])
    assert inputs[0, 0].tolist() == pytest.approx([0.5, 0.2, 0.2, 0.2, 0.2, 0, 0])
    assert df.winning(scores)[0, 0].tolist() == [6.5, 1.5]


@torch.no_grad()
def test_public_suit_recovery_and_actor_order_for_all_permutations():
    from experiments import mahjong_wu_audit as audit

    from .test_wu_responses import build_policy
    from .test_wu_suits import rename, sample

    model = build_policy("--public-interaction")
    for tower in (model.actor_table, model.critic_table, model.opponents.tiles):
        tower.green.weight.zero_()
    model.actor_dora.weight.normal_(std=0.2)
    obs = sample()
    orders = list(permutations(range(3)))
    result = audit.predict(model, [rename(obs, p) for p in orders], 6)
    for i, perm in enumerate(orders):
        for key in ("p.hidden_dora", "p.count_dora", "p.win_bonus", "actor"):
            torch.testing.assert_close(
                result[key][0], result[key][i], atol=1e-5, rtol=1e-5
            )
        red = result["p.hidden_red"]
        torch.testing.assert_close(red[0], red[i][:, list(perm)])
