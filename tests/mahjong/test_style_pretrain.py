"""No exposure is not a negative. No profile is not another player's profile."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch

from experiments.mahjong_observer_fit import model
from experiments.mahjong_style_joint import light_input, stack
from experiments.mahjong_style_pretrain import (
    StylePrior,
    sample_ids,
    select_games,
    tensors,
    terms,
)
from experiments.mahjong_style_prior import prior_for_seat
from experiments.mahjong_style_report import adjusted_rand, brier_sum, swap
from experiments.mahjong_style_targets import INDEX, TASKS, label_hand
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history_encoder import SeatStyle, StyleCondition
from vlm_rl.envs.mahjong.player_history import PublicResult

from .test_player_history import start
from .test_riichi_kan import READY, deal, discard_draw


def test_subsets_windows_and_no_time_travel():
    a = select_games(100, 10)
    b = select_games(100, 25)
    assert set(a) < set(b)
    assert np.all(np.diff(a.reshape(-1, 4)) == 1)
    with pytest.raises(ValueError, match="future"):
        prior_for_seat(None, 10, [(10, 1)], 64)
    rows, n = sample_ids(np.array([0, 2, 30, 1]), 16, 4, np.random.default_rng(7))
    assert n.tolist() == [0, 2, 16, 1]
    assert rows[0].tolist() == [-1] * 4
    assert rows[1].tolist() == [0, 1, -1, -1]
    assert np.all(np.diff(rows[2]) > 0) and 2 <= rows[2, 0] < rows[2, -1] < 18
    assert rows[3].tolist() == [32, -1, -1, -1]


def test_masked_rate_loss_and_equal_face_weight():
    scores = torch.zeros(2, len(TASKS), requires_grad=True)
    counts = torch.zeros(2, 2, len(TASKS))
    counts[0, :, INDEX["open"]] = torch.tensor([1, 3])
    counts[0, 1, INDEX["hold_0"] : INDEX["hold_0"] + 34] = 1
    terms(scores, counts).sum().backward()
    assert torch.count_nonzero(scores.grad[1]) == 0
    assert scores.grad[0, INDEX["win_8000"]] == 0
    assert scores.grad[0, INDEX["open"]].item() == pytest.approx(1 / 6)
    assert scores.grad[0, INDEX["hold_0"]].item() == pytest.approx(0.5 / 34)


def test_next_hand_targets_only_where_observable_and_late_turns_are_censored():
    b = deal(READY, [23])
    raw = [p.hand[:] for p in b.board.players]
    tile = raw[0].pop()
    events = [
        ("init", False, [112], raw, [], [], 0, 0, 0, 0, [250] * 4),
        ("tuvw", 0, tile),
        ("defg", 0, tile, None),
    ]
    y, n = np.zeros((2, 4, len(TASKS)), np.int32)
    label_hand(events, [ET.fromstring("<ryuukyoku/>")], y, n)
    assert y[0, INDEX["ever_ready"]] == 1 and y[0, INDEX["wait_penchan"]] == 1
    assert n[0, INDEX["ready_0"]] == 0 and n[0, INDEX["active_0"]] == 1
    assert n[:, INDEX["win_8000"]].sum() == 0
    assert n[:, INDEX["accept"]].sum() == 0
    assert y[0, INDEX["dama"]] == 1


def test_cluster_agreement_requires_more_than_label_names():
    a = np.array([0, 0, 1, 1])
    assert adjusted_rand(a, 1 - a) == 1
    assert adjusted_rand(a, np.array([0, 1, 0, 1])) == pytest.approx(-0.5)
    assert swap(np.arange(8)).tolist() == [1, 2, 3, 0, 5, 6, 7, 4]
    assert brier_sum(1, 3, 0.1) == pytest.approx(0.9**2 + 2 * 0.1**2)


def profile():
    b = start()
    for seat in (1, 2, 3):
        b.observe(PublicMove(seat, "discard", (seat * 4,)))
    h = [b.finish(i, PublicResult(draw=True)) for i in (1, 2, 3)]
    x = {
        "board": np.stack([r.board for r in h]),
        "result": np.stack([r.result for r in h]),
        "actions": np.concatenate([r.actions for r in h]),
        "lengths": np.array([0, 1, 1, 1]),
        "sizes": np.ones(3, dtype=int),
    }
    return x


def test_z_joint_wn_parity_and_gradients():
    policy = model("wn", 1222).eval()
    b = deal(READY, [23, 24])
    discard_draw(b, 0, "riichi")
    while b.choices[0].kind == "pass":
        b.play(0)
    obs = b.observation
    style = StylePrior(torch.zeros(len(TASKS)), 64).eval()
    x = profile()
    z, _ = style(*tensors(x, 64, None, None, np.arange(4)))
    assert z[0].count_nonzero() == 0
    empty, base = style(*tensors(x, 64, None, None, [0]))
    assert empty.count_nonzero() == base.count_nonzero() == 0
    adapter = SeatStyle(policy.public_state.out_features, 8)
    correction = StyleCondition(adapter, z[None])
    assert correction.select([0, 0]).styles.shape == (2, 4, 8)
    with torch.no_grad():
        original = policy(
            policy._inputs([policy.encode(obs)]),
            observer_only=True,
            seat_memory=correction,
        )
    live = policy.discard_observers(*stack([light_input(obs)]), seat_memory=correction)
    for a, c in zip(original[:3], live[:3], strict=True):
        torch.testing.assert_close(a, c)
    torch.testing.assert_close(live[3].position_logits, original[3].position_logits)
    live[0][..., 0].sum().backward()
    for w in (
        style.history.face.weight,
        adapter.gate.weight,
        policy.public_state.weight,
    ):
        assert w.grad is not None and w.grad.abs().sum() > 0
    assert style.readout.weight.grad is None
