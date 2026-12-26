"""The WK replay experiment must use the same inference path as the actor."""

from dataclasses import replace

import numpy as np
import torch

from experiments.mahjong_observer_fit import model
from vlm_rl.envs.mahjong import safety
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.env import PublicMove

from .test_action_critic import batch
from .test_grouped_responses import chi_table
from .test_open_yaku import pon_offer
from .test_t_inputs import policy


def test_observers_skip_policy_and_keep_wait_heads():
    p = model("base", 1).eval()
    x = p._inputs(batch())
    with torch.no_grad():
        _, _, *normal = p(
            x,
            predictions=True,
            public_predictions=True,
            count_predictions=True,
            wait_predictions=True,
            forecast_predictions=True,
        )
    heads = p(x, observer_only=True)
    torch.testing.assert_close(heads, normal, check_device=True)
    z, _, _, seat, f = heads
    assert f.details.deal_in is None and p.hand_observer.deal_in is None
    assert z.shape[-1] > 35 and seat.shape_logits.shape[1:] == (4, 34, 7)
    assert f.details.wait_logits.shape[-2:] == (34, 15)
    (z[..., 0].sum() + f.logits[..., 0].sum()).backward()
    for net in (p.actor_decoder, p.critic_features):
        assert all(q.grad is None and not q.requires_grad for q in net.parameters())
    for net in (p.public_encoder, p.hand_observer.encoder):
        assert any(
            q.grad is not None and q.grad.abs().sum() > 0 for q in net.parameters()
        )


def test_pon_spends_safe_pair_and_chi_can_spend_another_safe_tile():
    p = policy("WK")
    t = pon_offer(31)
    rows = p.encode(t.observation).outcomes
    # The offered white dragon is safe against its discarder at relative seat 3.
    assert rows[rows[:, yd.PARENT] == 1, -4:-2].tolist() == [[1, 2]]
    assert not rows[rows[:, yd.PARENT] == 2, -4:-2].any()
    view = chi_table().observation
    seats = list(view.seats)
    seats[2] = replace(
        seats[2],
        discards=(3, 111),
        called=(False, False),
        reach_discards=(False, False),
    )
    rows = p.encode(replace(view, seats=tuple(seats))).outcomes
    # 1m is locked into 123m. Discarding East spends the other safe face.
    chi = rows[rows[:, yd.PARENT] == 2]
    assert len(chi) > 1 and set(chi[:, -8]) == {0, 1}
    assert not chi[chi[:, yd.FOLLOWUP] == 28, -8:].any()
    assert rows[rows[:, yd.PARENT] == 1, -8:-6].tolist() == [[2, 2]]


def test_reserve_excludes_same_cycle_and_tracks_riichi_intersection():
    v = chi_table().observation
    seats = list(v.seats)
    seats[2] = replace(seats[2], discards=(16, 32), reached=True)
    seats[3] = replace(seats[3], discards=(17,), reached=True)
    obs = replace(v, seats=tuple(seats), history=(PublicMove(0, "discard", (4,)),))
    assert safety.face_safety(obs)[2, 1] == safety.SAME_CYCLE
    counts = np.bincount([1, 4, 4, 8], minlength=34)
    assert safety.remaining_reserves(safety.reserve_faces(obs), counts).tolist() == [
        2,
        3,
        1,
        2,
        0,
        0,
        1,
        2,
    ]


def test_recorded_copy_keeps_red_five_and_tsumogiri_distinct():
    from experiments.mahjong_observer_data import recorded_action
    from vlm_rl.envs.mahjong.env import Choice
    from vlm_rl.envs.mahjong.policy import encode

    from .test_riichi_kan import READY, deal

    # Force a draw equal to two non-red fives already held.
    view = deal(READY, [33]).observation
    tiles = (16, 17, 18, 19)
    view = replace(
        view,
        hand=tiles,
        drawn=True,
        game_type=view.game_type & ~2,
        choices=tuple(Choice("discard", (tile,)) for tile in tiles),
    )
    obs = encode(view)
    assert [recorded_action(view, obs, i) for i in range(4)] == [0, 1, 1, 3]


def test_wk_removes_future_deal_in_but_keeps_win_and_wait_tasks():
    from vlm_rl.envs.mahjong import hand_forecast as hf

    from .test_riichi_kan import READY, deal

    p = policy("WK")
    table = deal(READY, [33])
    obs = p.encode(table.observation)
    a = next(
        i
        for i, c in enumerate(table.choices)
        if c.kind == "discard" and c.tiles[0] == table.observation.hand[-1]
    )
    log = hf.RoundLabels(turn_forecasts=True)
    log.record(obs, a, table)
    supervision = {}
    log.settle([], 0, supervision, final_scores=table.board.player_scores)
    label = supervision["forecast", id(obs)]
    assert label.deal_in == ()
    *_, f = p(p._inputs([obs]), observer_only=True)
    terms = hf.losses(f, [a], [label])
    assert "forecast_deal_in" not in terms
    assert terms["forecast_finish"] == terms["forecast_goal"] == 0
    assert terms["forecast_win"] > 0
    assert {"forecast_wait_shape", "forecast_wait_position"} <= terms.keys()
    with torch.no_grad():
        metrics = hf.metrics(hf.selected(f, [obs], torch.tensor([a])), supervision)
    assert "forecast.future_deal_in.mean" not in metrics
    assert "forecast.future_offer.mean" in metrics
