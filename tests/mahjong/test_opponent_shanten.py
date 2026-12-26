"""WJ uses a single structural distance plus actual yaku given a win."""

import numpy as np
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_learning import opening, opening_discard
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong.response_decoder import GROUP, OFFSET
from vlm_rl.envs.mahjong.shape import distance

from .test_action_critic import batch
from .test_t_inputs import policy


def test_fixed_melds_only_rule_out_impossible_yaku():
    events = torch.zeros((1, 6, OFFSET + 1), dtype=torch.long)
    # A claimed discard belongs to the caller alone. Two suits in seat 1's
    # fixed sets, a concealed honour kan for seat 2, no sets for seat 3.
    events[0, :, 5] = torch.tensor([3, 1, 1, 1, 1, 2])
    events[0, :, 1] = torch.tensor([3, 1, 2, 3, 10, 30])
    events[0, :, GROUP] = torch.tensor([5, 5, 5, 5, 6, 9])
    events[0, :, OFFSET] = torch.tensor([0, 1, 2, 3, 3, 3])
    mask = hf.possible_yaku(events)[0]
    assert mask[2].all() and mask[:, 0].all()
    for name, valid in (
        ("chiitoitsu", [False, False, True]),
        ("toitoi", [False, True, True]),
        ("honitsu", [False, True, True]),
        ("chinitsu", [False, False, True]),
    ):
        assert mask[:, hf.GOALS.index(name) + 1].tolist() == valid


def test_opponents_distance_and_replay():
    p = policy("WJ")
    assert p.opponent_shanten and View(p).opponent_shanten
    replay = AuxiliaryReplay(4, 0, compact=True)
    for seed in range(4):
        table = opening(seed, "normal")
        view = opening_discard(table)[0]
        y = op.discard_targets(
            table.board,
            view,
            points=True,
            public_players=True,
            calls=True,
            opponent_tiles=True,
            opponent_shanten=True,
            rank_changes=True,
        )
        assert y.shape == p.opponents.target_shape
        for j, row in enumerate(y[:3]):
            hand = table.board.players[(view.seat + j + 1) % 4].hand
            counts = np.bincount([t // 4 for t in hand], minlength=34)
            np.testing.assert_array_equal(row[op.COUNT_START : op.ROUTE_START], counts)
            assert row[op.ROUTE_START] == min(distance(counts)[0], op.SHANTEN_BINS)
            assert bool(row[0]) == (row[op.ROUTE_START] == 0)
        assert y[3, op.ROUTE_START] == -1
        replay.add(Example(p.encode(view), y, None))
    result = replay.update(
        p,
        torch.optim.Adam(p.parameters()),
        steps=1,
        batch=16,
        aux_weight=0.1,
        call_weight=0,
    )
    assert result["replay_opponent_shanten"] > 0
    assert "replay_opponent_routes" not in result
    assert "replay_ron_rank_drop" in result


def test_tenpai_is_zero_and_ignored_by_positive_distance_loss():
    width = op.CALL_START + op.SHANTEN_BINS + op.discard_calls.SIZE
    z = torch.zeros(1, 3, width, requires_grad=True)
    y = np.full((4, op.CALL_START + op.SHANTEN_TARGETS + op.discard_calls.SIZE), -1)
    y[:3, op.ROUTE_START] = (0, 2, -1)
    v = op.shanten_distribution(z)
    assert v.shape == (1, 3, 7)
    torch.testing.assert_close(v.sum(-1), torch.ones(1, 3))
    torch.testing.assert_close(v[..., 0], z[..., 0].sigmoid())
    terms = op.losses(z, [y], count_logits=torch.zeros(1, 4, 34, 5))
    terms["opponent_shanten"].backward()
    assert z.grad[0, 1, op.CALL_START + 1] < 0
    assert not z.grad[0, [0, 2]].any() and not z.grad[..., 0].any()


def test_direct_yaku_and_shanten_are_shared_detached_evidence():
    p = policy("WJ")
    features = []
    hooks = [
        m.register_forward_pre_hook(lambda _, x: features.append(x[0]))
        for m in (
            p.player_forecast.yaku_project,
            p.critic_forecast.yaku_project,
            p.actor_routes,
            p.critic_routes,
        )
    ]
    x = p._inputs(batch())
    logits, value, forecast = p(x, forecast_predictions=True)
    for hook in hooks:
        hook.remove()
    assert len(features) == 4
    assert not any(x.requires_grad for x in features)
    for pair in (
        [x for x in features if x.size(-1) == n] for n in (7, len(hf.GOALS) + 1)
    ):
        a, b = pair
        torch.testing.assert_close(a, b)
        if a.size(-1) == 7:
            torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
        else:
            torch.testing.assert_close(a, forecast.players.yaku_logits.sigmoid())
            assert not torch.equal(a, forecast.players.outcomes())
    (logits[:, 0].sum() + value.sum()).backward()
    assert p.player_forecast.yaku.weight.grad is None
    assert p.opponents.tiles.routes.weight.grad is None


def test_settled_yaku_only_and_pre_tenpai_audit():
    from experiments import mahjong_deal_in_probe as probe

    p = policy("WJ")
    table = opening(362, "normal")
    view = opening_discard(table)[0]
    ob = p.encode(view)
    labels = hf.RoundLabels()
    labels.pending = [(id(ob), view.seat, 60, 2, (), (False,) * 4)]
    sup = {}
    winner = (view.seat + 1) % 4
    labels.settle(
        [
            {
                "seat": winner,
                "han": 5,
                "yakuman": 0,
                "hand_points": 8000,
                "yaku": [(34, 3), (22, 2)],
            }
        ],
        40,
        sup,
    )
    target = sup["forecast", id(ob)]
    forecast = p(p._inputs([ob]), forecast_predictions=True)[-1]
    z = forecast.players.yaku_logits
    z.retain_grad()
    hf.losses(forecast, [0], [target])["forecast_opponent_yaku"].backward()
    for goal in ("honitsu", "chiitoitsu", "honitsu_chiitoitsu"):
        assert z.grad[0, 0, 1 + hf.GOALS.index(goal)] < 0
    assert z.grad[0, 0, 1 + hf.GOALS.index("chinitsu")] > 0
    assert not z.grad[0, 1:].any()
    samples = []
    y = op.discard_targets(table.board, view, points=True)
    probe.read(p, [(ob, 0, target, y)], [], rival_yaku=samples)
    report = probe.yaku_report(samples)
    assert report["chiitoitsu"]["possible_before_tenpai"]["positive"] == 1
    assert report["honitsu"]["all"]["candidates"] == 1
    assert "auc" not in report["chinitsu"]["possible"]
