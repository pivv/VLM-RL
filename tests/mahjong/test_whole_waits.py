"""WN diagnostics, observable costs and separation from future labels."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_observer_fit import VARIANTS
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import decision_risk as risk
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.constants import PAD_HAND
from .test_riichi_kan import READY, deal


def test_calls_only_on_later_offers_by_us():
    labels = hf.RoundLabels(turn_forecasts=True)

    def discard(seat, face, key=None):
        if key is not None:
            labels.timeline.record(key, seat, True)
        labels.pending.append((key, seat, 40, face, (), (False,) * 4))

    discard(3, 3, 13)
    labels.note_call(0)
    discard(0, 0)
    labels.note_call(1)
    discard(3, 33)
    discard(0, None)
    labels.note_call(1)
    discard(3, 2, 14)
    discard(3, 33)
    sup = {}
    labels.settle([], 0, sup)
    actual, valid = hf.later_targets(
        [sup["forecast", i] for i in (13, 14)], torch.zeros(1)
    )
    assert actual.nonzero().tolist() == [[0, 1, 33]]
    assert valid[:, 0].nonzero().tolist() == [[0, 2], [0, 33], [1, 33]]
    assert not labels.called_by


@pytest.mark.parametrize(
    "family,rule,price",
    [
        ((31, 32, 33), "tenhou", 32000),
        ((27, 28, 29, 30), "tenhou", 32000),
        ((27, 28, 29, 30), "majsoul", 64000),
    ],
)
def test_pao_quote_before_call_depends_only_on_visible_facts(family, rule, price):
    obs = deal(READY, [23]).observation
    sets = tuple(("pon", 2, 0, tuple(range(4 * i, 4 * i + 3))) for i in family[:-1])
    seats = list(obs.seats)
    seats[1] = replace(seats[1], melds=sets)
    face = family[-1]
    view = replace(
        obs, seat=0, hand=(face * 4,), dealer=0, seats=tuple(seats), rules=rule, honba=1
    )
    seen = np.zeros(34)
    seen[face] = 0.5
    q = risk.pao(view, seen) * 8000
    np.testing.assert_allclose(q[0, 0], [price + 300, price / 2 + 300])
    assert not q[1:].any() and not q[:, 1:].any()
    assert risk.pao(replace(view, dealer=1), seen)[0, 0, 0] * 8000 == pytest.approx(
        1.5 * price + 300
    )
    assert not risk.pao(replace(view, remaining=0), seen).any()
    seen[face] = 0.75
    assert not risk.pao(view, seen).any()


def test_walls_are_directional_not_absolute_safety():
    window = torch.tensor(
        [
            [-1.0, -1.0, 0.5, 0.25, 0.5],
            [0.25, 0.0, 0.25, 0.25, 0.5],
            [-1.0, -1.0, 0.25, -1.0, -1.0],
        ]
    )
    assert risk.walls(window).int().tolist() == [
        [0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 1],
        [0] * 6,
    ]
    calls = torch.zeros(1, PAD_HAND, 9)
    calls[0, 0, :3] = torch.tensor([0.5, 0.1, 0.15])
    quote = torch.zeros(1, PAD_HAND, 3, 2)
    quote[0, 0, 0] = torch.tensor([4.0, 2.0])
    out = risk.tiles(
        torch.ones(1, 34, 5), torch.ones(1, 14, dtype=torch.long), quote, calls
    )
    assert out[0, 0, 6:11].tolist() == [1.0, 4.0, 2.0, 1.0, 0.5]


def test_suji_freezes_at_declaration_but_not_full_river():
    obs = deal(READY, [23]).observation
    seats = list(obs.seats)
    seats[1] = replace(
        seats[1],
        discards=(12, 40, 44),
        reach_discards=(True, False, False),
        reached=True,
    )
    view = replace(obs, seat=0, seats=tuple(seats))
    outcomes = np.zeros((0, 1000))
    flags = wp.encode(view, outcomes, None, freeze=True)
    np.testing.assert_array_equal(flags[1], wp.river_codes(frozenset({3}), 3))
    assert (wp.encode(view, outcomes, None)[1] != flags[1]).any()


def test_wn_heads_trained_only_for_new_wait_and_excluded_from_policy_gradient():
    cfg = wk_config("WN")
    assert cfg == wk_config() | VARIANTS["wn"] | {"out": cfg["out"]}
    p = policy_from_config(cfg).eval()
    view = deal(READY, [23]).observation
    data = p.encode(view)
    np.testing.assert_array_equal(View(p).encode(view).situation, data.situation)
    inputs = p._inputs([data, data])
    *_, seat, forecast = p(inputs, observer_only=True)
    assert forecast.details.whole_logits.shape[-1] == wp.S
    assert seat.later_calls.shape == (2, 3, 34)
    y = np.full((2, 4, op.SAFE.stop), -1, dtype=np.int16)
    y[:, 0, 0] = 1
    y[:, 0, 1:35] = 0
    y[:, 0, 1 + 33] = 1
    y[:, 0, op.COUNT_START : op.ROUTE_START] = 0
    y[:, 0, op.COUNT_START + 33] = 1
    y[:, 0, op.STAGE] = [tf.STAGES.index("first"), tf.STAGES.index("after_riichi")]
    seat.whole_logits.retain_grad()
    wp.seat_losses(seat, y, op.COUNT_START)["wait_whole"].backward()
    assert seat.whole_logits.grad.abs().sum(-1).nonzero().tolist() == [[0, 1]]
    p.zero_grad(set_to_none=True)
    logits, value = p(inputs)
    (logits[0, 0] + value.sum()).backward()
    assert (
        p.actor_decision.weight.grad is not None
        and p.critic_decision.weight.grad is not None
    )
    for head in (
        p.opponents.wait_head.whole,
        p.opponents.wait_head.later,
        p.hand_observer.whole,
    ):
        assert head.weight.grad is None


def test_style_dilemma_requires_a_real_tradeoff_and_keeps_identity_out_of_inputs():
    from types import SimpleNamespace
    from experiments.mahjong_style_probe import response, past
    from vlm_rl.envs.mahjong import yaku_distance as yd

    view = deal(READY, [23]).observation
    encoded = policy_from_config(wk_config("WN")).encode(view)
    actions = np.array([[1, 0, 1], [1, 0, 2], [1, 0, 3]])
    choices = np.zeros((3, yd.SHANTEN + 1), int)
    choices[:, yd.PARENT] = [1, 2, 3]
    choices[:, yd.KNOWN] = 1
    choices[:, yd.SHANTEN] = [1, 0, 2]
    state = np.zeros_like(encoded.state)
    state[5] = 1
    o = SimpleNamespace(
        state=state, choices=actions, outcomes=choices, safety=np.zeros((3, 3))
    )
    assert response(o, 1) == "no_contrast"
    o.safety[0, 0] = 1
    assert [response(o, i) for i in range(3)] == ["safe", "progress", "unclear"]
    choices[0, yd.SHANTEN] = 0
    assert response(o, 1) == "no_cost"
    state[6] = 1
    assert response(o, 0) is None
    encoded.previous[:, 0, 0] = [1, 2, 3, 4]
    assert past((encoded,), "rotate")[0].previous[:, 0, 0].tolist() == [1, 4, 2, 3]
    assert past((encoded,), "clear")[0].previous[:, 0, 0].tolist() == [1, 0, 0, 0]
    assert encoded.previous[:, 0, 0].tolist() == [1, 2, 3, 4]


def test_l_is_an_evaluation_opponent_only(tmp_path):
    import gzip
    import json
    from experiments.mahjong_observer_data import arena_source, read
    from experiments.mahjong_observer_fit import samples
    from experiments.mahjong_ppo import history_checkpoint
    from types import SimpleNamespace

    assert not arena_source(tmp_path / "WH-vs-WN-104")["evaluation_only"]
    assert arena_source(tmp_path / "WH-vs-L-104")["evaluation_only"]
    (tmp_path / "config.json").write_text(
        json.dumps({"reference": "runs/mj-ppo-w96-L/step-0128.pt"})
    )
    src = arena_source(tmp_path)
    path = tmp_path / "101-1.json.gz"
    with gzip.open(path, "wt") as handle:
        json.dump(dict(seed=101, side=1, rows=[], source=src), handle)
    assert list(read(path)) == []
    with pytest.raises(ValueError, match="evaluation-only"):
        samples(tmp_path, False)
    cfg = wk_config("WN")
    assert cfg["self_grp"] and cfg["normal_only_predictors"]
    args = SimpleNamespace(league_size=4, save_every=2, out=tmp_path / "WN", seed=12)
    assert history_checkpoint(args, 1) is None
    for i in range(3, 20):
        assert history_checkpoint(args, i).parent == args.out
