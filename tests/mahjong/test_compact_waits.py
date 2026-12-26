"""WQ keeps one standing hand and compares each legal continuation with it."""

import numpy as np
import pytest
import torch

from experiments.mahjong_learning import opening, opening_discard
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import ORPHANS
from vlm_rl.envs.mahjong.shape import _available, distance

from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wq():
    return policy("WQ")


def test_pre_draw_wait_is_not_a_union_of_future_rivers(wq):
    table = deal(READY, [23])
    view, _ = opening_discard(table)
    i = next(
        i
        for i, c in enumerate(view.choices)
        if c.kind == "riichi" and c.tiles == (view.hand[-1],)
    )
    obs = wq.encode(view)
    inputs = wq._inputs([obs])
    seen, actions = [], []
    with (
        wq.actor_table.faces.register_forward_pre_hook(lambda m, x: seen.append(x[0])),
        wq.actor_decoder.forecast.project.register_forward_pre_hook(
            lambda m, x: actions.append(x[0])
        ),
    ):
        pred = wq(inputs, forecast_predictions=True)[-1]
    current = seen[0][0, :, -wp.CURRENT_FIELDS :]
    assert current[:, 0].all()
    assert current[:, 1].nonzero().flatten().tolist() == [20]
    assert current[20, 2]
    before = current[20, 3:]
    after = pred.wait_profile[0, i]
    assert before[2] == after[2] == 1  # penchan on 3s
    assert before[wp.S + 3] and not before[wp.S + 5]
    assert after[wp.S + 1] and after[wp.S + 5]  # declaring 6s creates suji
    assert not after[wp.S + 3]
    assert actions[0].shape[-1] == 37
    torch.testing.assert_close(actions[0][..., -wp.WIDTH :], pred.wait_profile)
    assert not actions[0].requires_grad
    assert wq.hand_observer.wait_head.out_features == wp.WIDTH
    assert wq.hand_observer.whole is None


def test_width_change_same_visible_pool_and_shanten_only(wq):
    views = [opening_discard(opening(i, "normal"))[0] for i in range(10)]
    seen_change = seen_step = False
    for view in views:
        o = wq.encode(view)
        counts = np.bincount([t // 4 for t in view.hand[:-1]], minlength=34)
        s, mask = distance(counts)
        visible = (o.state[54:88] * 4).astype(int)
        before = np.array(_available(mask, visible))
        rows = torch.tensor(o.outcomes)
        fields, changes = wp.current_and_change(
            torch.tensor(wp.current_codes(o))[None],
            torch.tensor(o.state)[None],
            rows[None],
        )
        assert fields[0, :, 2].sum() == before[0]
        for row, change in zip(rows, changes[0], strict=True):
            if not row[yd.KNOWN] or row[yd.SHANTEN] != s:
                seen_step = True
                assert not change.any()
                continue
            assert change[0]
            after = row[yd.IMPROVING : yd.IMPROVING + 2].numpy()
            np.testing.assert_allclose(change[1:], (after - before) / [10, 32])
            seen_change |= bool(change[1:].any())
            action = view.choices[row[yd.PARENT] - 1]
            if action.tiles[0] == view.hand[-1]:
                assert not change[1:].any()
    assert seen_step and seen_change


def test_pon_has_no_pre_draw_reference_for_mandatory_discard(wq):
    table = pon_offer(31)
    assert wp.current_codes(wq.encode(table.observation))[0, 0] >= 0
    table.play(1)
    o = wq.encode(table.observation)
    assert o.outcomes[:, yd.KNOWN].any()
    assert o.outcomes[:, yd.IMPROVING + 1].any()
    assert (wp.current_codes(o)[0] == -1).all()
    blocks = []
    for layer in (
        wq.hand_observer.actions.outcomes.belief,
        wq.actions.outcomes.belief,
        wq.critic_features.actions.outcomes.belief,
    ):
        blocks.append(layer.register_forward_pre_hook(check_no_reference))
    try:
        wq(wq._inputs([o]), action_values=True)
    finally:
        for hook in blocks:
            hook.remove()


def check_no_reference(module, args):
    assert not args[0][..., -wp.CHANGE_FIELDS :].any()


def test_special_waits_and_exhausted_copies(wq):
    o = wq.encode(opening_discard(deal(list(ORPHANS), [32]))[0])
    ref = torch.tensor(wp.current_codes(o))
    assert ref[1].sum() == 13
    state = torch.tensor(o.state)
    state[54] = 1  # all four 1m accounted for
    current, _ = wp.current_and_change(
        ref[None], state[None], torch.tensor(o.outcomes)[None]
    )
    assert current[0, 0, 1] and not current[0, 0, 2]
    assert current[0, 0, 3 + wp.SHAPES.index("kokushi")]


def test_multiple_shapes_and_suji_flags_are_not_mutually_exclusive():
    both = (1 << 0) | (1 << 4) | (1 << (wp.S + 1)) | (1 << (wp.S + 3))
    result = wp.compact_prospects(
        torch.zeros(1, 3, wp.WIDTH),
        torch.full((1, 3), 0.25),
        torch.tensor([[both, 0, 0]]),
        torch.tensor([[True, True, False]]),
    )
    assert result[0, 0].nonzero().flatten().tolist() == [0, 4, wp.S + 1, wp.S + 3]
    assert (result[0, 1] == 0.125).all()
    assert not result[0, 2].any()


def test_only_played_future_wait_receives_gradients(wq):
    early = opening(2026, "one_away")
    now = deal(READY, [23])
    a, b = [wq.encode(opening_discard(t)[0]) for t in (early, now)]
    i = next(j for j, row in enumerate(b.wait_codes[4:]) if row.any())
    roll = hf.RoundLabels()
    roll.record(a, 0, early)
    roll.record(b, i, now)
    sup = {}
    roll.settle([], 0, sup)
    labels = [sup["forecast", id(o)] for o in (a, b)]
    pred = wq(wq._inputs([a, b]), observer_only=True)[-1]
    terms = hf.losses(pred, [0, i], labels)
    assert "forecast_wait_whole" not in terms
    loss = terms["forecast_wait_shape"] + terms["forecast_wait_position"]
    (grad,) = torch.autograd.grad(loss, pred.details.wait_logits)
    assert grad.abs().sum(-1).nonzero().tolist() == [[0, 0]]
    expected = wp.unpack(torch.tensor(labels[0].wait_profile), torch.float32).amax(0)
    torch.testing.assert_close((grad[0, 0] < 0).float(), expected)


def test_old_recipe_still_reads_per_face_profiles():
    cfg = wk_config("WQ")
    del cfg["compact_waits"]
    old = policy_from_config(cfg).eval()
    v = deal(READY, [23]).observation
    forecast = old(old._inputs([v]), forecast_predictions=True)[-1]
    assert forecast.wait_profile.shape[-2:] == (34, wp.WIDTH)
    assert old.actor_decoder.forecast.wait_project.in_features == 510


def test_early_projection_scaling_and_ablation_paths(wq):
    from experiments.mahjong_forecast_probe import ablate
    from experiments.mahjong_signal_probe import cases, signals

    for side in (wq.actor_decoder.forecast, wq.critic_forecast.early):
        blocks = (
            side.project,
            side.rank_project,
            side.overtake,
            side.details,
            side.settlement,
            side.turn_project,
            side.opened,
        )
        assert [m.in_features for m in blocks] == [37, 15, 15, 38, 66, 3, 3]
        for m in blocks:
            assert m.weight.detach().abs().amax() <= (6 / (177 + 96)) ** 0.5

    obs = deal(READY, [23]).observation
    with torch.inference_mode():
        x = wq._inputs([obs])
        baseline = wq(x)
        for mode in ("critic_events", "both", "own", "opponent"):
            with ablate(wq, mode, x):
                a, v = wq(x)
                assert torch.equal(a.isfinite(), baseline[0].isfinite())
                assert v.isfinite().all()
            torch.testing.assert_close(wq(x), baseline, rtol=0, atol=0)
    report = signals(wq, cases(1, 1000610000)["riichi"])
    for row in report.values():
        assert row["wait_prospects"]["weight_grad"] > 0
        assert row["own"]["weight_grad"] > 0
