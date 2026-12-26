"""Current-hand evidence is preserved while cross-hand player history stays off."""

from dataclasses import replace

import pytest
import torch

from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module", params=["WP", "WQ"])
def wp(request):
    return policy(request.param)


def test_no_personal_history_reaches_any_output(wp):
    view = deal(READY, [33]).observation
    past = tuple(((1,) * 12,) * 3 for _ in range(4))
    outputs = []
    with torch.inference_mode():
        for v in (view, replace(view, previous=past)):
            obs = wp.encode(v)
            assert obs.previous is None
            outputs.append(
                wp(
                    wp._inputs([obs]),
                    predictions=True,
                    public_predictions=True,
                    count_predictions=True,
                    wait_predictions=True,
                    call_predictions=True,
                    forecast_predictions=True,
                    action_values=True,
                )
            )
    torch.testing.assert_close(*outputs, rtol=0, atol=0)


def test_forecast_projections_use_same_evidence_and_keep_separate_gradients(wp):
    t = deal(READY, [33])
    obs = wp.encode(t.observation)
    pairs = {
        name: (
            getattr(wp.actor_decoder.forecast, name),
            getattr(wp.critic_forecast.early, name),
        )
        for name in (
            "project",
            "rank_project",
            "details",
            "wait_project",
            "turn_project",
            "settlement",
            "opened",
        )
    }
    if wp.compact_waits:
        assert pairs.pop("wait_project") == (None, None)
    for key in (
        "routes",
        "targets",
        "scores",
        "wait",
        "wait_position",
        "decision",
        "frontier",
    ):
        pairs[key] = (getattr(wp, "actor_" + key), getattr(wp, "critic_" + key))
    inputs, handles = {}, []
    for actor, critic in pairs.values():
        assert actor.weight is not critic.weight
        for layer in (actor, critic):
            handles.append(
                layer.register_forward_pre_hook(lambda m, x: inputs.update({m: x[0]}))
            )
    try:
        logits, value, q = wp(wp._inputs([obs]), action_values=True)
    finally:
        for handle in handles:
            handle.remove()
    for actor, critic in pairs.values():
        torch.testing.assert_close(inputs[actor], inputs[critic])
        assert not inputs[actor].requires_grad and not inputs[critic].requires_grad
    # Test actual computational paths, not only that layers were called.
    i = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] == t.observation.hand[-1]
    )
    for output, side in ((logits[0, i], 0), (value.sum(), 1), (q[0, i], 1)):
        wp.zero_grad(set_to_none=True)
        output.backward(retain_graph=True)
        for name in ("project", "settlement", "scores", "routes", "frontier"):
            a, b = pairs[name][side], pairs[name][1 - side]
            assert a.weight.grad.abs().sum() > 0, name
            assert b.weight.grad is None, name
        for observer in (
            wp.hand_observer,
            wp.public_encoder,
            wp.opponent_scores,
            wp.opponents.tiles,
        ):
            assert all(p.grad is None for p in observer.parameters())
    wp.zero_grad(set_to_none=True)


def test_known_wait_quote_uses_only_this_discard_and_visible_multiplicity():
    from experiments.mahjong_observer_eval import quoted_points
    from vlm_rl.envs.mahjong import yaku_distance as yd

    rows = torch.zeros((2, 5, yd.WIDTH), dtype=torch.long)
    rows[0, :, yd.PARENT] = torch.tensor([1, 1, 1, 2, 1])
    rows[0, :, yd.MODE] = torch.tensor([yd.RON, yd.TSUMO, yd.TSUMO, yd.RON, yd.RON])
    rows[0, :, yd.UNSEEN] = torch.tensor([1, 1, 2, 2, 1])
    rows[0, :, yd.POINTS] = torch.tensor([39, 52, 80, 320, 320])
    rows[0, -1, yd.FOLLOWUP] = 9
    values, known = quoted_points(rows, torch.tensor([0, 0]))
    assert known.tolist() == [True, False]
    assert values[0].item() == pytest.approx((3900 * 3 + 5200 + 8000 * 2) / 6)


def test_pon_keeps_followup_width_and_separate_reserves_for_all_towers(wp):
    import numpy as np

    from vlm_rl.envs.mahjong import draw_belief, safety
    from vlm_rl.envs.mahjong import yaku_distance as yd
    from vlm_rl.envs.mahjong.policy import FACE
    from vlm_rl.envs.mahjong.prospects import visible_tiles
    from vlm_rl.envs.mahjong.shape import _available, distance

    from .test_open_yaku import pon_offer

    view = pon_offer(31).observation
    action = next(i for i, c in enumerate(view.choices) if c.kind == "pon")
    obs = wp.encode(view)
    rows = obs.outcomes[obs.outcomes[:, yd.PARENT] == action + 1]
    visible = yd._counts(visible_tiles(view))
    masks = safety.reserve_faces(view)
    assert len(set(rows[:, yd.FOLLOWUP])) > 1
    for hand in yd._continuations(view, view.choices[action], FACE):
        unused = set(view.hand) - set(hand) - set(view.choices[action].tiles)
        f = unused.pop() // 4
        selected = rows[(rows[:, yd.FOLLOWUP] - 1) % 34 == f]
        assert len(selected)
        counts = yd._counts(hand)
        _, useful = distance(counts)
        assert (
            selected[:, yd.IMPROVING : yd.IMPROVING + 2] == _available(useful, visible)
        ).all()
        expected = safety.remaining_reserves(masks, counts)
        assert np.all(selected[:, -draw_belief.RESERVES :] == expected)
    seen = []
    hooks = [
        m.outcomes.belief.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
        for m in (wp.hand_observer.actions, wp.actions, wp.critic_features.actions)
    ]
    try:
        wp(wp._inputs([obs]), action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(seen) == 3 and seen[0] is seen[1] is seen[2]
    end = draw_belief.FEATURES
    torch.testing.assert_close(
        seen[0][0, :, end - 8 : end] * 14, torch.tensor(obs.outcomes[:, -8:]).float()
    )


def test_route_estimate_respects_relative_seats_and_immediate_safety():
    from random import Random

    import numpy as np

    from experiments.mahjong_path_exposure import estimate

    view = deal(READY, [33]).observation
    tile = next(t for t in view.hand if t // 4 == 0)
    wait = np.full((3, 34), 0.1)
    readiness = np.array([[0.2, 0.4, 0.8]] * 4)
    # Simulate public evidence against the opposite seat only.
    seats = list(view.seats)
    seats[2] = replace(seats[2], discards=(tile ^ 1,))
    view = replace(view, seats=tuple(seats))
    s, now, avg, additional, _ = estimate(view, tile, wait, readiness, 4, Random(1222))
    assert s == 1
    np.testing.assert_allclose(now, [0.02, 0, 0.08])
    np.testing.assert_allclose(avg, [0.02, 0.04, 0.08])
    np.testing.assert_allclose(additional, [0.02, 0.04, 0.08])


def test_pao_and_score_distribution_are_aligned_to_same_rival(wp):
    from experiments.mahjong_curriculum import pao_table
    from vlm_rl.envs.mahjong import score_forecast as sf

    cases = [
        pao_table(0, 169, winds=False, control=control) for control in (False, True)
    ]
    obs = [wp.encode(t.observation) for t, _, _ in cases]
    pay = wp.hand_observer.payment_head
    features = {}
    layers = [
        wp.actor_decision,
        wp.critic_decision,
        wp.actor_scores,
        wp.critic_scores,
        pay.rival,
        pay.context,
    ]
    hooks = [
        layer.register_forward_pre_hook(lambda layer, x: features.update({layer: x[0]}))
        for layer in layers
    ]
    try:
        with torch.inference_mode():
            _, _, forecast = wp(wp._inputs(obs), forecast_predictions=True)
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(features[wp.actor_scores], features[wp.critic_scores])
    torch.testing.assert_close(
        features[wp.actor_decision], features[wp.critic_decision]
    )
    torch.testing.assert_close(
        features[wp.actor_scores], features[pay.rival][..., : sf.FEATURES]
    )
    torch.testing.assert_close(
        features[pay.rival][..., -1], forecast.players.scores.expected_points() / 8000
    )
    for b, (_, _, (a, alt)) in enumerate(cases):
        # Seat 3 is across the counterclockwise boundary (kamicha).
        slot = obs[b].choices[a, 2] - 1
        risk = features[wp.actor_decision][b, slot, 6:].reshape(3, 5)
        assert risk[:, 0].tolist() == [0.0, 0.0, float(b == 0)]
        assert risk[2, 1:3].tolist() == ([4.0, 2.0] if b == 0 else [0.0, 0.0])
        assert bool(features[pay.context][b, a, 2, 1] > 0) == (b == 0)
        assert not features[pay.context][b, alt, :, 1:3].any()


def test_flush_probe_counts_each_win_once_even_with_composite_yaku():
    from experiments.mahjong_flush_probe import COLUMNS, report
    from vlm_rl.envs.mahjong.constants import YAKUS
    from vlm_rl.envs.mahjong.hand_forecast import GOALS, goals

    def settled(*names):
        return (1, *goals({"yaku": [(YAKUS.index(name), 1) for name in names]}))

    mixed = settled("honitsu", "chiitoitsu")
    pure = settled("chinitsu")
    ordinary = settled("tanyao")
    assert mixed[GOALS.index("honitsu_chiitoitsu") + 1]
    y = torch.tensor([mixed, mixed, pure, ordinary])[:, COLUMNS].float()
    assert y.tolist() == [[1, 0], [1, 0], [0, 1], [0, 0]]
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[3, 1] = False
    group = torch.tensor([[1], [1], [2], [3]])
    sample = (y.clone(), y, mask, y.clone(), group)
    result = report(sample, sample)
    assert result["valid"] == {
        "rows": 4,
        "winning_hands": 3,
        "honitsu": 1,
        "chinitsu": 1,
    }
    assert result["existing_sum"]["hand"]["auc"] == 1
    assert result["50"]["pooled"]["decision"]["auc"] == 1


def test_public_read_after_discard_reaches_both_towers_and_hand_forecast(wp):
    from vlm_rl.envs.mahjong import yaku_distance as yd

    table = deal(READY, [33])
    obs = wp.encode(table.observation)
    towers = wp.hand_observer.actions, wp.actions, wp.critic_features.actions
    layers = [t.outcomes.routes for t in towers]
    seen = {}
    handles = [
        layer.register_forward_pre_hook(lambda m, x: seen.update({m: x[0][..., -3:]}))
        for layer in layers
    ]
    try:
        logits, value, q = wp(wp._inputs([obs]), action_values=True)
    finally:
        for h in handles:
            h.remove()
    read = seen[layers[0]]
    assert not read.requires_grad
    for layer in layers[1:]:
        torch.testing.assert_close(read, seen[layer])
    a = next(
        i
        for i, action in enumerate(table.choices)
        if action.kind == "discard" and action.tiles == (table.observation.hand[-1],)
    )
    picked = torch.tensor(obs.outcomes[:, yd.PARENT] == a + 1)
    eligible = picked & read[0, :, 0].bool()
    assert eligible.any() and (read[0, eligible, 1:] > 0).all()
    for score, layer in (
        (logits[0, a], layers[1]),
        (value.sum(), layers[2]),
        (q[0, a], layers[2]),
    ):
        grad = torch.autograd.grad(score, layer.weight, retain_graph=True)[0]
        assert (grad[:, -2:].abs().sum(0) > 0).all()
