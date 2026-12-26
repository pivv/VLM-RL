"""WI. The waiting seat's river is public, their concealed shape is a label."""

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_learning import opening, opening_discard
from experiments.mahjong_parallel import View
from experiments.mahjong_route_probe import summarize
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.hands import ORPHANS, waits

from .test_action_critic import batch
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def shape(hand, face):
    counts = tuple(np.bincount(hand, minlength=34).tolist())
    assert face in waits(counts)
    code = wp.shape_code(counts, face)
    return {k for i, k in enumerate(wp.SHAPES) if code & (1 << i)}


def test_short_hands_and_special_decompositions():
    assert shape([1, 2, 28, 28], 0) == {"ryanmen"}
    assert shape([0, 1, 28, 28], 2) == {"penchan"}
    assert shape([0, 2, 28, 28], 1) == {"kanchan"}
    assert shape([0, 0, 28, 28], 28) == {"shanpon"}
    assert shape([33], 33) == {"tanki"}
    for face in ORPHANS:
        assert shape(ORPHANS, face) == {"kokushi"}
    kinds = shape([*range(7), *range(6)], 6)
    assert {"chiitoitsu", "ryanmen", "tanki"} <= kinds


def test_suji_and_neighbors_do_not_wrap_or_exclude_river_waits():
    flags = wp.unpack(
        torch.tensor(wp.river_codes(frozenset((0, 3, 6, 8, 27)), 3)), torch.float32
    )[:, wp.S :]
    assert flags[0, :2].all() and flags[3, 1] and flags[6, 5]
    assert flags[5, 2] and flags[5, 6] and flags[5, 7]
    assert flags[9, 3] and not flags[9, 6:].any()
    assert flags[27].nonzero().flatten().tolist() == [0, 4]
    assert not flags[28, 6:].any()


def example(p, table):
    view, _ = opening_discard(table)
    o = p.encode(view)
    rows = op.discard_targets(
        table.board,
        view,
        points=True,
        public_players=True,
        calls=True,
        opponent_tiles=True,
        rank_changes=True,
    )
    return Example(o, rows, None)


def test_river_of_post_discard_and_future_first_wait_supervise_only_selected_action():
    p = policy("WI")
    table = deal(READY, [23])
    view, _ = opening_discard(table)
    ob = p.encode(view)
    assert np.array_equal(ob.wait_codes, View(p).encode(view).wait_codes)
    riichi = next(
        i
        for i, c in enumerate(view.choices)
        if c.kind == "riichi" and c.tiles == (view.hand[-1],)
    )
    assert ob.wait_codes[4 + riichi, 20] & 1 << wp.SHAPES.index("penchan")
    assert ob.wait_codes[4 + riichi, 20] & 1 << (
        wp.S + wp.POSITIONS.index("riichi_suji")
    )
    early = opening(2026, "one_away")
    early_ob = p.encode(opening_discard(early)[0])
    assert not early_ob.wait_codes[4:].any()
    labels = hf.RoundLabels()
    labels.record(early_ob, 0, early)
    labels.record(ob, riichi, table)
    sup = {}
    labels.settle([], 0, sup)
    target = sup["forecast", id(early_ob)]
    assert target.when > 0 and target.wait_profile == tuple(ob.wait_codes[4 + riichi])
    assert not labels.wait_profiles
    now = sup["forecast", id(ob)]
    pred = p(p._inputs([early_ob, ob]), forecast_predictions=True)[-1]
    assert not pred.wait_profile.requires_grad
    torch.testing.assert_close(
        pred.wait_profile[1, riichi],
        wp.unpack(torch.tensor(now.wait_profile), torch.float32),
    )
    logits = pred.details.wait_logits
    logits.retain_grad()
    terms = hf.losses(pred, [0, riichi], [target, now])
    (terms["forecast_wait_shape"] + terms["forecast_wait_position"]).backward()
    grad = logits.grad
    assert grad.abs().sum((2, 3)).nonzero().tolist() == [[0, 0]]
    assert grad[0, 0].abs().sum(-1).nonzero().flatten().tolist() == [20]
    assert grad[0, 0, 20, 2] < 0 and grad[0, 0, 20, wp.S + 5] < 0
    assert p.opponents.wait_head.shape.weight.grad is None
    assert p.actor_decoder.forecast.wait_project.weight.grad is None


def test_public_self_excludes_hand_while_rivals_use_it():
    p = policy("WI")
    games = [deal([f] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]) for f in (7, 25)]
    views = [opening_discard(t)[0] for t in games]
    seat = p(p._inputs(views), wait_predictions=True)[-1]
    for x in (seat.shape_logits, seat.position_logits, seat.joint, seat.positions):
        torch.testing.assert_close(x[0, 0], x[1, 0])
    assert not torch.allclose(seat.shape_logits[0, 1:], seat.shape_logits[1, 1:])
    assert not seat.joint.requires_grad and not seat.positions.requires_grad
    assert not seat.positions[..., 0].any()


def test_detached_predictions_and_equivalent_decision_inputs():
    p = policy("WI")
    data = p._inputs(batch())
    logits, v, forecast, q = p(data, forecast_predictions=True, action_values=True)
    assert forecast.wait_profile.shape == (*logits.shape, 34, wp.WIDTH)
    assert not forecast.wait_profile[~forecast.active].any()
    torch.testing.assert_close(p(data, actor_only=True)[0], logits)
    (logits[:, 0].sum() + v.sum() + q.sum()).backward()
    for m in (
        p.actor_wait,
        p.critic_wait,
        p.actor_wait_position,
        p.critic_wait_position,
        p.actor_decoder.forecast.wait_project,
        p.critic_forecast.early.wait_project,
    ):
        assert m.weight.grad.abs().sum() > 0
    assert all(
        x.grad is None
        for m in (p.opponents.wait_head, p.hand_observer)
        for x in m.parameters()
    )


@pytest.mark.parametrize("compact", [False, True])
def test_replay_has_separate_hidden_targets_and_trains_both_heads(compact):
    p = policy("WI")
    replay = AuxiliaryReplay(2, 21, compact=compact)
    for t in (opening(2, "tenpai"), deal(READY, [23])):
        replay.add(example(p, t))
    saved = AuxiliaryReplay.restore(replay.state_dict())
    original = p.actor_wait.weight.clone()
    metrics = saved.update(
        p,
        torch.optim.Adam(p.parameters()),
        steps=1,
        batch=4,
        aux_weight=0.1,
        call_weight=0,
    )
    assert metrics["replay_wait_shape"] > 0 and metrics["replay_wait_position"] > 0
    torch.testing.assert_close(p.actor_wait.weight, original)
    row = example(p, opening(0, "tenpai"))
    seat = p(p._inputs([row.obs]), wait_predictions=True)[-1]
    seat.shape_logits.retain_grad()
    loss = wp.seat_losses(seat, [row.defense], op.COUNT_START)
    sum(loss.values()).backward()
    # Check legacy labels are mapped from next/opposite/previous/self.
    expected = torch.tensor(row.defense[[3, 0, 1, 2], 1:35] == 1)
    assert expected.all(-1).sum() == 0 and expected.any(-1).all()
    assert torch.equal(seat.shape_logits.grad[0].abs().sum(-1) > 0, expected)


def test_route_probe_masks_unavailable_suits_and_collapses_seats():
    y = np.full((3, len(op.GOALS)), 4)
    p = np.zeros((*y.shape, 5))
    for name in ("honitsu_m", "honitsu_s"):
        i = op.GOALS.index(name)
        y[:, i] = [0, 3, 4]
        p[:, i, 0] = [0.6, 0.1, 0.9]
    r = summarize(p, y)
    assert r["honitsu"]["auc"] == 1 and r["honitsu"]["candidates"] == 2
    assert r["honitsu"]["positive"] == 1 and r["chinitsu"]["candidates"] == 0


def test_future_positions_are_consistent_with_face_and_own_wait_marginal():
    waits = torch.full((1, 2, 34), 0.25)
    p = wp.prospects(
        torch.zeros(1, 2, 34, wp.WIDTH),
        waits,
        torch.zeros_like(waits, dtype=torch.int16),
        torch.tensor([[True, False]]),
    )
    assert not p[0, 1].any()
    flags = p[0, 0, :, wp.S :]
    torch.testing.assert_close(flags[:, 1:5].sum(-1), waits[0, 0])
    assert not flags[27:, 1:4].any() and not flags[27:, 5:].any()
    assert flags[0, 2] == 0 and flags[3, 2] > 0
    assert not p[0, 0, 27:, 0].any()
    assert p[0, 0, 8, 6] > 0 and p[0, 0, 5, 6] == 0


def test_seven_pairs_also_labels_tanki_and_upgrades_old_replays():
    # No alternative standard decomposition is possible.
    pairs = [0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 29, 29, 33]
    assert shape(pairs, 33) == {"tanki", "chiitoitsu"}
    assert {"ryanmen", "tanki", "chiitoitsu"} <= shape([*range(7), *range(6)], 6)
    old = torch.tensor([1 << wp.CHIITOITSU], dtype=torch.int16)
    decoded = wp.unpack(old, torch.float32)
    assert decoded[0, wp.TANKI] == decoded[0, wp.CHIITOITSU] == 1
    assert old.item() == 1 << wp.CHIITOITSU
    logits = torch.zeros(1, 1, 34, wp.S)
    logits[..., wp.CHIITOITSU] = 3
    logits[..., wp.TANKI] = -4
    probs = wp.shape_probabilities(logits)
    assert (probs[..., wp.TANKI] >= probs[..., wp.CHIITOITSU]).all()
    assert not probs[..., 27:, 0].any()


def test_suji_relations_on_middle_tiles_need_both_sides_for_full():
    full, half, none = [
        wp.POSITIONS.index(k) + wp.S for k in ("full_suji", "half_suji", "no_suji")
    ]
    for river, active in [((), none), ((1,), half), ((1, 7), full)]:
        flags = wp.river_codes(frozenset(river))[4]
        assert [i for i in (full, half, none) if flags & (1 << i)] == [active]
    assert wp.river_codes(frozenset([4]))[1] & (1 << full)


def test_whole_wait_scores_do_not_select_a_face_using_truth():
    from experiments.mahjong_observer_eval import Metrics, whole_wait

    # Two identical predictions have different true waits. Mixed, half and
    # honor waits must not be forced into the binary comparison.
    truth = torch.zeros(6, 34, wp.WIDTH)
    for b, i in enumerate([1, 3, 2, 4, 1, 3]):
        truth[b, b, wp.S + i] = 1
        truth[b, b, 0] = int(b == 0)
    truth[4, 8, wp.S + 3] = 1
    joint = torch.zeros_like(truth)
    joint[:, 0, wp.S + 1] = 0.6
    joint[:, 0, 0] = 0.3
    joint[:, 1, wp.S + 3] = 0.4
    result = Metrics()
    whole_wait(result, "test", truth, joint, torch.arange(6) < 5)
    report = result.report()
    assert report["rank.test.full_vs_none"] == {"rows": 2, "positive": 1, "auc": 0.5}
    assert report["rank.test.shape.ryanmen"]["auc"] == 0.5
    assert report["rank.test.any_full"]["positive"] == 2
    assert report["rank.test.any_none"]["positive"] == 2
