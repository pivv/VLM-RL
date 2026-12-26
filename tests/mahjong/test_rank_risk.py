"""Check visible inputs, privileged settlement labels and the two WR towers."""

import numpy as np
import pytest
import torch

from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import discard_calls, opponents, rank_risk
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong.constants import PAD_HAND

from .test_action_critic import batch
from .test_riichi_kan import deal
from .test_t_inputs import policy


def target(t):
    return opponents.discard_targets(
        t.board,
        t.observation,
        points=True,
        public_players=True,
        calls=True,
        opponent_tiles=True,
        rank_changes=True,
    )


@pytest.mark.parametrize("block", [1782, 1846])
def test_ron_labels_are_settlement_changes_not_hand_values(block):
    actual = []
    for case in range(8):
        t, _, pair = decision_table(block + case, 169, "dora_drill", block)
        o = t.observation
        row = target(t)
        risks = row[:, opponents.RISK_COLUMNS].reshape(4, PAD_HAND, 2)
        ix = o.hand.index(t.choices[pair[1]].tiles[0])
        assert (risks[3] == -1).all()
        copy = risks.copy()
        discard_calls.begin(row, 0, ix)
        np.testing.assert_array_equal(copy, risks)
        before = t.scores()
        t.play(pair[1])
        if t.turn != 3 or t.choices[1].kind != "ron":
            assert (risks[2, ix] == -1).all()
            continue
        t.play(1)
        while t.phase == "play":
            assert t.choices[0].kind == "pass"
            t.play(0)
        after = t.scores()
        assert -t.result["delta"][0] == 100 * row[2, opponents.SCORE_START + ix]
        assert tuple(risks[2, ix]) == rank_risk.changes(before, after, 0, 3, 0)
        actual.append(tuple(risks[2, ix]))
    assert actual[0:2] == [(0, 0), (0, 1)] and actual[-1] == (1, 1)


@pytest.mark.parametrize("block", [1766, 1830])
def test_intervening_draws_and_conditional_tsumo_label(block):
    p = policy("WR")
    for case in range(8):
        t, _, pair = decision_table(block + case, 169, "tsumo_drill", block)
        obs = p.encode(t.observation)
        record = hf.RoundLabels()
        record.record(obs, pair[0], t)
        # A legal continuation to the prepared draw. No such script runs in PPO.
        t.play(pair[0])
        for seat in (1, 2):
            while t.choices[0].kind == "pass":
                t.play(0)
            assert t.turn == seat
            t.play(
                next(
                    i
                    for i, c in enumerate(t.choices)
                    if c.kind == "discard" and c.tiles[0] == t.observation.hand[-1]
                )
            )
        while t.turn != 3 and t.choices[0].kind == "pass":
            t.play(0)
        assert t.turn == 3 and t.choices[1].kind == "tsumo"
        t.play(1)
        sup = {}
        record.settle(
            t.result["wins"],
            t.board.remain_tile_num,
            sup,
            final_scores=t.board.player_scores,
        )
        result = sup["forecast", id(obs)].tsumo_risks
        assert result[:2] == ((0, -1, -1),) * 2
        assert result[2] == ((1, 1, 1) if case in (5, 7) else (1, 0, 0))
        assert not record.positions


def test_initial_order_breaks_ties_and_a_draw_is_not_negative_conditional_data():
    assert rank_risk.changes([270, 230, 240, 260], [250, 250, 240, 260], 0, 1, 0) == (
        0,
        1,
    )
    assert rank_risk.changes([270, 230, 240, 260], [250, 250, 240, 260], 0, 1, 1) == (
        1,
        1,
    )
    assert (
        rank_risk.tsumo_targets([250] * 4, [250] * 4, 0, None, 0) == ((0, -1, -1),) * 3
    )


def test_mirrored_layer_inputs_and_no_policy_gradient_to_prediction_heads():
    m = policy("WR")
    base = policy("WM")
    assert View(m).rank_changes and not View(base).rank_changes
    data = m._inputs(batch())
    assert len(m.encoder.layers) == len(m.critic_encoder.layers) == 1
    assert (
        m.encoder.layers[0].linear1.weight.data_ptr()
        != m.critic_encoder.layers[0].linear1.weight.data_ptr()
    )
    assert len(m.actor_decoder.decoder.layers) == len(m.critic_decoder.layers) == 3
    memory = []
    detached = []
    hooks = []
    for dec, proj in [
        (m.actor_decoder.decoder, m.actor_rank_risk),
        (m.critic_decoder, m.critic_rank_risk),
    ]:
        for layer in dec.layers:
            hooks.append(
                layer.multihead_attn.register_forward_pre_hook(
                    lambda _, args: memory.append(args[1].shape)
                )
            )
        for layer in (proj.hand, proj.seats):
            hooks.append(
                layer.register_forward_pre_hook(
                    lambda _, args: detached.append(args[0])
                )
            )
    try:
        out = m(data, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    assert memory == [(len(batch()), 4, 96)] * 6
    assert all(not value.requires_grad for value in detached)
    assert detached[0] is detached[2] and detached[1] is detached[3]
    assert detached[0].shape == (len(batch()), 14, 12) and detached[1].shape == (
        len(batch()),
        3,
        5,
    )
    torch.testing.assert_close(out, base(data, action_values=True))
    logits, _, q = out
    torch.testing.assert_close(logits, m(data, actor_only=True)[0])
    q.square().sum().backward(retain_graph=True)
    assert all(
        n.startswith("critic") for n, w in m.named_parameters() if w.grad is not None
    )
    assert m.critic_rank_risk.hand.weight.grad.norm() > 0
    assert m.critic_rank_risk.seats.weight.grad.norm() > 0
    m.zero_grad(set_to_none=True)
    logits.log_softmax(-1)[:, 0].sum().backward()
    assert m.actor_rank_risk.hand.weight.grad.norm() > 0
    assert m.actor_rank_risk.seats.weight.grad.norm() > 0
    assert not any(
        w.grad is not None
        for name, w in m.named_parameters()
        if name.startswith(
            ("critic", "opponents.rank_changes", "player_forecast.tsumo")
        )
    )


def test_new_labels_train_heads_and_ignore_undefined_events():
    p = policy("WR")
    t, _, _ = decision_table(1851, 169, "dora_drill", 1846)
    y = target(t)
    assert y.shape == p.opponents.target_shape
    _, _, pred, counts, fc = p(
        p._inputs([t.observation]),
        predictions=True,
        count_predictions=True,
        forecast_predictions=True,
    )
    ignore = np.full_like(y, -1)
    loss = opponents.losses(pred, [y], count_logits=counts)
    zero = opponents.losses(pred, [ignore], count_logits=counts)
    for key in ("ron_overtaken", "ron_rank_drop"):
        assert loss[key] > 0 and zero[key] == 0
    record = hf.RoundLabels()
    o = p.encode(t.observation)
    record.record(o, 0, t)
    sup = {}
    record.settle([], 0, sup, final_scores=t.board.player_scores)
    label = sup["forecast", id(o)]
    nonwin = hf.losses(fc, [0], [label])
    pos = label._replace(tsumo_risks=((0, -1, -1), (0, -1, -1), (1, 1, 1)))
    tsumo = hf.losses(fc, [0], [pos])
    key = "forecast_opponent_tsumo_overtaken"
    assert nonwin[key] == 0 and tsumo[key] > 0
    (tsumo[key] + loss["ron_rank_drop"]).backward()
    assert p.opponents.rank_changes[-1].weight.grad.norm() > 0
    assert p.player_forecast.tsumo[-1].weight.grad.norm() > 0


def test_34_queries_per_seat_keep_private_keys_out_of_self_prediction():
    p = policy("WR")
    games = [deal([f] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]) for f in (7, 25)]
    for t in games:
        while t.choices[0].kind != "discard":
            t.play(0)
    inputs = p._inputs([t.observation for t in games])
    seen = []
    reader = p.opponents.tiles
    with torch.no_grad():
        reader.annotate.weight.normal_()
        reader.count.weight.normal_()
    handle = reader.read.register_forward_pre_hook(
        lambda _, args: seen.append((args[0].size(1), args[1].size(1)))
    )
    try:
        _, _, pub, logits = p(inputs, public_predictions=True, count_predictions=True)
    finally:
        handle.remove()
    assert seen[0][0] == 34 and seen[1] == (102, seen[0][1] + 14)
    assert logits.shape == (2, 4, 34, 5)
    torch.testing.assert_close(pub[0], pub[1])
    torch.testing.assert_close(logits[0, 0], logits[1, 0])
    assert logits[1, 1:, 25].softmax(-1)[:, 0].eq(1).all()
    assert logits[0, 1:, 25].isfinite().all()


@torch.no_grad()
def test_wr_each_seat_face_reads_the_public_sequence_directly():
    """Parallel 3 × 34 should match a single seat/face read with the same keys."""
    p = policy("WR")
    data = p._inputs(batch())
    reader = p.opponents.tiles
    public, calls = [], []
    hooks = [
        p.public_encoder.register_forward_hook(lambda _, args, out: public.append(out)),
        reader.read.register_forward_hook(
            lambda _, args, kw, out: calls.append((args, kw, out[0])), with_kwargs=True
        ),
    ]
    try:
        p(data, count_predictions=True)
    finally:
        for hook in hooks:
            hook.remove()
    # A later public-only read may score hypothetical tenpai discards.
    assert public and len(calls) == 2
    shared = reader.memory(public[0])
    (own_q, own_k, own_v), _, _ = calls[0]
    (q, k, v), kwargs, all_faces = calls[1]
    assert own_q.size(1) == 34 and q.size(1) == 3 * 34
    assert k.size(1) == shared.size(1) + PAD_HAND
    for keys in (own_k, own_v, k[:, : shared.size(1)], v[:, : shared.size(1)]):
        torch.testing.assert_close(keys, shared)
    # 5 sou is face 22 in the 0-based face axis. The other 101 queries
    # never serve as keys, so dropping them leaves this read unchanged.
    for seat in range(3):
        i = 34 * seat + 22
        alone = reader.read(q[:, i : i + 1], k, v, **kwargs)[0]
        torch.testing.assert_close(alone, all_faces[:, i : i + 1], atol=1e-6, rtol=1e-5)
