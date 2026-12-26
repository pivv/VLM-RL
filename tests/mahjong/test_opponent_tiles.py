"""Verify visibility boundaries, count targets, and private action evidence."""

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay
from experiments.mahjong_parallel import ParallelTables
from experiments.mahjong_ppo import minibatch_update
from vlm_rl.envs.mahjong import discard_calls, opponents
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import KINDS

from .test_hand_forecast import model, views
from .test_open_yaku import pon_offer
from .test_riichi_kan import deal


@pytest.fixture
def policy():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield model(
            "forecast_critic",
            call_routes=True,
            separate_public=True,
            opponent_tiles=True,
            yaku_widths=True,
            discard_context=True,
            tile_context=True,
            tile_safety=True,
        )
    finally:
        torch.set_num_threads(before)


def test_public_self_excludes_hand_from_attention_counts_and_neighbors(policy):
    # Same table, four concealed eights of man or sou. Nonzero projections
    # make this a leak test even after the new parameters start learning.
    with torch.no_grad():
        policy.opponents.tiles.annotate.weight.normal_()
        policy.opponents.tiles.adjust.weight.normal_()
    games = [deal([f] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]) for f in (7, 25)]
    for game in games:
        while game.choices[0].kind != "discard":
            game.play(0)
    inputs = policy._inputs([game.observation for game in games])
    _, _, pred, pub, logits = policy(
        inputs, predictions=True, public_predictions=True, count_predictions=True
    )
    assert logits.shape == (2, 4, 34, 5)
    torch.testing.assert_close(pub[0], pub[1])
    torch.testing.assert_close(logits[0, 0], logits[1, 0])
    assert logits[:, 0, 25].isfinite().all()
    assert logits[0, 1:, 25].isfinite().all()
    assert logits[1, 1:, 25].softmax(-1)[:, 0].eq(1).all()
    # A blocked 78 sequence does not rule out a 9s tanki or a special hand.
    local = policy.opponents.tiles.local_fields(inputs[0][:, 54:88])
    assert local[0, 26, 5] > 0 and local[1, 26, 5] == 0
    assert local[1, 26, -2:].eq(1).all()
    assert pred[:, :, 27].isfinite().all()
    assert not torch.allclose(pred[0, :, 27], pred[1, :, 27])
    y = opponents.discard_targets(
        games[1].board,
        games[1].observation,
        points=True,
        public_players=True,
        calls=True,
        opponent_tiles=True,
    )
    ix = opponents.CALL_START
    assert y[3, ix + 25] == 4 and y[3, ix + 33] == 0 and y[3, ix : ix + 34].sum() == 13
    assert not y[:3, ix + 25].any()
    saved = y[:, ix : ix + 34].copy()
    discard_calls.begin(y, games[1].turn, 1)
    np.testing.assert_array_equal(y[:, ix : ix + 34], saved)


def test_order_claim_red_dora_and_public_copy_accounting(policy):
    reader = policy.opponents.tiles
    t = pon_offer(3)
    t.play(1)
    events = policy._inputs([t.observation])[1][:, PAD_HAND:]
    fields, (_, seen) = reader.public_fields(events)
    assert fields[0, -2, -1] == 1 and seen[0, 3] == 0.75
    example = torch.zeros(1, 7, 9, dtype=torch.long)
    # An east indicator makes south dora. Claim one of three copies, then add one.
    example[0, 0, :2] = torch.tensor([2, 28])
    for j, seat in [(1, 2), (2, 3), (4, 2), (5, 1)]:
        example[0, j, 0] = KINDS.index("discard")
        example[0, j, 1] = [0, 5 + 34, 29, 0, 2, 4][j]
        example[0, j, 5] = seat
    example[0, 3, :4] = torch.tensor([KINDS.index("pon"), 29, 29, 29])
    example[0, 3, 7] = 2
    example[0, 6, :5] = torch.tensor([KINDS.index("chakan"), 29, 29, 29, 29])
    fields, (dora, seen) = reader.public_fields(example)
    assert dora[0, 28] == 1 and fields[0, 2, 6] == 1 and fields[0, 1, 5] == 1
    assert fields[0, 2, -1] == 1 and fields[0, 5, -1] == 0
    torch.testing.assert_close(
        fields[0, :, -2] * 24, torch.tensor([0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0])
    )
    assert seen[0, 28] == 1 and seen[0, 4] == 0.25


def test_neighbors_and_gradient_isolation(policy):
    o = views()
    inputs = policy._inputs(o)
    logits, v, pred, counts = policy(inputs, predictions=True, count_predictions=True)
    routes = opponents.route_distribution(pred)
    assert routes.shape == (len(o), 3, 11, 5)
    torch.testing.assert_close(routes.sum(-1), torch.ones_like(routes[..., 0]))
    ids = torch.tensor([[1, 9, 10, 28, 39, 5, 0]] * len(o))
    f = policy.opponents.tiles.actor_fields(counts, pred, ids)
    assert f.shape == (len(o), 7, 5, 23) and not f.requires_grad
    assert not f[:, 0, :2].any() and not f[:, 1, 3:].any() and not f[:, 2, :2].any()
    assert not f[:, 3, [0, 1, 3, 4]].any() and not f[:, -1].any()
    torch.testing.assert_close(f[:, 4], f[:, 5])
    torch.testing.assert_close(f[:, 0, 3, :5], counts[:, 0, 1].softmax(-1))
    torch.testing.assert_close(f[:, 0, 3, 5:10], counts[:, 1, 1].softmax(-1))
    assert (
        torch.autograd.grad(
            v.sum(), policy.tile_beliefs.weight, allow_unused=True, retain_graph=True
        )[0]
        is None
    )
    logits[0, 0].backward()
    assert policy.actor_routes.weight.grad.abs().sum() > 0
    assert policy.critic_routes.weight.grad is None
    assert policy.self_visibility.weight.grad.abs().sum() > 0
    assert policy.tile_beliefs.weight.grad[:, 18:].abs().sum() > 0
    assert all(p.grad is None for p in policy.opponents.tiles.parameters())


def test_call_routes_distinguish_open_progress_before_tenpai(policy):
    for face, expected in [(3, [1, 1, 1, 0, 0]), (31, [1, 1, 0, 4, 14])]:
        t = pon_offer(face, [0, 1, 2, 12, 13, 14, 23, 24, 27, 30, 8])
        e = policy.encode(t.observation)
        pass_row = e.outcomes[0]
        assert pass_row[yd.CLOSED] == 1 and pass_row[yd.WAIT_END + 2] == 0
        assert pass_row[yd.WAIT_END + 4] > 0
        row = next(r for r in e.outcomes if r[yd.PARENT] == 2 and r[yd.FOLLOWUP] == 9)
        assert row[yd.SHANTEN] == 1 and row[yd.CLOSED] == 0
        assert not row[yd.IMMEDIATE : yd.WAIT_END].any()
        assert row[yd.WAIT_END : yd.WAIT_END + 5].tolist() == expected
        logits, _ = policy(policy._inputs([e]))
        assert torch.isfinite(logits[0, :2]).all()
        logits[0, 1].backward()
        assert policy.actions.outcomes.call_routes.weight.grad.abs().sum() > 0
        t.play(1)
        after = policy.encode(t.observation)
        j = next(i for i, c in enumerate(t.choices) if c.tiles[0] // 4 == 8)
        result = after.outcomes[after.outcomes[:, yd.PARENT] == j + 1][0]
        np.testing.assert_array_equal(result[yd.WAIT_END :], row[yd.WAIT_END :])


def test_parallel_count_supervision_and_head_only_replay(policy):
    sup = {}
    with ParallelTables(policy, 2) as pool:
        paths, _ = pool.collect(
            policy,
            range(2),
            supervision=sup,
            start="tenpai",
            round_rewards=True,
            compact=True,
        )
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    replay = AuxiliaryReplay(128, 22, compact=True)
    replay.collect(paths, sup)
    result = minibatch_update(
        policy,
        optimizer,
        paths,
        1,
        128,
        0.95,
        supervision=sup,
        aux_weight=0.1,
        call_weight=0.1,
    )
    assert np.isfinite(list(result.values())).all()
    assert result["aux_concealed_counts"] > 0
    assert result["aux_opponent_routes"] > 0
    assert policy.self_visibility.weight.abs().sum() > 0
    before = policy.tile_beliefs.weight.detach().clone()
    result = replay.update(
        policy, optimizer, steps=1, batch=64, aux_weight=0.1, call_weight=0.1
    )
    assert result["replay_concealed_counts"] > 0
    assert result["replay_opponent_routes"] > 0
    torch.testing.assert_close(before, policy.tile_beliefs.weight, atol=0, rtol=0)


def test_initial_hand_sizes_use_only_known_tiles_and_melds(policy):
    table = pon_offer(3)
    table.play(1)
    inputs = policy._inputs([table.observation])
    raw = policy(inputs, count_predictions=True)[2]
    mean = (raw.softmax(-1) * torch.arange(5)).sum(-1)
    torch.testing.assert_close(mean.sum(-1), torch.tensor([[10.0, 13.0, 13.0, 13.0]]))
    events = torch.zeros((1, 6, 9), dtype=torch.long)
    for i, (seat, kind) in enumerate(
        [
            (1, "chi"),
            (2, "pon"),
            (2, "chakan"),
            (1, "ankan"),
            (3, "daiminkan"),
            (0, "discard"),
        ]
    ):
        events[0, i, 0] = KINDS.index(kind)
        events[0, i, 5] = seat
    reader = policy.opponents.tiles
    assert reader.meld_counts(events).tolist() == [[0, 2, 1, 1]]
    assert reader.prior[80, 4, 4, 2:].isneginf().all()
    torch.testing.assert_close(reader.prior[80, 4, 4, 1].exp(), torch.tensor(4 / 80))


def test_next_discard_labels_distinguish_tiles_in_the_hand_and_later_draws():
    from experiments.mahjong_belief_probe import next_discards, throw_metrics

    moves = [
        {"deal": 0, "seat": 2, "action": ["discard", 0]},
        {"deal": 0, "seat": 3, "action": ["pass"]},
        {"deal": 0, "seat": 3, "action": ["riichi", 100]},
        {"deal": 0, "seat": 0, "action": ["discard", 9]},
        {"deal": 0, "seat": 3, "action": ["discard", 18]},
        {"deal": 1, "seat": 1, "action": ["discard", 48]},
    ]
    labels = next_discards(
        moves, {0: [{100}, {8}, {48}]}, {0: False, 2: False, 3: True, 4: True, 5: False}
    )
    assert labels.tolist() == [[[25, 0, 1], [2, 1, 0], [34, 0, 0]]]
    score = throw_metrics(labels, np.array([[25, 4, 5]]))
    assert score["held_now"] == {"n": 1, "top1": 1}
    assert score["tsumogiri"]["top1"] == 0 and score["no_discard"] == 1
