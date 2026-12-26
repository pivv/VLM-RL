from dataclasses import replace
from functools import partial
from random import Random

import numpy as np
import pytest
import torch

from experiments.mahjong_curriculum import deal_near_ready
from experiments.mahjong_ppo import minibatch_update, play
from experiments.mahjong_vs_sl import choose_greedy, training_counts
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.board import MahjongBoard
from vlm_rl.envs.mahjong.env import Choice
from vlm_rl.envs.mahjong.hands import ORPHANS, waits
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode
from vlm_rl.envs.mahjong.shape import distance


def test_web_duel_separates_match_count_and_training_seed_range():
    plain = {"config": {"seed": 1222, "batch": 8}, "iteration": 96}
    assert training_counts(plain) == (768, 1222 + 768)
    curriculum = {
        "config": {**plain["config"], "drill_batch": 32},
        "iteration": 388,
        "self_grp": {"seen": 1024},
    }
    assert training_counts(curriculum) == (1024, 1222 + 388 * 32)
    curriculum["config"]["yaku_extra"] = 16
    assert training_counts(curriculum) == (1024, 1222 + 388 * 48)


def test_kuikae_must_leave_a_legal_discard():
    b = MahjongBoard()
    # Reproduced at South 2, chi 4s with 2s/3s leaving only 4s.
    b.players[3].hand = [77, 80, 85, 87]
    assert b.compute_chi_availables(3, 2, 86) == []
    b.players[3].hand = [72, 75, 77, 80]
    assert b.compute_chi_availables(3, 2, 86) == []
    b.players[3].hand = [72, 77, 80, 85]
    assert b.compute_chi_availables(3, 2, 73) == []
    b.players[3].hand = [77, 80, 85, 90]
    assert b.compute_chi_availables(3, 2, 86) == [
        (2, 2, [77, 80, 86]),
        (2, 1, [80, 86, 90]),
    ]


def counts(tiles):
    return [tiles.count(i) for i in range(34)]


@pytest.mark.parametrize(
    "tiles",
    [
        [0, 1, 2, 11, 12, 13, 21, 22, 23, 5, 6, 30, 30],
        [1, 1, 4, 4, 9, 9, 11, 11, 22, 22, 28, 28, 30],
        list(ORPHANS),
        [0, 1, 2, 8],
        [4],
        [0, 0, 0, 0, 2, 3, 4, 22, 23, 24, 12, 13, 14],
    ],
)
def test_shanten_agrees_with_exact_winning_draws(tiles):
    c = counts(tiles)
    s, mask = distance(c)
    ready = waits(c)
    assert (s == 0) == bool(ready)
    if ready:
        assert [i for i in range(34) if (mask >> i) & 1] == ready


def test_improving_draws_one_away_brute_force():
    for seed in range(3):
        t = Table((), seed, wall_transform=partial(deal_near_ready, one_away=True))
        for p in t.board.players:
            c = counts([x // 4 for x in p.hand[:13]])
            s, mask = distance(c)
            assert s == 1
            for take in range(34):
                ready = False
                if c[take] < 4:
                    c[take] += 1
                    for drop in range(34):
                        if not c[drop]:
                            continue
                        c[drop] -= 1
                        ready = bool(waits(c))
                        c[drop] += 1
                        if ready:
                            break
                    c[take] -= 1
                assert bool(mask & (1 << take)) == ready


def test_tile_first_keeps_split_mass_and_conditional_riichi():
    choices = (
        Choice("discard", (4,)),
        Choice("riichi", (4,)),
        Choice("discard", (12,)),
    )
    assert choose_greedy(choices, torch.tensor([0.27, 0.33, 0.4]).log()) == 1
    assert choose_greedy(choices, torch.tensor([0.33, 0.27, 0.4]).log()) == 0
    assert choose_greedy(choices, torch.tensor([0.11, 0.19, 0.7]).log()) == 2
    assert choose_greedy((Choice("pass"), Choice("ron")), torch.tensor([0.0, 1.0])) == 1


@pytest.fixture
def shaped():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            yield MahjongPolicy(width=16, layers=1, hand_shape=True)
    finally:
        torch.set_num_threads(threads)


def test_visible_hand_features_are_permutation_equivariant(shaped):
    ob = Table((), 1219).observation
    assert encode(ob).shape is None
    tiles = list(ob.hand[:-1])
    Random(20).shuffle(tiles)
    shuffled = replace(ob, hand=(*tiles, ob.hand[-1]))
    l, v = shaped(shaped._inputs([ob, shuffled]))
    torch.testing.assert_close(l[0], l[1])
    torch.testing.assert_close(v[0], v[1])
    a = shaped.encode(ob)
    assert a.shape.shape == (14, 6)
    assert np.isfinite(a.shape).all()


def test_minibatch_ppo_preserves_rollout_and_pays_only_settlement(shaped):
    paths, _ = play(shaped, [721], start="tenpai", round_rewards=True)
    assert sum(s.reward for p in paths for s in p.steps) == pytest.approx(0.0)
    old = [s.log_prob for p in paths for s in p.steps]
    before = shaped.shape_projection.weight.detach().clone()
    optimizer = torch.optim.Adam(shaped.parameters(), lr=0.001)
    metrics = minibatch_update(
        shaped, optimizer, paths, epochs=2, size=64, gae_lambda=0.95
    )
    assert metrics["ppo_steps"] == len(old)
    assert np.isfinite(list(metrics.values())).all()
    assert not torch.equal(before, shaped.shape_projection.weight)
    assert old == [s.log_prob for p in paths for s in p.steps]


def test_normal_deals_unaffected_by_training_shuffle(shaped):
    a, first = play(shaped, [721], start="normal")
    b, second = play(shaped, [721], start="normal", shuffle_opening=True)
    assert first == second
    assert [[s.action for s in p.steps] for p in a] == [
        [s.action for s in p.steps] for p in b
    ]


@pytest.mark.parametrize("seed", [1000080000, 1000080001, 1000080002])
def test_yakuman_probe_rules_and_information_boundary(seed):
    from experiments.mahjong_yakuman import initial_table, scenarios, yakuman_discards

    for kind, faces, target in scenarios(seed):
        t = initial_table(seed, faces)
        assert sorted(t._state.game.mahjong_tiles) == list(range(136))
        if kind.startswith("kokushi"):
            assert [c.kind for c in t.choices] == ["pass", "yao9"]
            t.play(0)
        before = t.board.players[0].hand[:]
        plans = yakuman_discards(t)
        assert before == t.board.players[0].hand
        assert t.board.players[0].is_first
        if kind in ("kokushi_9", "sequence_control"):
            assert not plans
        else:
            assert set(plans) == {target}
            name = "suuankou" if kind == "suuankou" else "kokushi musou"
            assert any(y.startswith(name) for y in plans[target])
        t._state.game.mahjong_tiles[55:] = 0
        for p in t.board.players[1:]:
            p.hand = []
        assert yakuman_discards(t) == plans


@torch.inference_mode()
def test_wait_comparison_changes_only_the_declared_discard(shaped):
    from experiments.mahjong_pairs import wall_id
    from experiments.mahjong_wait_comparison import compare, openings
    from experiments.mahjong_yakuman import scenarios

    seed = 1000090000
    for kind, _, middle in scenarios(seed):
        if kind.startswith("kokushi"):
            continue
        left, right, _ = openings(seed, kind, shaped)
        assert wall_id(left) == wall_id(right)
        first, second = left.log[0], right.log[0]
        assert first["kind"] == second["kind"] == "riichi"
        assert first["tiles"][0] // 4 == middle
        assert abs(second["tiles"][0] // 4 - middle) == 1
    results = compare(shaped, 3, seed, batch=2)
    assert set(results) == {"suuankou", "sequence_control"}
    for r in results.values():
        diff = r["middle"]["delta"] - r["side"]["delta"]
        assert r["mean_difference"] == pytest.approx(diff / 3)
        assert r["ci95"][0] <= r["mean_difference"] <= r["ci95"][1]
        assert r["side"]["yakuman"] == 0
    assert results["sequence_control"]["middle"]["yakuman"] == 0


def test_opponent_labels_separate_tenpai_from_legal_ron(shaped):
    from experiments.mahjong_opponent_probe import labels

    from .test_riichi_kan import READY, deal

    t = deal([3, 3, 5, 5, 6, 7, 8, 11, 12, 13, 25, 26, 32], [20], south=READY)
    while t.choices[0].kind == "pass":
        t.play(0)
    assert t.turn == 0
    south = t.board.players[1]
    before = south.hand[:]
    tile = t.observation.hand[-1]
    assert tile // 4 == 20
    original = shaped.encode(t.observation)
    ready, danger = labels(t, [tile])
    assert ready[0] and danger == [True] and south.hand == before
    for field in ("is_furiten", "is_temp_furiten"):
        setattr(south, field, True)
        assert labels(t, [tile]) == (ready, [False])
        # The omniscient probe's training target must not become a feature.
        encoded = shaped.encode(t.observation)
        for name in ("state", "tokens", "choices", "shape"):
            np.testing.assert_equal(getattr(encoded, name), getattr(original, name))
        setattr(south, field, False)


def test_opponent_probe_half_credit_for_ties():
    from experiments.mahjong_opponent_probe import auc

    y = np.array([0, 0, 1, 1])
    assert auc(y, y) == 1
    assert auc(y, 1 - y) == 0
    assert auc(y, np.ones_like(y)) == 0.5
    assert auc(y, np.array([0, 1, 1, 2])) == 0.875


def test_history_positions_are_global_and_seats_are_relative():
    from experiments.mahjong_opponent_probe import seat_history
    from vlm_rl.envs.mahjong.env import PublicMove
    from vlm_rl.envs.mahjong.policy import KINDS

    # From seat 2, seat 1 is upstream. A call uses one history position.
    moves = (
        PublicMove(1, "discard", (16,), True),
        PublicMove(2, "chi", (8, 12, 16), called=2, source=1),
        PublicMove(2, "discard", (32,)),
        PublicMove(3, "riichi", (44,)),
    )
    ob = encode(replace(Table((), 721).observation, seat=2, history=moves))
    rows = ob.tokens[-4:]
    assert [KINDS[k] for k in rows[:, 0]] == ["discard", "chi", "discard", "riichi"]
    assert rows[:, 5].tolist() == [3, 0, 0, 1]
    assert rows[:, 6].tolist() == [4, 3, 2, 1]
    assert rows[:, 7].tolist() == [1, 4, 0, 0]
    assert rows[1, 8] == 3
    # Ignore the context, hand tokens, indicator and batch padding.
    h = np.ones((len(ob.tokens) + 5, 2))
    assert [seat_history(ob, h, j)[0] for j in range(4)] == [2, 1, 0, 1]


def test_hidden_ron_supervision_mask_and_furiten():
    from vlm_rl.envs.mahjong.opponents import discard_targets, losses

    from .test_riichi_kan import READY, deal

    t = deal([3, 3, 5, 5, 6, 7, 8, 11, 12, 13, 25, 26, 32], [20], south=READY)
    while t.choices[0].kind == "pass":
        t.play(0)
    y = discard_targets(t.board, t.observation)
    assert y.shape == (3, 49) and y[0, 0] == 1 and y[0, 1 + 20] == 1
    assert y[0, 35 + 13] == 1 and (y[0, 35:] >= 0).sum() == 12
    t.board.players[1].is_temp_furiten = True
    z = discard_targets(t.board, t.observation)
    assert (z[0, :35] == y[0, :35]).all() and z[0, 35 + 13] == 0
    logits = torch.zeros((2, 3, 49), requires_grad=True)
    masked = np.full_like(y, -1)
    parts = losses(logits, [y, masked])
    sum(parts.values()).backward()
    assert logits.grad[0, 0, -1] < 0
    assert logits.grad[1].count_nonzero() == 0
    assert logits.grad[0][y < 0].count_nonzero() == 0
    assert sum(losses(logits, [masked, masked]).values()) == 0


def test_opponent_training_keeps_labels_out_of_actions_and_reward(shaped):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = MahjongPolicy(width=16, layers=1, hand_shape=True, opponent_aux=True)
    base, stats = play(shaped, [721], start="tenpai", round_rewards=True)
    supervision = {}
    paths, other = play(
        model, [721], start="tenpai", round_rewards=True, supervision=supervision
    )
    assert stats == other
    for r, p in zip(base, paths, strict=True):
        assert [(s.action, s.reward, s.log_prob, s.value) for s in r.steps] == [
            (s.action, s.reward, s.log_prob, s.value) for s in p.steps
        ]
    assert len(supervision) > 0 and set(supervision) <= {
        id(s.obs) for r in paths for s in r.steps
    }
    old = [s.log_prob for r in paths for s in r.steps]
    before = model.opponents.ron[-1].weight.detach().clone()
    metrics = minibatch_update(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        paths,
        2,
        64,
        0.95,
        supervision=supervision,
        aux_weight=0.1,
    )
    assert all(metrics["aux_" + key] > 0 for key in ("tenpai", "wait", "ron"))
    assert not torch.equal(before, model.opponents.ron[-1].weight)
    assert model.opponents.actor.weight.count_nonzero() > 0
    assert model.opponents.value.weight.count_nonzero() > 0
    assert old == [s.log_prob for r in paths for s in r.steps]
