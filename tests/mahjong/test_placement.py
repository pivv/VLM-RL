"""Endgame exercises must obey the same offers, furiten and settlement as full games."""

import hashlib
from collections import Counter
from copy import deepcopy
from random import Random

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_grp
from experiments import mahjong_ppo as train
from experiments.mahjong_curriculum import endgame_table, training_stage
from experiments.mahjong_recipe import S_UTILITY
from vlm_rl.envs.mahjong import placement as rank
from vlm_rl.envs.mahjong.env import decision_view

from .test_hand_forecast import model, views
from .test_riichi_kan import discard_draw, kinds


def policy(enabled=True, utility=None):
    return model(
        "forecast_critic",
        rank_forecast=enabled,
        rank_utility=utility,
        separate_public=True,
        tile_safety=True,
        opponent_yaku=True,
        value_head="hlgauss",
    )


def accept(t):
    t.play(1)
    while t.phase == "play":
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.phase == "end"
    return rank.index(t.scores(), 0) + 1


def test_same_wall_and_hand_different_payer_reverses_last_place():
    t, _ = endgame_table(56, 169, False, 0, scenario="close")
    direct = deepcopy(t)
    assert t.scores() == [19000, 21100, 37000, 22900]
    assert t.observation.win.source == 3
    assert kinds(t) == ["pass", "ron"]
    assert rank.quotes(t.observation)[1, rank.CHANGE] == 0
    assert accept(direct) == 4
    t.play(0)
    discard_draw(t, 0)
    discard_draw(t, 1)
    while t.turn != 0:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert kinds(t) == ["pass", "ron"]
    assert t.observation.win.source == 1
    assert accept(t) == 3
    assert t.scores()[0] == direct.scores()[0] == 20300
    assert t.scores()[1] == 19800


def test_exact_ron_does_not_need_hidden_players_or_ura():
    offers = []
    for case, expected in (("close", 4), ("jump", 3), ("protect", 1), ("far", 4)):
        t, _ = endgame_table(0, 169, True, 0, scenario=case)
        offers.append(t.observation)
        q = rank.quotes(t.observation)
        assert not q[0].any()
        assert q[1, rank.EXACT] and not q[1, rank.MULTI] and q[1, rank.ENDS]
        assert q[1, rank.AFTER] == expected
        assert q[1, rank.QUOTED] == pytest.approx(rank.BONUS[expected - 1] / rank.SCALE)
        assert accept(t) == expected
    assert all(
        o.hand == offers[0].hand and o.history == offers[0].history for o in offers
    )
    assert rank.index([200, 200, 400, 200], 0) == 1
    assert rank.index([200, 200, 400, 200], 0, initial_dealer=1) == 3


def test_legal_tsumo_after_pass_can_finish_second_without_first_turn_yakuman():
    t, _ = endgame_table(6, 169, False, 0, scenario="close")
    assert rank.quotes(t.observation)[1, rank.MULTI]
    t.play(0)
    while kinds(t) != ["pass", "tsumo"]:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.observation.win.points == 4000
    q = rank.quotes(t.observation)[1]
    assert q[rank.EXACT] and q[rank.AFTER] == 2
    assert accept(t) == 2


def test_known_distributions_and_learned_estimates_feed_action_tokens():
    exact = endgame_table(0, 169, False, 0, scenario="close")[0].observation
    uncertain = endgame_table(56, 169, False, 0, scenario="close")[0].observation
    discard, _, riichi = views()
    obs = [exact, uncertain, riichi, discard]
    p, base = policy(), policy(False)
    x = p._inputs(obs)
    logits, value, pred = p(x, forecast_predictions=True)
    torch.testing.assert_close((logits, value), base(base._inputs(obs)))
    f = pred.placement_features
    assert f.shape == (*logits.shape, rank.FEATURES)
    assert not f.requires_grad
    assert not f[x[2][..., 0] == 0].any()
    assert f[0, 1, -6:].tolist() == [0, 0, 0, 1, -0.5, 0]
    assert f[0, 0, -1] > 0 and not f[0, 0, : rank.WIDTH].any()
    assert f[1, 1, -1] > 0 and not f[1, 1, rank.EXACT]
    assert f[2, 1, rank.URA] and not f[2, 1, rank.EXACT]
    assert not f[2, 1, rank.ENDS]
    assert f[3, 0, -1] > 0
    (logits[0, 1] - logits[0, 0]).backward()
    head = p.actor_decoder.forecast
    assert head.rank_project.weight.grad.abs().sum() > 0
    assert head.ranks.readout.weight.grad is None


def test_drills_cover_late_decisions_and_keep_full_deal_schedule():
    counts = Counter()
    for update in range(1, 129):
        start = training_stage(update, 128, "v3", endgame=True)
        counts[start] += 1
        if start != "endgame":
            assert start == training_stage(update, 128, "v3")
            continue
        for seed in range(1222 + (update - 1) * 8, 1222 + update * 8):
            seats = [s for s in range(3) if (s - seed) % 4 >= 1 + (seed // 4) % 2]
            seat = Random(seed).choice(seats)
            t, name = endgame_table(
                seed, 169, Random(seed ^ 0x5A17).random() < 0.5, seat
            )
            assert t.turn == seat and t.round == 7
            assert sorted(t._state.game.mahjong_tiles) == list(range(136))
            counts[name] += 1
    assert counts["normal"] == 70
    assert counts["endgame"] == 6
    assert [counts[key] for key in ("close", "jump", "far", "protect")] == [12] * 4


@pytest.mark.parametrize("utility", [rank.BONUS, S_UTILITY])
def test_rank_only_terminal_branch_and_fresh_forecast_labels(tmp_path, utility):
    path = tmp_path / "grp.pt"
    torch.save({"model": mahjong_grp.GlobalReward().state_dict()}, path)
    frozen = (str(path), hashlib.sha256(path.read_bytes()).hexdigest())
    p = policy(utility=utility)
    labels = {}
    paths, stats = train.play(
        p,
        [0, 6],
        game_type=169,
        start="endgame",
        supervision=labels,
        round_rewards=True,
        rank_only=True,
        compact=True,
        grp_checkpoint=frozen,
        grp_branches=True,
        branches_per_match=2,
        branch_repeats=1,
    )
    assert stats["branch_kind.ron"] >= 2
    assert stats["branch_grp_terminal"] >= 2
    for rollout in paths:
        ranks = {labels["rank", id(s.obs)] for s in rollout.steps}
        assert len(ranks) == 1
        assert sum(s.reward for s in rollout.steps) == pytest.approx(
            utility[ranks.pop()] / rank.SCALE
        )
    classifier = p.actor_decoder.forecast.ranks.readout.weight
    before = classifier.detach().clone()
    result = train.minibatch_update(
        p,
        torch.optim.Adam(p.parameters()),
        paths,
        1,
        64,
        0.8,
        supervision=labels,
        aux_weight=0.1,
        branch_weight=0.1,
    )
    assert np.isfinite(result["aux_rank_nll"]) and result["aux_rank_nll"] > 0
    assert not torch.equal(before, classifier)


def test_equal_points_real_pass_branch_gets_the_placement_gap_once():
    class PublicPolicy:
        @staticmethod
        def encode(observation):
            return observation

    def predict(model, obs, *args, actor_only):
        assert actor_only
        result = []
        for view in obs:
            if view.choices[0].kind == "pass":
                result.append((int(view.seat == 0 and view.choices[1].kind == "ron"),))
            else:
                result.append(
                    (
                        next(
                            i
                            for i, c in enumerate(view.choices)
                            if c.kind == "discard" and c.tiles == (view.hand[-1],)
                        ),
                    )
                )
        return result

    t, _ = endgame_table(56, 169, False, 0, scenario="close")
    root = cf.Root(56, 7, "ron", (1, 0), t, 42)
    labels, counts = {}, Counter()
    cf.evaluate(
        [root],
        2,
        lambda *_: PublicPolicy,
        predict,
        labels,
        counts,
        grp=object(),
        rank_only=True,
    )
    assert counts["branch_grp_terminal"] == 4
    assert counts["branch_grp_ties_broken"] == 1
    assert labels["branch", 7].gap == 10000
    assert t.scores() == [19000, 21100, 37000, 22900]


def test_thirty_thousand_threshold_and_advance_sticks():
    t, _ = endgame_table(0, 169, True, 0, scenario="close")
    t.board.player_scores[:] = [235, 245, 260, 250]
    t.board.combo = 2
    t.board.reach_stick = 1
    ob, _ = decision_view(t.board, 0, t._state.offer, t._state.history)
    q = rank.quotes(ob)[1]
    assert not q[rank.MULTI] and not q[rank.EXACT] and not q[rank.ENDS]
    assert not q[rank.QUOTED]
    assert q[rank.RECEIVED] * 8000 == pytest.approx(2900)
    t.play(1)
    assert t.phase == "round" and t.scores() == [26400, 24500, 26000, 23100]
    t.deal()
    assert t.round == 8 and t.scores() == [26400, 24500, 26000, 23100]


def test_s_prices_last_place_consistently_without_changing_settlement():
    table = endgame_table(0, 169, False, 0, scenario="close")[0]
    p = policy(utility=S_UTILITY)
    x = p._inputs([table.observation])
    f = p(x, forecast_predictions=True)[2].placement_features[0, 1]
    assert f[rank.QUOTED].item() == pytest.approx(-0.8)
    assert f[-2:].tolist() == pytest.approx([-0.8, 0])
    assert accept(table) == 4
    assert rank.BONUS[-1] == -25000
    proxy = mahjong_grp.placement(
        mahjong_grp.PROGRESS,
        [
            [8, 0, 0, 25000, 25000, 25000, 25000],
            [8, 8, 0, 20000, 30000, 26000, 24000],
        ],
        S_UTILITY,
    )
    assert proxy[0].tolist() == [-3750] * 4
    assert proxy[1, 0] == -40000
    assert proxy.sum(1).tolist() == [-15000, -15000]
    model = mahjong_grp.GlobalReward()
    board = torch.tensor([[8, 4, 0, 22000, 30000, 26000, 22000]])
    torch.testing.assert_close(
        mahjong_grp.placement(model, board, S_UTILITY),
        model(board).ranks @ torch.tensor(S_UTILITY).float(),
    )


def test_overtake_thresholds_match_minimum_payments_and_seat_priority():
    # Exhaustively enumerate rounded nondealer/dealer payments in hundreds.
    rows, expected = [], []
    for dealer in range(4):
        for index in range(8):
            for gap in (0, 1, 2, 4, 7, 11, 30, 43, 75, 110, 200):
                honba, sticks = index % 3, index % 2
                state = torch.zeros(89)
                state[1:4] = gap / 250
                state[8 + dealer] = 1
                state[16:19] = torch.tensor([index / 12, honba / 5, sticks / 4])
                rows.append(state)
                priority = (index - dealer) % 4
                targets = []
                for rival in (1, 2, 3):
                    need = gap + int((priority + rival) % 4 < priority)
                    pay = max(0, need - 10 * sticks - 4 * honba)
                    if dealer == 0:
                        options = [(3 * k, 4 * k) for k in range(100)]
                    else:
                        options = [
                            (2 * k + d, 2 * k + d + (d if dealer == rival else k))
                            for k in range(100)
                            for d in {2 * k, max(0, 2 * k - 1)}
                        ]
                    tsumo = min(a for a, b in options if b >= pay)
                    targets.append(
                        [
                            need,
                            max(0, (need - 10 * sticks + 1) // 2 - 3 * honba),
                            max(0, need - 10 * sticks - 3 * honba),
                            tsumo,
                        ]
                    )
                expected.append(targets)
    torch.testing.assert_close(
        rank.overtake_thresholds(torch.stack(rows)) * 80, torch.tensor(expected).float()
    )


def test_rank_targets_separate_actor_and_critic_projections():
    p = model(
        "forecast_critic", rank_forecast=True, rank_targets=True, separate_public=True
    )
    t = endgame_table(0, 169, False, 0, scenario="close")[0]
    logits, value = p(p._inputs([t.observation]))
    (logits[0, 1] - logits[0, 0]).backward(retain_graph=True)
    assert p.actor_targets.weight.grad.abs().sum() > 0
    assert p.critic_targets.weight.grad is None
    p.zero_grad(set_to_none=True)
    value.sum().backward()
    assert p.critic_targets.weight.grad.abs().sum() > 0
    assert p.actor_targets.weight.grad is None
