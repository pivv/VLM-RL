from copy import deepcopy
from itertools import combinations, product
from random import Random

import numpy as np
import pytest

from vlm_rl.envs.mahjong import MahjongBoard, MahjongGame
from vlm_rl.envs.mahjong.env import options

from .test_game import check_board, equivalent
from .test_hands import completed


def physical(types):
    seen = [0] * 34
    result = []
    for t in types:
        result.append(t * 4 + seen[t])
        seen[t] += 1
        assert seen[t] <= 4
    return result


@pytest.mark.parametrize("winner", range(4))
def test_payments(legacy, winner):
    ref, board = legacy.MahjongBoard(), MahjongBoard()
    for han, fu in product(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 26, 39],
        [20, 25, 30, 40, 50, 60, 70, 110],
    ):
        assert ref.compute_basic_score(han, fu) == board.compute_basic_score(han, fu)
    for dealer, source, pao, stick in product(
        range(4), range(4), [-1, *range(4)], [False, True]
    ):
        if pao == winner:
            continue
        for b in (ref, board):
            b.oya = dealer
            b.combo = 3
            b.reach_stick = 2
            b.players[winner].pao_who = pao
        for base in [2.4, 3.2, 19.2, 20, 30, 60, 80, 160]:
            args = (winner, source, base, stick)
            actual = board.compute_score(*args)
            assert np.array_equal(ref.compute_score(*args), actual)
            assert actual.sum() == 20 * stick


@pytest.mark.parametrize("dealer", range(4))
def test_draws_and_final_ranking(legacy, dealer):
    ref, board = legacy.MahjongBoard(), MahjongBoard()
    for b in (ref, board):
        b.oya = dealer
    for n in range(5):
        for seats in combinations(range(4), n):
            for name in ("compute_ryuukyoku_scores", "compute_nm_scores"):
                old = getattr(ref, name)(list(seats))
                new = getattr(board, name)(list(seats))
                assert np.array_equal(old, new)
                assert new.sum() == 0
    for scores in ([250] * 4, [310, 220, 310, 160], [550, -20, 100, 350]):
        for b in (ref, board):
            b.player_scores = np.array(scores)
            b.reach_stick = (1000 - sum(scores)) // 10
            b.process_owari()
        assert np.array_equal(ref.owari_points, board.owari_points)
        assert board.owari_points.sum() == pytest.approx(0)


def test_physical_meld_order_and_dora(legacy):
    ref, board = legacy.MahjongBoard(), MahjongBoard()
    rng = Random(301)
    for tile in range(136):
        assert ref.compute_dora_tile_type(tile) == board.compute_dora_tile_type(tile)
        for _ in range(10):
            t = tile // 4
            candidates = [
                x for x in range(max(0, t - 2) * 4, min(34, t + 3) * 4) if x != tile
            ]
            hand = rng.sample(candidates, min(len(candidates), 13))
            ref.players[1].hand = board.players[1].hand = hand
            for method in (
                "compute_chi_availables",
                "compute_pon_availables",
                "compute_daiminkan_availables",
            ):
                assert getattr(ref, method)(1, 0, tile) == getattr(board, method)(
                    1, 0, tile
                )
            assert ref.compute_ankan_availables(1) == board.compute_ankan_availables(1)


@pytest.mark.parametrize("win_type", ["tsumo", "ron", "rinshan_tsumo", "chakan"])
def test_fu_yaku_and_best_decomposition(legacy, win_type):
    ref, board = legacy.MahjongBoard(), MahjongBoard()
    rng = Random(84)
    special = [
        [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33, 33],
        [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 3],
        [1, 1, 5, 5, 10, 10, 15, 15, 20, 20, 27, 27, 30, 30],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
        [31] * 3 + [32] * 3 + [33] * 3 + [9] * 3 + [27] * 2,
    ]
    for tiles in special + [completed(rng, 4) for _ in range(120)]:
        hand = physical(tiles)
        for b in (ref, board):
            b.players[1].hand = hand.copy()
            b.players[1].is_first = False
            b.players[1].is_reached = True
            b.doras = [0, 15]
            b.uradoras = [3, 6]
        args = (1, hand[-1], win_type)
        assert equivalent(
            ref.compute_best_agari(*args), board.compute_best_agari(*args)
        )
        assert ref.compute_player_dora_num(1) == board.compute_player_dora_num(1)


def test_riichi_conversion_and_payment(legacy):
    old, board = legacy.MahjongBoard(), MahjongBoard()
    hand = physical([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 30])
    for b in (old, board):
        b.players[0].hand = hand[:-1]
        b.acquire_waiting_tile_types(0)
        b.players[0].hand.append(hand[-1])
        b.players[0].is_reach_available = True
        b.players[0].last_tsumoed = True
        b.agari_tile = hand[-1]
    offered = list(options(board, 0, ("defg", 0, [])))
    actual = [c.tiles[0] for c, _ in offered if c.kind == "riichi"]
    expected = [
        t for t in hand if old.compute_hand_is_tenpai([v for v in hand if v != t])
    ]
    assert actual == expected and hand[-1] in actual
    batch = next(e for c, e in offered if c.kind == "riichi" and c.tiles == (hand[-1],))
    for b in (old, board):
        b.process_reach(batch[0])
        b.process_defg(batch[1])
        b.process_reach(("reach", 0, 2))
    check_board(old, board)
    assert board.player_scores.tolist() == [240, 250, 250, 250]
    assert board.reach_stick == 1
    assert board.players[0].is_ippatsu


@pytest.mark.parametrize("n", [1, 2, 3])
def test_simultaneous_wins(legacy, n):
    ref, game = legacy.MahjongGame(169, "self_play"), MahjongGame()
    old, board = ref.get_init_board(), game.get_init_board()
    for b in (old, board):
        b.dora_indicators = [5]
        b.reach_stick = 1
        b.player_scores[0] -= 10
    batch = [
        ("agari", seat, (0, 20.0, 30, "yaku", [1], [1])) for seat in range(1, n + 1)
    ]
    a = ref.get_next_state(old, deepcopy(batch))
    b = game.get_next_state(board, deepcopy(batch))
    assert a[2] == b[2]
    check_board(old, board)
    assert game.tile_index == 0
    assert b[2] == (("ryuukyoku", "ron3") if n == 3 else ("init",))
