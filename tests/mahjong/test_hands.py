from random import Random

import numpy as np
import pytest

from vlm_rl.envs.mahjong.hands import ORPHANS, is_win, waits


def counts(tiles):
    return np.bincount(tiles, minlength=34).astype(np.int32)


@pytest.mark.parametrize(
    "tiles, expected",
    [
        (ORPHANS, list(ORPHANS)),
        (ORPHANS[:-1] + (0,), [33]),
        ((0, 0, 1, 1, 10, 10, 15, 15, 20, 20, 27, 27, 30), [30]),
        ((0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8), list(range(9))),
        ((0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6), [0, 3, 6]),
        ((6, 7, 8, 9), [9]),
        ((27, 27, 28, 28), [27, 28]),
        ((33,), [33]),
        ((0, 0, 0, 0), []),
    ],
)
def test_edge_waits(legacy, tiles, expected):
    board = legacy.MahjongBoard()
    hand = counts(tiles)
    assert (
        waits(hand) == expected == board.acquire_waiting_tile_types_from_keep_nums(hand)
    )
    assert waits(hand, False) == board.acquire_waiting_tile_types_from_keep_nums(
        hand.copy(), False
    )
    for tile in expected:
        assert is_win(counts((*tiles, tile)))


def completed(rng, n):
    while True:
        tiles = [rng.randrange(34)] * 2
        for _ in range(n):
            if rng.randrange(2):
                tiles.extend([rng.randrange(34)] * 3)
            else:
                start = 9 * rng.randrange(3) + rng.randrange(7)
                tiles.extend(range(start, start + 3))
        if max(counts(tiles)) <= 4:
            return tiles


@pytest.mark.parametrize("melds", range(5))
def test_generated_and_random_hands(legacy, melds):
    board = legacy.MahjongBoard()
    rng = Random(506 + melds)
    for i in range(2000):
        if i % 2:
            tiles = completed(rng, melds)
            assert is_win(counts(tiles))
        else:
            tiles = [t // 4 for t in rng.sample(range(136), 3 * melds + 2)]
        hand = counts(tiles)
        assert is_win(hand) == board.check_agari_from_keep_nums(hand)
        tiles.pop(rng.randrange(len(tiles)))
        hand = counts(tiles)
        for multi in [True, False]:
            assert waits(
                hand, multi
            ) == board.acquire_waiting_tile_types_from_keep_nums(hand.copy(), multi), (
                tiles
            )
        assert hand.tolist() == counts(tiles).tolist()
