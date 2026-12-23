from collections import Counter
from functools import partial

import numpy as np
import pytest

from experiments.mahjong_curriculum import deal_near_ready, stage
from experiments.mahjong_mixed import lineups
from experiments.mahjong_ppo import play
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.hands import waits


def has_ready_swap(counts):
    for take in range(34):
        if not counts[take]:
            continue
        for draw in range(34):
            if counts[draw] == 4 or draw == take:
                continue
            after = counts.copy()
            after[take] -= 1
            after[draw] += 1
            if waits(after):
                return True
    return False


@pytest.mark.parametrize("one_away", [False, True])
def test_curriculum_deals_physical_tiles_and_exact_distance(one_away):
    transform = partial(deal_near_ready, one_away=one_away)
    for seed in range(12):
        t = Table((), seed, wall_transform=transform)
        wall = t._state.game.mahjong_tiles
        assert sorted(wall) == list(range(136))
        assert t.scores() == [25000] * 4 and t.turn == 0
        for seat, hand in enumerate(wall[1:53].reshape(4, 13)):
            player = t.board.players[seat]
            assert sorted(player.hand[:13]) == sorted(hand)
            counts = np.bincount(hand // 4, minlength=34)
            if one_away:
                assert not waits(counts)
                assert has_ready_swap(counts)
            else:
                assert waits(counts)
        other = Table((), seed, wall_transform=transform)
        assert np.array_equal(other._state.game.mahjong_tiles, wall)
        assert not np.array_equal(Table((), seed)._state.game.mahjong_tiles, wall)


def test_training_only_stages():
    assert [stage(i, 8) for i in range(1, 9)] == ["tenpai"] * 3 + ["one_away"] * 3 + [
        "normal"
    ] * 2
    for start in ("tenpai", "one_away"):
        with pytest.raises(ValueError, match="normal starts"):
            play(None, [1], reference=object(), start=start)


def test_mixed_evaluation_covers_every_seating_once():
    arrangements = [row for i in range(6) for row in lineups(i)]
    assert len(set(arrangements)) == 24
    for i in range(6):
        for name in ("web", "initial", "regular", "curriculum"):
            assert sorted(row.index(name) for row in lineups(i)) == list(range(4))
    assert Counter(row[0] for row in arrangements) == dict.fromkeys(
        ("web", "initial", "regular", "curriculum"), 6
    )


@pytest.mark.parametrize("dealer", range(4))
@pytest.mark.parametrize("one_away", [False, True])
def test_shuffle_opening_preserves_every_nominal_14_tile_hand(dealer, one_away):
    def make(first):
        rng = np.random.RandomState(101)
        wall = rng.permutation(136)
        deal_near_ready(wall, rng, one_away=one_away, shuffle_from=first)
        return wall, rng.randint(10**6)

    base, following = make(None)
    swapped, next_seed = make(dealer)
    assert next_seed == following
    assert sorted(swapped) == list(range(136))
    assert np.array_equal(swapped[57:], base[57:]) and swapped[0] == base[0]
    assert not np.array_equal(swapped[53:57], base[53:57])
    for offset in range(4):
        seat = (dealer + offset) % 4
        i = 1 + 13 * seat
        indices = [*range(i, i + 13), 53 + offset]
        assert sorted(swapped[indices]) == sorted(base[indices])


def test_mixed_deals_are_reproducible_and_rotate_relative_difficulty():
    transform = partial(deal_near_ready, one_away=False, mixed=True)
    ready_seats, far_seats = set(), set()
    for seed in range(16):
        t = Table((), seed, wall_transform=transform)
        wall = t._state.game.mahjong_tiles
        assert np.array_equal(
            wall, Table((), seed, wall_transform=transform)._state.game.mahjong_tiles
        )
        assert sorted(wall) == list(range(136))
        categories = []
        for seat, hand in enumerate(wall[1:53].reshape(4, 13)):
            counts = np.bincount(hand // 4, minlength=34)
            if waits(counts):
                ready_seats.add(seat)
                categories.append(0)
            elif has_ready_swap(counts):
                categories.append(1)
            else:
                far_seats.add(seat)
        assert 0 in categories and 1 in categories
    assert ready_seats == far_seats == set(range(4))
    with pytest.raises(ValueError, match="normal starts"):
        play(None, [1], reference=object(), start="mixed")


def test_interleaved_recipe_still_finishes_on_normal_deals():
    sequence = [stage(i, 128, version="v2") for i in range(1, 129)]
    assert sequence[7] == "normal"
    assert Counter(sequence) == {
        "yaku": 18,
        "tenpai": 10,
        "mixed": 14,
        "one_away": 16,
        "normal": 70,
    }
    assert sequence[80:] == ["normal"] * 48
