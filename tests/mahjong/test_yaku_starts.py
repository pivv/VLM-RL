from collections import Counter
from random import Random

import numpy as np
import pytest

from experiments.mahjong_ppo import play
from experiments.mahjong_yaku_starts import SHAPES, YakuStart, starting_faces
from experiments.mahjong_yao9 import opening
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.hands import ORPHANS, waits


@pytest.mark.parametrize("shape", SHAPES)
def test_shape_distance_and_stock(shape):
    for seed in range(40):
        faces = starting_faces(Random(seed), shape)
        counts = np.bincount(faces, minlength=34)
        assert len(faces) == 13 and len(counts) == 34 and max(counts) <= 4
        ready = waits(counts)
        if shape.startswith(("kokushi", "orphans")):
            n = int(shape.split("_")[-1])
            assert len(set(faces).intersection(ORPHANS)) == n
            assert len(ready) == {13: 13, 12: 1, 11: 0, 9: 0}[n]
        elif not shape.startswith(("chi_", "pon_")):
            assert ready
        if shape in ("honitsu", "chinitsu"):
            assert len({face // 9 for face in faces if face < 27}) == 1
            assert sum(face >= 27 for face in faces) == (3 if shape == "honitsu" else 0)
        if shape == "chiitoitsu":
            assert (counts == 2).sum() == 6
        if shape == "suuankou_tanki":
            assert (counts == 3).sum() == 4


def test_shape_is_per_table_reproducible_and_not_available_in_benchmarks():
    seats = set()
    shapes = set()
    for seed in range(80):
        start = YakuStart()
        t = Table((), seed, 169, wall_transform=start)
        wall = t._state.game.mahjong_tiles
        assert sorted(wall) == list(range(136))
        idx = 1 + 13 * start.seat
        hand = wall[idx : idx + 13]
        assert sorted(hand) == sorted(t.board.players[start.seat].hand[:13])
        if start.shape == "kokushi_13":
            assert sorted(hand // 4) == list(ORPHANS)
        copy = YakuStart()
        other = Table((), seed, 169, wall_transform=copy)
        assert (copy.seat, copy.shape) == (start.seat, start.shape)
        assert np.array_equal(other._state.game.mahjong_tiles, wall)
        seats.add(start.seat)
        shapes.add(start.shape)
    assert seats == set(range(4)) and shapes == set(SHAPES)
    with pytest.raises(ValueError, match="normal starts"):
        play(None, [1], reference=object(), start="yaku")


def test_actual_abort_has_no_score_transfer_and_keeps_dealer_and_deposits():
    t = opening(21100, 13)
    start = YakuStart()
    start.seat, start.shape = 0, "kokushi_13"
    counts = Counter()
    start.log_choice(counts, t.observation, t.choices[1])
    t.board.reach_stick = 2
    t.play(1)
    start.log_result(counts, t.result)
    assert t.result["delta"] == [0] * 4
    assert t.board.oya == 0 and t.board.combo == 1 and t.board.reach_stick == 2
    assert counts == Counter(
        {
            "scenario.kokushi_13.rounds": 1,
            "scenario.kokushi_13.yao9.offers": 1,
            "scenario.kokushi_13.yao9.takes": 1,
        }
    )


def test_focus_counter_tracks_the_seeded_pair_not_later_calls():
    from .test_open_yaku import pon_offer

    start = YakuStart()
    start.seat, start.shape, start.focus = 1, "pon_dragon", (31, 31)
    counts = Counter()
    dragon, other = pon_offer(31), pon_offer(3)
    start.log_choice(counts, dragon.observation, dragon.choices[0])
    start.log_choice(counts, dragon.observation, dragon.choices[1])
    start.log_choice(counts, dragon.observation, dragon.choices[1], learner=False)
    start.log_choice(counts, other.observation, other.choices[1])
    assert counts["scenario.pon_dragon.pon.offers"] == 4
    assert counts["scenario.pon_dragon.pon.focus_offers"] == 2
    assert counts["scenario.pon_dragon.pon.focus_takes"] == 1
