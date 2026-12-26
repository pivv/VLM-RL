"""The circumstances of a push are diagnostic labels only."""

import numpy as np

from experiments.mahjong_style_slices import contrast, standing_value
from vlm_rl.envs.mahjong.player_history import PublicRound


def test_mangan_before_drawing_uses_basic_points_and_own_river():
    # Six pairs and one 9s. Two extra dora reach four han and stay below mangan.
    hand = [4 * face + i for face in (0, 1, 12, 14, 24, 25) for i in range(2)] + [
        26 * 4
    ]

    def situation(indicators):
        return PublicRound(0, 0, 0, 0, [250] * 4, indicators)

    assert standing_value(situation([8 * 4]), 0, hand, []) == 1
    # Add one more dora on the single nine. The seven pairs hand is now five han.
    table = situation([8 * 4, 25 * 4 + 2])
    assert standing_value(table, 0, hand, []) == 2
    table.river[0].add(26)
    assert standing_value(table, 0, hand, []) == 1


def test_cluster_contrast_is_paired_on_people():
    result = contrast(
        np.array([1.0, 0.0, 2.0, 1.0]),
        np.array([True, False] * 2),
        np.array([7, 7, 8, 8]),
    )
    assert result["extra_ci_three_tests"] == [1.0, 1.0]
