import numpy as np
import pytest

from experiments.mahjong_wait_timeline import Timeline, hits


def test_stages_follow_opponent_discards_including_forced_turns():
    time = Timeline(0)
    for turn, (waits, stage) in enumerate(
        [
            ((), "noten"),
            ((3, 6), "first"),
            ((3, 6), "held"),
            ((3,), "changed"),
            ((), "noten"),
            ((3,), "regained"),
        ]
    ):
        time.advance(1, 2, turn, waits)
        time.advance(1, 2, turn, waits)
        assert time.latest[1, 2][-1] == stage
    time.advance(2, 2, 0, (3,))
    assert time.latest[2, 2][-1] == "first"
    with pytest.raises(ValueError, match="missing discard"):
        time.advance(2, 2, 2, (3,))


def test_paired_views_do_not_cross_observers_waits_or_declarations():
    time = Timeline(0)
    time.samples = [
        ((0, 0, 1, 3), "first", 3, (3,), ()),
        ((0, 2, 1, 3), "held", 4, (3,), ()),
        ((0, 0, 1, 3), "held", 5, (3,), ()),
        ((0, 0, 1, 3), "held", 6, (3,), ()),
        ((0, 0, 1, 7), "changed", 7, (4,), ()),
        ((1, 0, 1, 3), "first", 3, (3,), ()),
    ]
    labels = np.zeros((6, 35))
    labels[:, 0] = 1
    labels[np.arange(6), [4, 4, 4, 4, 5, 4]] = 1
    groups = time.groups(labels, [True, True, True, False, False, True])
    assert groups["unannounced_paired_first"] == [0]
    assert groups["unannounced_paired_last"] == [2]
    assert "riichi_paired_last" not in groups
    assert groups["riichi_changed"] == [4]


def test_safety_filter_preserves_structural_wait_truth():
    waits = np.array([[True, False], [False, True]])
    estimates = np.array([[0.9, 0.1], [0.9, 0.1]])
    safe = np.array([[True, False], [False, False]])
    result = hits(waits, estimates, safe)
    assert result["raw_top1"] == 1
    assert result["safe_filtered_top1"] == 0
    assert result["raw_top5"] == 2
