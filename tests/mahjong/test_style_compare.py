"""These diagnostics cannot use an opponent's unrevealed hand as a feature."""

import numpy as np
import pytest

from experiments.mahjong_style_compare import (
    NAMES,
    evaluate,
    public_totals,
    summaries,
    task_data,
)
from experiments.mahjong_style_events import Opportunities
from experiments.mahjong_style_targets import INDEX, TASKS
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.player_history import PublicResult

from .test_player_history import start


def test_first_tenpai_features_do_not_reveal_declaration_or_tile():
    audit = Opportunities()
    for declared in (True, False):
        b = start()
        b.wall = 4
        b.scores[0] = 10
        b.observe(
            PublicMove(0, "riichi" if declared else "discard", (4 if declared else 80,))
        )
        audit.first_ready(b, 0, 9, declared)
    yes, no = audit.rows["declare"]
    assert yes[1] and not no[1] and yes[2:] == no[2:]
    for wall, score, called in ((3, 10, 0), (4, 9, 0), (4, 10, 1)):
        b = start()
        b.wall, b.scores[0], b.open[0] = wall, score, called
        audit.first_ready(b, 0, 5, False)
    assert len(audit.rows["declare"]) == 2
    assert audit.first[0] == 33


def test_means_only_count_wins_and_first_tenpais():
    counts = np.zeros((3, 2, len(TASKS)))
    counts[:, 1, :] = 10
    counts[:, 0, INDEX["win"]] = [0, 2, 1]
    counts[:, 0, INDEX["ever_ready"]] = [3, 4, 0]
    d = {"means": np.array([[0, 27], [8000, 42], [1000, 0]]), "counts": counts}
    ix, points, n, _ = task_data(d, "points")
    assert ix.tolist() == [1, 2] and (points / n).tolist() == [4000, 1000]
    ix, turns, n, _ = task_data(d, "first")
    assert ix.tolist() == [0, 1] and (turns / n).tolist() == [9, 10.5]
    d["means"][0, 0] = 1000
    with pytest.raises(ValueError, match="exposure"):
        task_data(d, "points")


def test_public_profiles_preserve_cold_start_and_reset_turn_counts():
    hands = []
    for n in (2, 4):
        b = start()
        for i in range(n - 1):
            b.observe(PublicMove(0, "discard", (i * 4,)))
        b.observe(PublicMove(0, "riichi", (92,)))
        hands.append(b.finish(0, PublicResult(win=True, points=8000, yaku=(7,))))
    x = {
        "actions": np.concatenate([h.actions for h in hands]),
        "result": np.stack([h.result for h in hands]),
        "sizes": np.array([2, 4]),
        "lengths": np.array([0, 2]),
    }
    t = public_totals(x)
    assert not t[0].any()
    assert t[1, NAMES.index("first")].tolist() == [6, 2]
    assert t[1, NAMES.index("points")].tolist() == [16000, 2]
    assert t[1, NAMES.index("yaku_7_pinfu")].tolist() == [2, 2]
    assert not summaries(t, t)[1][0].any()
    assert not public_totals({**x, "lengths": [0], "result": []}).any()


def test_rmse_groups_repeated_opportunities_per_person():
    y = np.array([2000, 6000, 6000])
    n = np.array([1, 3, 1])
    scores = evaluate(y, n, np.array([0, 0, 1]), {"base": np.full(3, 4000)}, True)
    assert scores["base"]["player_rmse"] == 2000
