from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import mahjong_deal_in_probe as probe
from experiments.mahjong_learning import opening, opening_discard
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as opp

from .test_t_inputs import policy


def test_comparison_is_within_one_rival_and_excludes_known_safety():
    # Legal ron, predicted hazard, public safety flag.
    rows = np.array([[1, 0.03, 0], [0, 0.04, 0], [0, 0, 1]])
    all_safe = np.array([[0, 0.01, 0], [0, 0, 1]])
    assert probe.within([rows, all_safe], False) == {
        "decisions_with_both": 1,
        "mean_auc": 0.5,
    }
    assert probe.within([rows, all_safe], True)["mean_auc"] == 0
    assert probe.within([all_safe], True)["mean_auc"] is None


def test_same_colour_duplicate_uses_shared_label_red_five_stays_separate():
    o = SimpleNamespace(
        choices=np.array([[1, 0, 1], [1, 0, 2], [1, 0, 3], [1, 1, 3]]),
        tokens=np.array([[1, 5], [1, 5], [1, 39]]),
    )
    poses, chosen = probe.slots(o, 1)
    assert chosen == 5 and poses.tolist() == [0, 2]


def test_replayed_targets_do_not_become_predictions_or_duplicate_win_credit():
    model = policy("WH").requires_grad_(False)
    table = opening(2026, "one_away")
    obs = opening_discard(table)[0]
    o = model.encode(obs)
    y = opp.discard_targets(table.board, obs, points=True)
    t = hf.Target(
        (0, *([-1] * (hf.YAKU.stop - 1))),
        hf.NEVER,
        0,
        (0,) * 34,
        (34,) * 3,
        (5,) * 3,
        deal_in=(1, 1, 0),
    )
    step = SimpleNamespace(obs=o, action=0)
    cases, stages = probe.collect(
        [SimpleNamespace(steps=[step])], {id(o): y, ("forecast", id(o)): t}
    )
    comparisons = defaultdict(list)
    immediate, future = probe.read(model, cases, stages, comparisons=comparisons)
    result = probe.report(immediate, future)
    assert result["immediate"]["picked"]["candidates"] == 3
    assert result["future"]["first"]["han"]["n"] == 0
    assert result["future"]["first"]["vs_rival"]["positive"] == 2
    assert result["future"]["first"]["any_sum_proxy"]["positive"] == 1
    assert result["future"]["first"]["single"] == 0
    assert comparisons
    _, other = probe.read(model, [(o, 0, t._replace(deal_in=(0, 0, 0)), y)], stages)
    np.testing.assert_allclose(future[0][2], other[0][2])
    assert result["future"]["first"]["vs_rival"]["predicted"] == pytest.approx(
        np.mean(other[0][2])
    )
