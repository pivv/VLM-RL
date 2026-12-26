"""S curriculum decisions come from the table's legal actions, before learning."""

from collections import Counter
from copy import deepcopy
from random import Random

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_curriculum import training_stage
from experiments.mahjong_decision_drills import DRILLS, decision_table
from experiments.mahjong_parallel import infer
from experiments.mahjong_yaku_starts import starting_faces
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.policy import encode
from vlm_rl.envs.mahjong.safety import tile_safety

from .test_hand_forecast import model


def width(faces):
    return len(waits(np.bincount(faces, minlength=34)))


@pytest.mark.parametrize(
    ("shape", "k"), [("chuuren_9", 9), ("three_sided", 3), ("five_sided", 5)]
)
def test_augmented_waits(shape, k):
    for seed in range(34):
        assert width(starting_faces(Random(seed), shape)) == k


def test_entire_s_drill_schedule_is_legal_and_balanced():
    offers = Counter()
    for i in range(1, 129):
        start = training_stage(i, 128, "v3", endgame=True, decision_drills=True)
        if start not in DRILLS:
            continue
        block = 1222 + (i - 1) * 8
        hands = []
        for seed in range(block, block + 8):
            t, name, pair = decision_table(seed, 169, start, block)
            assert sorted(t._state.game.mahjong_tiles) == list(range(136))
            offers[name] += 1
            obs = t.observation
            assert len(set(pair)) == 2
            if start == "call_drill":
                x = open_yaku.targets(t.board, obs, encode(obs, hand_shape=True))[1]
                assert x.tolist() == [1, int("no_yaku" not in name)]
            elif start == "wait_drill":
                widths = [
                    width([x // 4 for x in obs.hand if x != t.choices[j].tiles[0]])
                    for j in pair
                ]
                assert widths == [
                    int(name[-1]),
                    int(name[-1]) if "riichi" in name else 1,
                ]
            else:
                hands.append(sorted(t // 4 for t in obs.hand))
                assert obs.seats[3].reached == name.startswith("reach")
                assert bool(tile_safety(obs)[:, 2].any()) == ("_safe_" in name)
            for j in pair:
                deepcopy(t).play(j)
        if hands:
            assert all(h == hands[0] for h in hands)
    assert sum(offers.values()) == 144
    assert Counter(offers.values()) == {12: 8, 6: 8}


def test_exercise_keeps_legal_comparison_when_policy_sampled_another_action():
    t, kind, pair = decision_table(1222, 169, "wait_drill", 1222)
    sel = cf.Selector(1222, 2)
    o = encode(t.observation, hand_shape=True)
    played = next(i for i in range(len(t.choices)) if i not in pair)
    sel.observe(t, o, played, drill=(kind, pair))
    for _ in range(30):
        sel.observe(t, o, played)
    assert len(sel.saved) == 2 and sel.saved[-1][1].actions == pair
    assert sel.saved[-1][1].kind == kind


def test_risk_diagnostic_does_not_change_policy_sampling():
    policy = model(
        "forecast_critic",
        tile_safety=True,
        separate_public=True,
        opponent_yaku=True,
        opponent_tiles=True,
        rank_forecast=True,
        rank_targets=True,
        tile_context=True,
    )
    t, _, _ = decision_table(1222, 169, "pressure_drill", 1222)
    o = policy.encode(t.observation)
    with torch.no_grad():
        a = infer(policy, [o], [0.5], True)[0]
        b = infer(policy, [o], [0.5], "risk")[0]
    assert a[:3] == b[:3]
    np.testing.assert_array_equal(a[-1], b[-1][0])
    assert b[-1][1].shape == (14,) and np.isfinite(b[-1][1]).all()
