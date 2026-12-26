"""Retrospective WG reviews on real action offers and settlement events."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments.mahjong_curriculum import endgame_table
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_rare import FAMILY, HAND_YAKU, RareReview, contrast, routes
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong import yaku_distance as yd

from .test_riichi_kan import deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wg():
    return policy("WG")


def test_abort_is_not_lost_in_the_ten_percent_filter(wg):
    t, _, pair = decision_table(64, 169, "yao9_drill", 64)
    o = wg.encode(t.observation)
    for played in pair:
        review = RareReview(64, 2)
        review.observe(t, o, played, None)
        counts = Counter()
        (root,) = review.extra(set(), counts)
        assert root.kind == "rare_yao9" and root.actions == (played, 1 - played)
        assert counts["rare.group.exception"] == 1
        assert not review.extra({id(o)}, counts)


@pytest.mark.parametrize(
    "scenario,flat", [("far", True), ("jump", False), ("protect", True)]
)
def test_only_final_settlements_use_the_exact_rank(wg, scenario, flat):
    t, _ = endgame_table(3, 169, False, 0, scenario=scenario)
    o = wg.encode(t.observation)
    review = RareReview(3, 2)
    standard = cf.Selector(3, 2, prism=True)
    standard.observe(t, o, 1)
    review.observe(t, o, 1, None)
    t.play(1)
    assert t.phase == "end"
    counts = Counter()
    review.settle(t, [0] * 4, wg.rank_utility, counts)
    assert not review.extra({r.obs_id for r in standard.finals}, counts)
    assert len(standard.finals) == 1
    assert bool(counts["rare.candidates.terminal_flat_ron"]) == flat
    assert not counts["rare.candidates.flat_ron"]


@pytest.mark.parametrize("delta,expected", [(0, 1), (-750, 1), (751, 0)])
def test_extended_south_four_uses_expected_utility(wg, delta, expected):
    t, _ = endgame_table(3, 169, False, 0, extension=0)
    o = wg.encode(t.observation)
    review = RareReview(3, 2)
    review.observe(t, o, 1, None)
    t.play(1)
    assert t.phase == "round"
    review.settle(t, [delta, 0, 0, 0], wg.rank_utility, Counter())
    assert review.seen["flat_ron"] == expected
    assert not review.seen["terminal_flat_ron"]


@pytest.mark.parametrize("winners", [(1, 2), (1,), ()])
def test_only_confirmed_double_ron_marks_the_source(wg, winners):
    # All three opponents have a legal ron. Some can decline.
    others = []
    for start in (0, 6, 12):
        others.extend([f for f in range(start, start + 6) for _ in range(2)] + [31])
    east = [0, 2, 3, 5, 6, 7, 9, 11, 13, 15, 17, 21, 23]
    t = deal(east, [31], others)
    while t.choices[0].kind == "pass":
        t.play(0)
    review = RareReview(10, 2)
    source = wg.encode(t.observation)
    played = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] // 4 == 31
    )
    review.observe(t, source, played, opponents.discard_targets(t.board, t.observation))
    t.play(played)
    obs = []
    for seat in (1, 2, 3):
        assert t.turn == seat and t.choices[1].kind == "ron"
        o = wg.encode(t.observation)
        obs.append(o)
        action = int(seat in winners)
        review.observe(t, o, action, None)
        t.play(action)
    if not winners:
        # No claim was accepted. Finish with an unrelated draw.
        t.result = {"wins": []}
    review.settle(t, [1000] * 4, wg.rank_utility, Counter())
    double = len(winners) == 2
    assert review.seen["double_ron"] == 2 * double
    assert review.seen["double_deal_in"] == int(double)
    assert not review.pending and review.source is None
    if double:
        source_root = review.pools["double_deal_in"][0][0]
        assert source_root.obs_id == id(source) and source_root.actions[0] == played
        assert source_root.actions[1] != played
        (root,) = review.extra({id(source)}, Counter())
        assert root.kind == "rare_double_ron" and root.actions == (1, 0)


def test_value_routes_and_bonus_have_real_alternatives(wg):
    t, _, pair = decision_table(64, 169, "kokushi_drill", 64)
    o = wg.encode(t.observation)
    assert contrast(t, o, pair[0])[0] == "yakuman"
    assert contrast(t, o, pair[1])[0] == "yakuman"
    t = deal([29] * 3 + [0, 2, 4, 6, 10, 11, 13, 17, 21, 24], [33])
    o = wg.encode(t.observation)
    thrown = next(i for i, c in enumerate(t.choices) if c.tiles[0] // 4 == 33)
    kind, alt = contrast(t, o, thrown)
    assert kind == "dora" and o.candidates[thrown, -1] > o.candidates[alt, -1]
    # The same board with only two public bonuses cannot qualify as dora-rich.
    o.candidates[:, -3:] = [0, 0, 2]
    o.candidates[alt, -3:] = [1, 0, 1]
    assert contrast(t, o, thrown) is None


def test_combinations_require_the_same_winning_tile_and_method():
    rows = np.zeros((3, yd.EXTENDED_END), dtype=np.int16)
    rows[:, yd.PARENT] = [1, 1, 2]
    rows[:, yd.MODE] = [yd.RON, yd.TSUMO, yd.UNKNOWN]
    rows[:, yd.WAIT] = [1, 2, 0]
    rows[:, yd.NAGASHI - 1] = 4
    rows[0, HAND_YAKU[0]] = 1
    rows[1, HAND_YAKU[1]] = 1
    o = SimpleNamespace(choices=[0, 1], outcomes=rows)
    assert routes(o)[0, 1] > 1
    rows[0, HAND_YAKU[1]] = 1
    assert routes(o)[0, 1] == 0
    rows[2, yd.WIDTH : yd.WIDTH + 6] = [1, 3, 2, 6, 1, 5]
    assert routes(o)[1].tolist() == [4, 1, 2, 1]


def test_many_consecutive_candidates_do_not_multiply_hand_weight():
    # The reservoir retains backup observations in case the main slot took one.
    counts = Counter()
    t = SimpleNamespace(result={"wins": []})
    review = RareReview(42, 2)
    for i in range(80):
        review.offer("dora", t, i, (0, 1))
    review.settle(t, [], [], counts)
    review.offer("dora", t, 80, (0, 1))
    review.offer("yao9", t, 81, (1, 0))
    (root,) = review.extra({81}, counts)
    assert root.kind == "rare_dora"
    assert counts["rare.candidates.dora"] == 81 and counts["rare.hands.dora"] == 2
    assert counts["rare.group.potential"] == 1
    assert len(review.pools["dora"][0]) == 5
    assert review.extra(set(), Counter())[0].kind == "rare_yao9"
    assert not review.extra(set(range(82)), Counter())
    assert FAMILY["flat_ron"] == "settlement"


def test_rare_slot_can_only_be_added_to_future_updates():
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WG")
    cfg = train.training_config(train.parse_args(cmd[4:])[1])
    old = cfg.copy()
    assert old.pop("rare_prism_from") == 25
    assert train.compatible_resume(old, cfg, completed=24)
    assert not train.compatible_resume(old, cfg, completed=25)


@pytest.mark.parametrize(
    "route,kind",
    [(0, "honitsu"), (1, "chinitsu"), (2, "combo"), (3, "combo"), (4, "combo")],
)
def test_one_rule_compares_either_direction_of_suit_and_call_routes(route, kind):
    # Pass, then two possible chi. Only the second chi has a good
    # continuation, even though one of its later discards loses the route.
    t = SimpleNamespace(
        choices=[SimpleNamespace(kind=x) for x in ("pass", "chi", "chi")]
    )
    rows = np.zeros((4, yd.EXTENDED_END), dtype=np.int16)
    rows[:, yd.PARENT] = [1, 2, 3, 3]
    rows[:, yd.NAGASHI - 1] = 5
    offset = yd.WIDTH + 2 * route
    rows[:, offset : offset + 2] = [[2, 3], [0, 0], [3, 3], [1, 3]]
    obs = SimpleNamespace(choices=np.array([[2], [3], [3]]), outcomes=rows)
    assert contrast(t, obs, 0) == (kind, 2)
    assert contrast(t, obs, 2) == (kind, 0)
    obs.choices[2, 0] = 0
    assert contrast(t, obs, 0) is None


def test_rare_progress_has_its_own_cost_and_coverage(tmp_path):
    import json

    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WG")
    cfg = train.training_config(train.parse_args(cmd[4:])[1])
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    base = {
        "kind": "self_play",
        "matches": 8,
        "start": "normal",
        "placement_source": "progress",
        "seconds": 15,
    }
    rows = [
        {**base, "iteration": 24, "normal_matches_seen": 32},
        {
            **base,
            "iteration": 30,
            "normal_matches_seen": 40,
            "rare.matches": 8,
            "rare.added": 4,
            "rare.skipped": 4,
            "rare.group.potential": 3,
            "rare.hands.dora": 6,
            "rare.candidates.dora": 40,
        },
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stage = recipe.progress(tmp_path)["stages"]["normal"]
    assert stage["rare.coverage"] == 0.5 and stage["rare.extra_rollouts"] == 16
    assert stage["rare.group.potential"] == 3
    assert stage["rare.hands.dora"] == 6 and stage["rare.candidates.dora"] == 40
