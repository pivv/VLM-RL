"""WI exercises must be played and settled by the ordinary four-seat engine."""

from collections import Counter

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as train
from experiments import mahjong_recipe as recipe
from experiments import mahjong_yaku_drills as yd
from experiments.mahjong_curriculum import WH_SCHEDULE
from experiments.mahjong_lq import plan
from vlm_rl.envs.mahjong import yaku_distance as y
from vlm_rl.envs.mahjong.constants import YAKUS

from .test_t_inputs import policy


def settle(table, action):
    seat = table.turn
    table.play(action)
    while table.phase == "play":
        assert table.choices[0].kind == "pass"
        table.play(0)
    assert table.result["wins"][0]["seat"] == seat
    return table.result["wins"][0]


def test_coverage_budget_and_reproducible_ordinal():
    config = train.training_config(
        train.parse_args(
            recipe.command("public_players_forecast_critic", "train", experiment="WI")[
                4:
            ]
        )[1]
    )
    assert recipe.planned_budget(config, 388, 0) == (1024, 9120)
    assert plan("WI")["practice_rounds"] == 9120
    assert plan("WH")["practice_rounds"] == 8320
    assert set(yd.RANKED) == set(range(YAKUS.index("dora"))) - {17, 36}
    n = WH_SCHEDULE.count("yaku") * config["yaku_extra"]
    tasks = Counter(yd.target(i, config["seed"]) for i in range(n))
    assert set(tasks) == {(k, e) for k in yd.CATALOGUE for e in (False, True)}
    assert min(tasks.values()) == 7


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
@pytest.mark.parametrize("k", yd.CATALOGUE)
def test_all_real_offers_and_multipliers(k, rules):
    t, pair, phase = yd.exercise(782 + k, 169, k, rules=rules)
    assert sorted(t._state.game.mahjong_tiles) == list(range(136))
    if k == yd.NAGASHI:
        assert phase == "river"
        seat = t.turn
        t.play(pair[0])
        while t.phase == "play":
            assert t.choices[0].kind == "pass"
            t.play(0)
        assert seat in t.result["nagashi"]
        return
    assert phase == "win"
    win = settle(t, pair[1])
    if k == yd.STACK:
        assert win["yakuman"] == 2 and set(dict(win["yaku"])) == {42, 50}
    elif k == yd.COUNTED:
        assert win["han"] >= 13 and win["yakuman"] == 0
    else:
        assert k in dict(win["yaku"])
        if k in (41, 46, 48, 49):
            multiple = 1 + int(rules == "majsoul")
            assert win["yakuman"] == multiple
            assert win["hand_points"] == 48000 * multiple
        if k == 27:
            assert t.board.num_kan == 3 and dict(win["yaku"])[27] == 2
        if k == 51:
            assert t.board.num_kan == 4 and win["yakuman"] == (
                3 if rules == "majsoul" else 2
            )


@pytest.mark.parametrize("k", [4, 27, 51])
def test_last_kan_is_a_choice_from_a_real_prefix(k):
    t, (a, b), phase = yd.exercise(2000, 169, k, True)
    assert phase == "kan" and t.board.num_kan == {4: 0, 27: 2, 51: 3}[k]
    assert [t.choices[i].kind for i in (a, b)] == ["pass", "ankan"]
    assert t.observation.win is None


def test_single_vs_stacked_hand_shows_actual_width_and_price():
    p = policy("WI")
    t, pair, phase = yd.exercise(2000, 169, yd.STACK, True)
    assert (
        phase == "width" and t.round == 7 and t.scores() == [70000, 15000, 11000, 4000]
    )
    o = p.encode(t.observation)
    for i, n, han, points, types in zip(
        pair, [2, 1], [13, 26], [480, 960], [[39], [39, 41]], strict=True
    ):
        rows = o.outcomes[o.outcomes[:, y.PARENT] == i + 1]
        assert set(rows[:, y.MODE]) == {y.RON, y.TSUMO}
        assert set(rows[:, y.HAN]) == {han} and set(rows[:, y.POINTS]) == {points}
        assert set(rows[:, y.RON_WIDTH]) == {n}
        for row in rows:
            assert np.flatnonzero(row[y.TYPES : y.WIDTH]).tolist() == types
    with torch.no_grad():
        logits, v, q = p(p._inputs([o]), action_values=True)
    assert (
        torch.isfinite(logits[0, list(pair)]).all()
        and torch.isfinite(q).all()
        and torch.isfinite(v).all()
    )


def test_focus_and_prism_exclude_simulated_labels():
    p = policy("WI")
    n = next(i for i in range(112) if yd.target(i, 1222) == (27, True))
    labels = {}
    with torch.inference_mode():
        paths, stats = train.play(
            p,
            [2164],
            game_type=169,
            start="yaku",
            single_round=True,
            focus_only=True,
            round_rewards=True,
            supervision=labels,
            branches_per_match=1,
            branch_repeats=2,
            paired_walls=True,
            prism_selection=True,
            drill_block=2164,
            coverage=(2164, n, 1222),
        )
    assert (
        len(paths) == 1 and stats["practice_rounds"] == 1 and stats["branch_pairs"] == 1
    )
    assert stats["scenario.catalogue_sankantsu_kan.offers"] == 1
    assert set(labels) == {("branch", id(paths[0].steps[0].obs))}


def test_actual_win_rows_keep_multiplier_separate_from_pass_and_ordinary_han():
    p = policy("WI")
    for k, rules, han, amount in (
        (37, "tenhou", 13, 480),
        (38, "tenhou", 13, 320),
        (48, "tenhou", 13, 480),
        (48, "majsoul", 26, 960),
        (yd.STACK, "tenhou", 26, 960),
        (51, "majsoul", 39, 1440),
    ):
        t, (_, action), _ = yd.exercise(188, 169, k, rules=rules)
        o = p.encode(t.observation)
        (row,) = o.outcomes[o.outcomes[:, y.PARENT] == action + 1]
        assert (row[y.HAN], row[y.POINTS]) == (han, amount)
        assert not o.rank_quotes[0].any()
        assert o.rank_quotes[action].any()
        win = settle(t, action)
        assert win["han"] is None and win["yakuman"] * 13 == han
        assert win["hand_points"] == 100 * amount


def test_action_routes_exclude_reach_aliases_and_only_compare_same_shanten():
    from experiments import mahjong_action_routes as probe

    p = policy("WI")
    t, (wide, narrow), _ = yd.yakuman_choice(1000913000)
    obs = p.encode(t.observation)
    assert t.turn == 3 and t.round == 7 and t.scores()[0] - t.scores()[3] == 45000
    ids, shanten, _ = probe.discard_distances(obs)
    assert {wide, narrow}.issubset(ids)
    assert set(shanten[np.isin(ids, [wide, narrow])]) == {0}
    for i in ids:
        assert t.choices[i].kind == "discard" and obs.choices[i, 0] == 1
    for i, points in ((wide, {48, 78}), (narrow, {480})):
        matches = obs.outcomes[obs.outcomes[:, y.PARENT] == i + 1]
        assert set(matches[:, y.POINTS]) == points
    obs, pair = probe.candidates(p, 1000913000, "chiitoitsu")
    ids, s, d = probe.discard_distances(obs)
    assert [
        d[ids.tolist().index(i), probe.GOALS.index("chiitoitsu")] for i in pair
    ] == [0, 1]
    a, b, goal = probe.comparisons(obs)
    assert len(a) > 0
    left, right = np.searchsorted(ids, a), np.searchsorted(ids, b)
    assert np.all(s[left] == s[right]) and np.all(s[left] > 0)
    assert np.all(d[left, goal] + 1 == d[right, goal])


@pytest.mark.parametrize(
    "goal,yaku,copies", [("tanyao_equal", "tanyao", 4), ("honitsu_equal", "honitsu", 3)]
)
def test_target_yaku_when_both_options_keep_wait_width(goal, yaku, copies):
    from experiments.mahjong_action_routes import matched_wait

    p = policy("WH")
    for seed in range(1000913000, 1000913006):
        t, pair = matched_wait(seed, goal)
        o = p.encode(t.observation)
        for j, i in enumerate(pair):
            rows = o.outcomes[o.outcomes[:, y.PARENT] == i + 1]
            assert set(rows[:, y.MODE]) == {y.RON, y.TSUMO}
            assert set(rows[:, y.TYPES + YAKUS.index(yaku)]) == {1 - j}
            assert set(rows[:, y.RON_WIDTH]) == {1}
            assert set(rows[:, y.RON_WIDTH + 1]) == {copies}
            assert set(rows[:, y.SHANTEN]) == {0}


def test_hand_observer_probe_preserves_inputs_and_removes_hook():
    from experiments.mahjong_action_routes import quote_sensitivity

    p = policy("WI").eval()
    t, _, _ = yd.yakuman_choice(1000913000)
    with torch.inference_mode():
        before = p.action_logits([t.observation])
        result = quote_sensitivity(p, cases=2)
        assert result["verified_quote_rows"] == 4 and result["normalized_points"] == 6
        assert np.isfinite(list(result["mean"].values())).all()
        assert not p.hand_observer.actions.outcomes._forward_pre_hooks
        assert torch.equal(p.action_logits([t.observation]), before)
