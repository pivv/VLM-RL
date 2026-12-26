"""W's dedicated decisions are ordinary engine offers at the PPO boundary."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_curriculum import training_stage
from experiments.mahjong_decision_drills import decision_table
from vlm_rl.envs.mahjong import placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import table_facts
from vlm_rl.envs.mahjong.hands import ORPHANS, waits
from vlm_rl.envs.mahjong.policy import encode


def schedule(extra):
    return [
        training_stage(
            i, 128, "v3", endgame=True, decision_drills=True, situational_drills=extra
        )
        for i in range(1, 129)
    ]


def test_w_and_control_keep_normal_games_and_the_initial_phase():
    base, extra = schedule(False), schedule(True)
    assert base[:18] == extra[:18]
    assert [s == "normal" for s in base] == [s == "normal" for s in extra]
    assert extra[-48:] == ["normal"] * 48
    assert Counter(extra) - Counter(base) == {
        "kokushi_drill": 2,
        "yao9_drill": 2,
        "extension_drill": 2,
        "dora_drill": 2,
        "tsumo_drill": 2,
    }
    assert Counter(base) - Counter(extra) == {
        "mixed": 4,
        "endgame": 2,
        "pressure_drill": 2,
        "defense": 2,
    }
    assert extra.index("yao9_drill") > max(
        i for i, s in enumerate(extra) if s == "kokushi_drill"
    )
    for experiment in ("W", "W0", "S"):
        cmd = mahjong_recipe.command(
            "public_players_forecast_critic", "train", experiment=experiment
        )
        config = mahjong_ppo.training_config(mahjong_ppo.parse_args(cmd[4:])[1])
        if experiment == "S":
            assert "situational_drills" not in config
            continue
        old = config.copy()
        assert old.pop("situational_drills")
        assert mahjong_ppo.compatible_resume(old, config, completed=18)
        assert not mahjong_ppo.compatible_resume(old, config, completed=19)
        assert not mahjong_ppo.compatible_resume(
            old, config | {"lr": 0.002}, completed=8
        )


def test_all_scheduled_decisions_retain_the_wall_and_two_unmasked_actions():
    for i, (old, new) in enumerate(zip(schedule(False), schedule(True), strict=True)):
        if old == new:
            continue
        block = 1222 + i * 8
        for seed in range(block, block + 8):
            t, _, pair = decision_table(seed, 169, new, block)
            assert t.turn == 0 and t._state.game.wall_transform is None
            assert sorted(t._state.game.mahjong_tiles) == list(range(136))
            assert len(set(pair)) == 2
            choices = encode(t.observation).choices
            for j in pair:
                assert choices[j, 0]
                deepcopy(t).play(j)


def test_keep_wait_then_choose_whether_to_abort_no_forced_policy_action():
    seen = set()
    for case in range(8):
        t, _, pair = decision_table(100 + case, 169, "kokushi_drill", 100)
        assert [t.choices[j].kind for j in pair] == ["discard", "discard"]
        for j in pair:
            after = [
                tile // 4
                for tile in t.observation.hand
                if tile not in t.choices[j].tiles
            ]
            assert len(waits(np.bincount(after, minlength=34))) == (
                (1 if case % 2 else 13) if j == pair[0] else 0
            )
        t, name, pair = decision_table(100 + case, 169, "yao9_drill", 100)
        assert [t.choices[j].kind for j in pair] == ["pass", "yao9"]
        kinds = len({x // 4 for x in t.observation.hand}.intersection(ORPHANS))
        seen.add(kinds)
        assert name.startswith(f"yao9_{kinds}")
        if kinds == 13:
            rows = encode(
                t.observation, action_tokens=True, yaku_features=True
            ).outcomes
            quotes = rows[rows[:, yd.MODE] == yd.TSUMO]
            assert len(quotes) == 13
            assert np.all(quotes[:, yd.PARENT] == 1)
            assert np.all(quotes[:, yd.POINTS] == 480)
            assert np.all(quotes[:, yd.HAN] == 13)
            assert not rows[rows[:, yd.MODE] == yd.ABORT, yd.POINTS].any()
        abort = deepcopy(t)
        abort.play(1)
        assert abort.result["draw"] == "yao9" and not any(abort.result["delta"])
        assert abort.board.combo == 1 and abort.board.current_round == 4
        t.play(0)
        assert t.turn == 0 and t.choices[0].kind == "discard"
    assert seen == set(range(9, 14))


@pytest.mark.parametrize("case", range(8))
def test_extension_and_dealer_repeat_by_real_settlement(case):
    t, _, pair = decision_table(160 + case, 169, "extension_drill", 160)
    o = t.observation
    assert [c.kind for c in t.choices] == ["pass", "ron"]
    assert o.round_index == (8 if case >= 4 else 7)
    assert o.dealer == (0 if case >= 4 else 3)
    assert o.honba == case & 2
    assert o.win.ends == bool(case & 1)
    assert placement.quotes(o)[1, placement.ENDS] == bool(case & 1)
    t.play(pair[1])
    while t.phase == "play":
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.scores()[0] == (30000 if case & 1 else 29900)
    assert (t.phase == "end") == bool(case & 1)
    if t.phase == "round":
        assert t.result["next_round"] == 8
        assert t.result["next_honba"] == (o.honba + 1 if case >= 4 else 0)
        t.deal()
        assert t.dealer == 0 and t.round == 8


@pytest.mark.parametrize("case", [0, 2, 4, 6])
def test_visible_dora_meld_pair_changes_indicator_not_concealed_hand_or_draws(case):
    t, _, p = decision_table(80 + case, 169, "dora_drill", 80)
    other, _, q = decision_table(81 + case, 169, "dora_drill", 80)
    a, b = t.observation, other.observation
    assert a.hand == b.hand and a.seats == b.seats and a.history == b.history
    assert a.choices == b.choices and p == q
    assert a.indicators[0] != b.indicators[0] and a.indicators[1:] == b.indicators[1:]
    assert a.seats[2].called == (True,)
    kind, source, _, tiles = a.seats[3].melds[0]
    assert source == 2 and kind == ("daiminkan" if case & 2 else "pon")
    assert len(a.indicators) == (2 if case & 2 else 1)
    assert table_facts(a)[-1] == 0 and table_facts(b)[-1] * 8 == len(tiles)
    assert t.scores()[3] == (36000 if case < 4 else 18000)
    np.testing.assert_array_equal(
        t._state.game.mahjong_tiles[1:-1], other._state.game.mahjong_tiles[1:-1]
    )
    assert all(
        len(p.hand) == len(r.hand) and p.hand == r.hand
        for p, r in zip(t.board.players, other.board.players, strict=True)
    )
