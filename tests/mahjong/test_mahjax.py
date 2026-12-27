from dataclasses import replace

import numpy as np

from experiments.mahjong_mahjax import (
    ABORT,
    CHI,
    KAN,
    PON,
    RIICHI,
    TSUMOGIRI,
    choose,
    meld,
    public_inputs,
    tile,
)
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.wu_table import Lane

from .test_riichi_kan import READY, added_kan, deal


def test_red_actions_and_meld_source():
    assert [tile(i) for i in (16, 52, 88, 89)] == [34, 35, 36, 22]
    assert meld("chi", (12, 16, 20), 16) == CHI + 2
    assert meld("chi", (12, 16, 20), 12) == CHI + 1
    assert meld("pon", (16, 17, 18), 17) == PON + 1
    assert meld("pon", (16, 17, 18), 16) == PON
    assert meld("daiminkan", (16, 17, 18, 19), 16) == KAN
    t = Table((), 0, 169)
    t.play(5)
    o = t.observation
    assert o.choices[1].kind == "chi"
    view = public_inputs(o, False)
    assert view["last_player"] == 3
    assert view["target"] == tile(o.history[-1].tiles[0])
    t.play(1)
    view = public_inputs(t.observation, False)
    assert view["target"] == -1 and view["last_draw"] == -1
    assert view["melds"][2, 0, 0] == 3
    assert view["tiles_seen"].sum() == len(t.observation.hand) + 4


def test_initial_view_is_relative_and_riichi_is_two_decisions():
    t = deal(READY, [33])
    t.observation = replace(t.observation, game_type=169)
    seen = []

    def infer(view):
        seen.append(view["action_history"][1, 0])
        scores = np.zeros(87)
        scores[RIICHI] = 10
        scores[TSUMOGIRI] = 9
        return scores

    a = choose(t, infer)
    assert t.choices[a].kind == "riichi" and t.choices[a].tiles == (
        t.observation.hand[-1],
    )
    assert seen == [-1, RIICHI]
    o = Table((), 321, 169).observation
    v = public_inputs(o, False)
    assert v["hand"].sum() == 14 and v["tiles_seen"].sum() == 15
    assert v["last_player"] == v["target"] == -1
    assert v["wall_remaining"] == 69 and v["round_limit"] == 7
    assert v["scores"].tolist() == [250] * 4


def test_native_draw_offer_matches_scalar_riichi_eligibility():
    t = deal([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 1, 2], [5])
    lane = Lane.from_table(t)
    scores = np.zeros(87)
    scores[ABORT] = 5
    for table in (t, lane):
        table.observation = replace(table.observation, game_type=169)
        assert table.choices[1].kind == "yao9"
        scores[RIICHI] = 10
        assert choose(table, lambda _: scores) == 0
        scores[RIICHI] = 0
        assert choose(table, lambda _: scores) == 1


def test_added_kan_replaces_pon():
    t = added_kan()
    t.play(1)
    o = replace(t.observation, game_type=169)
    view = public_inputs(o, False)
    actor = (0 - o.seat) % 4
    assert view["melds"][0, actor].tolist() == [39, -1, -1, -1]
    assert view["melds"][2, actor, 0] == 3
