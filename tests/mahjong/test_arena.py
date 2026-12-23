from types import SimpleNamespace

import pytest

from experiments.mahjong_arena import Summary, simulate
from experiments.mahjong_external import (
    ArenaTable,
    local_key,
    mortal_key,
    pai,
    prism_events,
)
from vlm_rl.envs.mahjong.env import Choice


def test_mjai_never_leaks_a_hidden_hand_or_draw():
    t = ArenaTable((), 28, 169)
    for _ in range(12):
        for seat in range(4):
            opening, *history = t.private_events(seat)
            for i, hand in enumerate(opening["tehais"]):
                assert len(hand) == 13
                assert (hand == ["?"] * 13) == (seat != i)
            draws = [event for event in history if event["type"] == "tsumo"]
            assert draws and all(
                (e["pai"] != "?") == (e["actor"] == seat) for e in draws
            )
        t.play(0)


def test_mjai_preserves_red_from_hand_and_tsumogiri():
    assert pai(16) == "5mr" and pai(52) == "5pr" and pai(88) == "5sr"
    o = SimpleNamespace(hand=(16, 17, 18), drawn=True)
    for t in o.hand:
        event = {"type": "dahai", "pai": pai(t), "tsumogiri": t == 18}
        assert local_key(o, Choice("discard", (t,))) == mortal_key(event)
    assert local_key(o, Choice("pon", (16, 18, 19))) == "pon/1"
    assert (
        local_key(SimpleNamespace(hand=(17, 18)), Choice("pon", (16, 17, 18)))
        == "pon/0"
    )
    assert (
        mortal_key({"type": "chi", "consumed": ["5mr", "6m"], "pai": "4m"}) == "chi/3/1"
    )


def test_prism_does_not_read_an_open_kan_marker_too_early():
    rows = [
        {"type": "kakan", "actor": 1},
        {"type": "dora", "dora_marker": "2p"},
        {"type": "tsumo", "actor": 1, "pai": "N"},
    ]
    assert list(prism_events(rows)) == [rows[0], rows[2]]
    rows.append({"type": "dahai", "actor": 1, "pai": "N"})
    assert list(prism_events(rows)) == rows
    rows[0]["type"] = "ankan"
    assert list(prism_events(rows[:2])) == rows[:2]


def test_single_no_red_replay_and_rank():
    def discard_first(t, *_):
        assert not t.board.akadoras
        return 0, []

    record = simulate((), 29, 0, None, discard_first, single=True)
    game = record["match"]
    assert len(game["rounds"]) == 1
    assert game["points"][0] == (game["scores"][0] - 25000) / 1000
    assert simulate((), 29, 0, record, None, single=True) == record
    record["match"]["scores"][0] += 100
    with pytest.raises(ValueError, match="replay mismatch"):
        simulate((), 29, 0, record, None, single=True)


def test_rank_stats_only_count_the_focal_seat_and_single_deal_in():
    s = Summary()
    hand = {"wins": [{"seat": 1, "from": 0}, {"seat": 2, "from": 0}]}
    for seat in (0, 1):
        s.add(
            {
                "focal": seat,
                "ranks": [4, 1, 2, 3],
                "points": [-55.4, 40.2, 12, 3.2],
                "rounds": [hand],
            }
        )
    out = s.report()
    assert out["avg_rank"] == 2.5 and out["rank_se"] == 1.5
    assert out["dan"] == -22.5 and out["points"] == -7600
    assert out["ranks"] == [1, 0, 0, 1]
    assert out["agari"] == out["deal_in"] == 1
    assert "dan" not in s.report(single=True)
