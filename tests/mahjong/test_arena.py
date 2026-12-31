from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.mahjong_arena import Summary, count_lineup, simulate
from experiments.mahjong_external import (
    ArenaTable,
    local_key,
    miai_key,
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


def test_miai_reuses_only_same_seat_and_hand_and_converts_riichi():
    table = ArenaTable((), 28, 169)
    seat = table.turn
    engine = Mock()
    session = engine.new_mjai_session.return_value
    event = {"type": "reach_dahai", "pai": "5mr", "tsumogiri": True}
    session.feed.return_value = {
        "acted": True,
        "reply": {"type": "reach"},
        "top_k": [{"mjai": event}],
    }
    history = list(table.private_events(seat))
    for _ in range(2):
        assert miai_key(engine, table, seat, history) == "riichi/4/1/1"
    session.feed.assert_called_once_with([{"type": "start_game"}, *history])
    engine.new_mjai_session.assert_called_once_with(seat=seat, bot="B", top_k=1)
    session.feed.return_value = {"acted": False}
    extra = [{"type": "reach", "actor": seat}]
    assert miai_key(engine, table, seat, history + extra) == "pass"
    session.feed.assert_called_with(extra)
    other = (seat + 1) % 4
    second = Mock()
    second.feed.return_value = {"acted": False}
    engine.new_mjai_session.return_value = second
    miai_key(engine, table, other, list(table.private_events(other)))
    assert second.feed.call_args.args[0][1]["tehais"][seat] == ["?"] * 13
    table.deal()
    session.close.assert_called_once()
    second.close.assert_called_once()
    assert not table._mikiri


def test_miai_delayed_dora_keeps_the_same_draw_discard_only():
    table = SimpleNamespace(_mikiri={})
    engine = Mock()
    session = engine.new_mjai_session.return_value
    discard = {"type": "dahai", "pai": "7p", "tsumogiri": False}
    session.feed.side_effect = [
        {"acted": True, "top_k": [{"mjai": discard}]},
        {"acted": False},
        {"acted": False},
    ]
    history = [{"type": "tsumo", "actor": 2, "pai": "6p"}]
    assert miai_key(engine, table, 2, history, "C") == "discard/15/0/0"
    marker = {"type": "dora", "dora_marker": "9s"}
    history.append(marker)
    for _ in range(2):
        assert miai_key(engine, table, 2, history, "C") == "discard/15/0/0"
    session.feed.assert_called_with([marker])
    assert session.feed.call_count == 2
    history.append(discard | {"actor": 2})
    assert miai_key(engine, table, 2, history, "C") == "pass"
    session.feed.assert_called_with([history[-1]])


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
    assert out["net_score"] is None
    assert out["dan"] == -22.5 and out["points"] == -7600
    assert out["ranks"] == [1, 0, 0, 1]
    assert out["agari"] == out["deal_in"] == 1
    assert "dan" not in s.report(single=True)


def test_paired_reversal_counts_all_seats_and_preserves_seed():
    from experiments.mahjong_arena import pair_row, paired_summary

    g = {
        "seed": 33,
        "focal": 1,
        "rounds": [{"wall": "abc"}],
        "ranks": [2, 1, 3, 4],
        "points": [6, 40, -20, -26],
    }
    h = g | {"ranks": [2, 4, 1, 3], "points": [6, -40, 54, -20]}
    row = pair_row(g, h)
    result = paired_summary([row, row | {"seed": 35}])
    # Candidate takes first on table A, then seats 2,1,3 on table B.
    assert result["focal_seats"] == [0, 2, 0, 0]
    with pytest.raises(ValueError):
        paired_summary([row, row])
    assert result["candidate_mean_rank"] == 1.75
    assert result["opponent_mean_rank"] == 3.25
    assert result["rank_gap"] == -1.5
    assert result["candidate_first_rate"] == 0.5
    assert result["candidate_last_rate"] == 0.0
    assert result["bootstrap_95"]["rank_gap"] == [-1.5, -1.5]
    assert result["bootstrap_95"]["candidate_dan"] == [56.25, 56.25]
    assert result["bootstrap_95"]["candidate_focal_points"] == [40000, 40000]
    with pytest.raises(ValueError):
        pair_row(g, h | {"rounds": [{"wall": "different"}]})


def test_all_seats_weight_hand_rates_by_participation_and_count_double_ron_once():
    totals = {name: Summary() for name in ("web", "miai")}
    game = {
        "focal": 2,
        "ranks": [2, 3, 1, 4],
        "points": [5, -15, 35, -25],
        "scores": [26000, 25000, 30000, 19000],
        "rounds": [{"wins": [{"seat": 0, "from": 2}, {"seat": 1, "from": 2}]}],
    }
    count_lineup(totals, game, "web", "miai")
    reverse = game | {"rounds": [{"wins": []}, {"wins": [{"seat": 1}]}]}
    count_lineup(totals, reverse, "miai", "web")
    web = totals["web"].seat_rates()
    opponent = totals["miai"].seat_rates()
    assert web["rank_rates"] == [0.25] * 4
    assert web["net_score"] == web["dan"] == 0
    assert web["seats"] == opponent["seats"] == 4
    assert web["agari_rate"] == web["deal_in_rate"] == 1 / 7
    assert opponent["agari_rate"] == 2 / 5
    assert opponent["deal_in_rate"] == 0


def test_south_first_entry_and_riichi_deal_in_denominators():
    from experiments.mahjong_arena_stats import Behavior

    meter = Behavior()
    meter.declared.update([(1, 2), (2, 0)])

    def hand(stage, kind, src, scores):
        return {
            "round": stage,
            "scores": scores,
            "actions": [{"kind": kind}],
            "wins": []
            if src is None
            else [
                dict(
                    seat=1,
                    hand_points=2000,
                    han=1,
                    yaku=[],
                    payments=[2000] * 4,
                    **{"from": src},
                )
            ],
        }

    stats = meter.finish(
        {
            "rounds": [
                hand(5, "discard", None, [30000, 27000, 22000, 21000]),
                hand(6, "riichi", 2, [30000, 29000, 20000, 21000]),
                hand(6, "discard", 0, [28000, 31000, 20000, 21000]),
                hand(7, "discard", None, [28000, 31000, 20000, 21000]),
            ],
            "ranks": [2, 1, 4, 3],
        }
    )
    assert stats[2]["south3.3.last"] == 1 and stats[2]["south3.4.n"] == 0
    assert stats[2]["south4.4.n"] == stats[2]["south4.4.last"] == 1
    assert stats[1]["south4.1.stay"] == 1
    assert stats[2]["riichi.direct"] == 1 and stats[2]["riichi.later"] == 0
    assert stats[0]["riichi.later"] == 1 and stats[0]["riichi.direct"] == 0


@pytest.mark.parametrize("focal,n", [(0, 3), (1, 1)])
def test_arena_forecast_compares_rival_seats_only(focal, n):
    import numpy as np

    from experiments.mahjong_arena_stats import Behavior

    t = ArenaTable((), 1222, 169)
    assert t.turn == 0
    scores = SimpleNamespace(prob=np.full((3, 49), 0.5))
    meter = Behavior(focal, {0: scores})
    row = {"seat": 0, "deal": 0, "index": 0, "forced": False}
    meter.inspect(t, row)
    meter.inspect(t, row)
    stats = meter.seats[0]
    assert stats["forecast.tenpai.n"] == stats["forecast.ron.n"] == n
    assert stats["forecast.tenpai.pred"] == n * 0.5
    assert stats["forecast.ron.pred"] == n * 0.25
    assert stats["forecast.tenpai.brier"] == n * 0.25
