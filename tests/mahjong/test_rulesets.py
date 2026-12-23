"""Rule differences using physical draws, the web adapter and settlement events."""

import pytest

from play.mahjong.server import Tables
from vlm_rl.envs.mahjong import MahjongBoard, MahjongEnv, MahjongGame
from vlm_rl.envs.mahjong.hands import ORPHANS

from .test_riichi_kan import after_riichi, kinds, multiple_ron
from .test_rules import physical
from .test_yakuman import GATES, triplets


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
@pytest.mark.parametrize("winners", [(1, 2), (2, 3), (1, 2, 3)])
def test_concurrent_ron(rules, winners):
    t = multiple_ron(rules, winners)
    r = t.result
    if rules == "tenhou" and len(winners) == 3:
        assert r["draw"] == "ron3" and r["wins"] == []
        assert r["delta"] == [0] * 4 and t.board.reach_stick == 3
        assert r["next_honba"] == 3 and r["next_round"] == 0
        return
    assert r["draw"] is None
    assert [w["seat"] for w in r["wins"]] == list(winners)
    for i, w in enumerate(r["wins"]):
        assert (w["honba_points"], w["pot"]) == ((600, 3000) if i == 0 else (0, 0))
        assert w["from"] == 0 and len(w["concealed"]) == 13
        assert w["payments"][0] == w["hand_points"] + w["honba_points"]
        assert w["received"] == r["delta"][w["seat"]]
    assert sum(r["delta"]) == 3000
    assert -r["delta"][0] == sum(w["payments"][0] for w in r["wins"])
    assert t.board.reach_stick == 0


@pytest.mark.parametrize(
    "accept,furiten", [(True, False), (False, False), (False, True)]
)
def test_soul_rob_ankan(accept, furiten):
    south = [0, 8, 9, 17, 18, 26, 28, 29, 30, 31, 32, 33, 33]
    t = after_riichi(27, south=south, rules="majsoul")
    p = t.board.players[1]
    p.is_furiten = furiten
    t.play(1)
    if not furiten:
        assert t.turn == 1 and kinds(t) == ["pass", "ron"]
        assert len(t.board.dora_indicators) == 1
        t.play(int(accept))
    if accept:
        w = t.result["wins"][0]
        assert w["yaku"] == [(47, 13)] and w["hand_points"] == 32000
        assert len(t.board.dora_indicators) == 1
    else:
        assert p.is_furiten or p.is_temp_furiten
        assert t.turn == 0 and t.board.players[0].last_rinshan
        assert len(t.board.dora_indicators) == 2


@pytest.mark.parametrize(
    "faces,expected",
    [
        (triplets(1, 11, 21, 3) + [30, 30], 41),
        (GATES + [5], 46),
        (list(ORPHANS) + [0], 48),
        (triplets(27, 28, 29) + [30, 30, 2, 2, 30], 49),
    ],
)
def test_double_yakuman(faces, expected):
    b = MahjongBoard(rules="majsoul")
    p = b.players[1]
    p.is_first = False
    p.hand = physical(faces)
    value, fu, _, style, values, ids = b.compute_best_agari(1, p.hand[-1], "ron")
    assert (value, style, values, ids) == (26, "yakuman", [26], [expected])
    assert b.compute_basic_score(value, fu)[0] == 160


def test_heavenly_hand_best_wait_only_for_dealer():
    b = MahjongBoard(rules="majsoul")
    for seat, expected, han in [(0, [37, 48], 39), (1, [38, 47], 26)]:
        p = b.players[seat]
        p.is_first = True
        p.hand = physical(list(ORPHANS[:-1]) + [0, 33])
        value, _, _, _, _, ids = b.compute_best_agari(seat, p.hand[-1], "tsumo")
        assert (value, ids) == (han, expected)


@pytest.mark.parametrize(
    "rules,source,payments",
    [
        ("tenhou", 2, [0, 0, 32000, 32000]),
        ("majsoul", 2, [0, 0, 48000, 16000]),
        ("tenhou", 1, [0, 0, 0, 64000]),
        ("majsoul", 1, [16000, 0, 8000, 40000]),
    ],
)
def test_composite_pao(rules, source, payments):
    game = MahjongGame(rules=rules)
    b = game.get_init_board()
    b.dora_indicators = [5]
    b.players[1].pao_who = 3
    game.get_next_state(
        b, [("agari", 1, (source, 160.0, 0, "yakuman", [39, 42], [13, 13]))]
    )
    assert game.settlements[1]["payments"] == payments
    assert sum(b.player_scores) == 1000


def test_room_rule_is_owned_by_table_and_reconnection_keeps_it():
    server = Tables(())
    with pytest.raises(ValueError):
        server.dispatch({"cmd": "new", "mode": "solo", "rules": "other"})
    first = server.dispatch({"cmd": "new", "mode": "solo"})
    assert first["rules"] == "tenhou"
    host = server.dispatch(
        {"cmd": "new", "mode": "friends", "rules": "majsoul", "long": True}
    )
    assert host["rules"] == "majsoul" and host["phase"] == "lobby"
    guest = server.dispatch({"cmd": "join", "code": host["code"], "rules": "tenhou"})
    assert guest["rules"] == "majsoul" and guest["long"]
    server.dispatch(
        {
            "cmd": "start",
            "code": host["code"],
            "token": host["token"],
            "rules": "tenhou",
        }
    )
    restored = server.dispatch(
        {"cmd": "view", "code": guest["code"], "token": guest["token"]}
    )
    assert restored["phase"] == "play" and restored["rules"] == "majsoul"
    assert server.rooms[first["code"]].game.board.rules.name == "tenhou"


def test_snapshots_cannot_cross_rules():
    a = MahjongEnv(rules="majsoul")
    obs = a.reset(11)
    assert obs.rules == "majsoul" and a.restore(a.snapshot()) == obs
    with pytest.raises(ValueError, match="ruleset"):
        MahjongEnv().restore(a.snapshot())


@pytest.mark.parametrize(
    "rules,expected", [("tenhou", [35, 5, -15, -25]), ("majsoul", [15, 5, -5, -15])]
)
def test_final_settlement_and_unchanged_threshold(rules, expected):
    b = MahjongBoard(rules=rules)
    assert b.target_score == 300
    b.process_owari()
    assert b.owari_points.tolist() == expected
