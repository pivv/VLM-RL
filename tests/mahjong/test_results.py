import numpy as np
import pytest

from play.mahjong.table import Table
from vlm_rl.envs.mahjong import MahjongGame

from .test_riichi_kan import added_kan, after_riichi, deal
from .test_web import MOVES


def test_win_details_include_ura_only_after_settlement():
    t = Table((), 77)
    found = False
    for action in MOVES["77"]:
        if t.phase == "round":
            t.deal()
            assert t._state.game.settlements == {}
        t.play(action)
        assert not any("yaku" in move or "concealed" in move for move in t.log)
        if t.phase == "play":
            assert t.result is None
            continue
        for w in t.result["wins"]:
            assert w["received"] == sum(w["payments"]) + w["pot"]
            assert w["hand_points"] + w["honba_points"] == sum(w["payments"])
            assert w["tiles"][0] not in w["concealed"]
            assert w["han"] == sum(han for _, han in w["yaku"])
            if (53, 1) in w["yaku"]:
                found = True
                assert (w["han"], w["fu"], w["limit"]) == (4, 40, 1)
                assert (
                    w["hand_points"],
                    w["honba_points"],
                    w["pot"],
                    w["received"],
                ) == (8000, 300, 1000, 9300)
    assert found


def test_tsumo_ron_and_yakuman_details():
    t = after_riichi(20)
    t.play(1)
    w = t.result["wins"][0]
    assert len(w["concealed"]) == 13
    assert (w["han"], w["fu"], w["payments"], w["pot"]) == (
        10,
        40,
        [0, 8000, 8000, 8000],
        1000,
    )
    assert w["received"] == 25000 and t.result["delta"][0] == 24000
    t = added_kan()
    t.play(1)
    t.play(1)
    w = t.result["wins"][0]
    assert w["yaku"] == [(3, 1)] and w["payments"] == [1300, 0, 0, 0]
    t = deal([0, 1, 2, 4, 5, 6, 11, 12, 13, 21, 22, 23, 28], [28])
    t.play(1)
    w = t.result["wins"][0]
    assert w["yakuman"] == 1 and w["hand_points"] == 48000
    assert w["han"] is None and w["fu"] is None and w["yaku"] == [(37, 13)]


def test_double_ron_distributes_only_one_pot_and_honba():
    game = MahjongGame(seed=10)
    b = game.get_init_board()
    b.dora_indicators = [5]
    b.combo = 2
    b.reach_stick = 3
    b.player_scores[0] -= 30
    wins = [
        ("agari", seat, (0, 20.0, 40, "yaku", [1, 25, 2], [1, 2, 1])) for seat in (1, 2)
    ]
    game.get_next_state(b, wins)
    left, right = game.settlements.values()
    assert (left["payments"][0], left["pot"], left["received"]) == (8600, 3000, 11600)
    assert (right["payments"][0], right["pot"], right["received"]) == (8000, 0, 8000)
    assert b.player_scores.tolist() == [54, 366, 330, 250]


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
@pytest.mark.parametrize("tsumo", [True, False])
def test_two_honba_dealer_win_and_riichi_deposit(rules, tsumo):
    t = (
        after_riichi(20, rules=rules)
        if tsumo
        else after_riichi(31, north_draw=20, rules=rules)
    )
    t.honba = t.board.combo = 2
    assert t.describe(0)["sticks"] == 1 and t.scores()[0] == 24000
    t.play(1)
    w = t.result["wins"][0]
    assert w["hand_points"] == 24000
    assert w["payments"] == ([0, 8200, 8200, 8200] if tsumo else [0, 0, 0, 24600])
    assert (w["honba_points"], w["pot"], w["received"]) == (600, 1000, 25600)
    assert t.result["delta"][0] == 24600
    t.deal()
    assert (t.dealer, t.round, t.honba, t.describe(0)["sticks"]) == (0, 0, 3, 0)


def test_non_dealer_win_resets_honba():
    t = added_kan()
    t.honba = t.board.combo = 2
    t.play(1)
    t.play(1)
    assert t.result["wins"][0]["payments"] == [1900, 0, 0, 0]
    t.deal()
    assert (t.dealer, t.round, t.honba) == (1, 1, 0)


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
@pytest.mark.parametrize("ready", [True, False])
def test_draw_carries_sticks_and_honba_even_on_dealer_change(rules, ready):
    t = Table((), 15, rules=rules)
    b = t.board
    t.honba = b.combo = 2
    b.reach_stick = 1
    b.player_scores[1] -= 10
    b.remain_tile_num = 0
    for p in b.players:
        p.waiting_type = [20] if ready else []
    t.advance([("ryuukyoku", "", np.zeros(4, dtype=int))])
    t.deal()
    assert (t.dealer, t.round) == ((0, 0) if ready else (1, 1))
    assert (t.honba, t.describe(0)["sticks"]) == (3, 1)
    assert not any(p["reached"] for p in t.describe(0)["players"])


@pytest.mark.parametrize(
    "game_type,round_index,scores,dealer_ready,next_round",
    [
        (169, 7, [299, 251, 250, 200], False, 8),
        (169, 7, [300, 250, 250, 200], False, None),
        (169, 7, [320, 250, 230, 200], True, 7),
        (169, 7, [200, 250, 250, 300], True, None),
        (169, 8, [200, 250, 250, 300], False, None),
        (169, 8, [200, 250, 250, 300], True, 8),
        (169, 8, [299, 251, 250, 200], False, 9),
        (169, 11, [299, 251, 250, 200], False, None),
        (169, 11, [299, 251, 250, 200], True, 11),
        (161, 3, [299, 251, 250, 200], False, 4),
        (161, 7, [299, 251, 250, 200], False, None),
    ],
)
def test_extension_after_exhaustive_draw(
    game_type, round_index, scores, dealer_ready, next_round
):
    t = Table((), 15, game_type)
    b = t.board
    b.current_round = t.round = round_index
    b.oya = t.dealer = round_index % 4
    b.player_scores = np.array(scores)
    b.remain_tile_num = 0
    # All players are tenpai, or none. No noten payments at the threshold.
    for p in b.players:
        p.waiting_type = [20] if dealer_ready else []
    t.advance([("ryuukyoku", "", np.zeros(4, dtype=int))])
    assert (t.phase == "end") == (next_round is None)
    assert t.result["next_round"] == next_round
    assert t.result["next_honba"] == 1


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([258, 241, 250, 251], 8),
        ([220, 270, 250, 260], None),
    ],
)
def test_south_four_ron_extension_uses_scores_after_payment(scores, expected):
    game = MahjongGame(169, seed=1)
    b = game.get_init_board()
    b.oya = 3
    b.current_round = 7
    b.dora_indicators = [5]
    b.player_scores = np.array(scores)
    _, _, offer = game.get_next_state(
        b, [("agari", 1, (2, 8.0, 25, "yaku", [22, 1], [2, 1]))]
    )
    assert offer[0] == ("owari" if expected is None else "init")
    if expected is not None:
        assert b.current_round == expected
