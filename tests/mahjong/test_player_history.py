"""Public-only style memories and held-out player controls."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch

from experiments.mahjong_history_data import push_label, results, round_data
from experiments.mahjong_history_fit import history_rows
from experiments.mahjong_observer_fit import model
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history_encoder import MODES, PlayerHistoryEncoder
from vlm_rl.envs.mahjong.player_history import (
    BOARD,
    END,
    MOVE,
    PublicResult,
    PublicRound,
)
from vlm_rl.envs.mahjong.wait_profiles import WIDTH

from .test_riichi_kan import READY, deal


def start():
    return PublicRound(7, 3, 2, 1, [220, 350, 200, 230], [76])


def throw(b, s, t, *, riichi=False):
    b.observe(PublicMove(s, "riichi" if riichi else "discard", (t,)))


def test_score_context_and_safety_are_as_of_that_discard_and_seat():
    b = start()
    assert b.start[1].shape == (BOARD,)
    assert b.start[1][9] == 0
    assert b.start[0][13] == 1
    throw(b, 1, 16, riichi=True)
    b.deposit(1)
    throw(b, 2, 17)
    # From seat zero, 1 has it in the river, 2 just discarded it,
    # and 3 has same-cycle protection. One threat, not three.
    throw(b, 0, 18)
    x = b.actions[0][0]
    assert len(x) == MOVE
    assert x[16:23] == [1, 1, 0, 1, 0, 0, False]
    assert x[23:30] == [0, 0, 0, 1, 0, 0, False]
    assert x[30:37] == [0, 0, 0, 0, 0, 1, False]
    assert x[13] == 2
    assert b.start[0][4] == pytest.approx(0.2)
    assert b.context(0)[4] == pytest.approx(0.4)
    before = x.copy()
    throw(b, 3, 24)
    throw(b, 0, 25)
    assert b.actions[0][1][20] == 1
    assert x == before


def test_unsafe_is_an_observation_not_an_intention():
    b = start()
    throw(b, 2, 8, riichi=True)
    assert push_label(b, 0, [9, 28], 28) == 1
    assert push_label(b, 0, [9, 28], 9) == 0
    assert push_label(b, 0, [20, 28], 28) == -1
    assert push_label(b, 0, [9, 10], 10) == -1
    throw(b, 0, 28, riichi=True)
    assert push_label(b, 0, [9, 28], 28) == -1


def test_against_two_riichi_one_safe_opponent_is_not_enough():
    b = start()
    throw(b, 1, 0, riichi=True)
    throw(b, 2, 12, riichi=True)
    # 1m is genbutsu only against seat 1. 4m passed seat 1 after
    # declaration and is genbutsu against seat 2. Suji is not a guarantee.
    assert push_label(b, 0, [1, 13], 1) == 1
    assert push_label(b, 0, [1, 13], 13) == 0
    throw(b, 0, 1)
    flags = np.asarray(b.actions[0][0][16:]).reshape(3, 7)
    assert flags[0, 3:].tolist() == [1, 0, 0, 0]
    assert flags[1, 3:].tolist() == [0, 0, 0, 1]


def test_called_discard_not_counted_twice_and_no_private_copy_id_in_embedding():
    b = start()
    throw(b, 3, 8)
    b.observe(PublicMove(0, "pon", (8, 9, 10), False, 0, 3))
    assert b.remaining[2] == 1
    assert b.open[0] == 1
    assert b.actions[0][-1][5:7] == [4, 1]
    b.observe(PublicMove(0, "chakan", (8, 9, 10, 11), False, 0, 3))
    assert b.remaining[2] == 0 and b.open[0] == 1


def test_only_revealed_standing_tiles_generate_wait_flags_and_riichi_freezes_suji():
    b = start()
    # 12s waits for 3s. A later 6s discard cannot retroactively add a suji.
    throw(b, 0, 12, riichi=True)
    throw(b, 0, 92)
    standing = [0, 4, 8, 36, 40, 44, 72, 76, 108, 109, 110, 124, 125]
    x = b.outcome(0, PublicResult(shown=tuple(standing)))
    assert len(x) == END and x[9] == 1
    assert x[-WIDTH + 2] == 1 and x[-WIDTH + 7 + 1] == 0
    assert x[-WIDTH - 34 + 20] == 1
    assert not b.outcome(0, PublicResult(draw=True))[9:].any()
    assert not b.outcome(0, PublicResult(dealt_in=True))[9:].any()


def test_multiple_winners_and_unrevealed_draws():
    a = ET.fromstring(
        '<agari who="2" fromwho="0" hai="8,9" machi="9" ten="30,3900,0" yaku="1,1,8,1" sc="250,-39,250,0,250,39,250,0"/>'
    )
    b = ET.fromstring(
        '<agari who="1" fromwho="0" hai="4,5" machi="4" ten="0,32000,0" yakuman="39" sc="211,-320,250,320,289,0,250,0"/>'
    )
    e = results([a, b])
    assert e[0].dealt_in and e[0].delta == -359
    assert e[2].shown == (8,) and e[2].han == 2 and e[2].points == 3900
    assert e[1].yakuman and e[1].shown == (5,)
    d = results([ET.fromstring('<ryuukyoku hai1="4,5,6,7"/>')])
    assert d[1].shown == (4, 5, 6, 7) and d[2].shown is None


def test_hidden_draw_and_settlement_do_not_enter_current_context():
    hands = [list(range(i * 16, i * 16 + 13)) for i in range(4)]

    def sample(draw, dealt):
        events = [
            ("init", False, [100], hands, [], [], 0, 0, 0, 0, [250] * 4),
            ("tuvw", 0, draw),
            ("defg", 0, draw, None),
        ]
        tag = (
            ET.fromstring("<ryuukyoku/>")
            if not dealt
            else ET.fromstring(
                '<agari who="2" fromwho="0" hai="8,9" machi="9" ten="30,3900,0" yaku="1,1"/>'
            )
        )
        return round_data(events, [tag], range(4), True, 0)[1][0]

    x, y = sample(103, True)
    xx, yy = sample(107, False)
    np.testing.assert_array_equal(x, xx)
    assert y[5] == 1 and yy[5] == 0


def test_labels_and_swap_never_read_current_round_or_other_match():
    offsets = torch.tensor([0, 6, 14, 22, 30, 39, 48, 57, 66])
    # Seat 0 has two prior hands at round 1, seat 1 has four.
    bounds = torch.tensor([[0, 2], [22, 26], [30, 35]])
    real = history_rows(bounds, offsets)
    other = history_rows(bounds, offsets, True)
    assert real[0, :3].tolist() == [1, 0, -1]
    assert other[0, :5].tolist() == [9, 8, 7, 6, -1]
    assert other[1, :3].tolist() == [1, 0, -1]
    assert other[2, :6].tolist() == [43, 42, 41, 40, 39, -1]


@pytest.mark.parametrize("mode", MODES)
def test_one_seat_at_a_time_with_empty_and_repeated_tables(mode):
    b = start()
    throw(b, 1, 16, riichi=True)
    throw(b, 0, 17)
    h = b.finish(0, PublicResult(draw=True))
    encoder = PlayerHistoryEncoder(width=16, layers=1)
    assert encoder.prepare([[[], [], [], []]], mode) is None
    read = encoder.prepare([[[], [h], [], []]], mode)
    q = torch.randn(1, 4, 16)
    delta = read(q)
    assert torch.equal(delta[:, [0, 2, 3]], torch.zeros(1, 3, 16))
    assert delta[0, 1].norm() > 0
    torch.testing.assert_close(
        read.select([0, 0])(q.expand(2, -1, -1)), delta.expand(2, -1, -1)
    )
    delta[0, 1, 0].backward()
    assert encoder.face.weight.grad.abs().sum() > 0


def test_wn_observer_optional_memory_updates_history_without_altering_legacy_path():
    b = start()
    throw(b, 1, 20)
    h = b.finish(1, PublicResult(draw=True))
    policy = model("wn", 1222).eval()
    encoder = PlayerHistoryEncoder(width=policy.public_state.out_features, layers=1)
    read = encoder.prepare([[[], [h], [], []]])
    obs = deal(READY, [23]).observation
    inp = policy._inputs([policy.encode(obs)])
    baseline = policy(inp, observer_only=True)[0]
    logits = policy(inp, observer_only=True, seat_memory=read)[0]
    assert not torch.equal(baseline, logits)
    logits[..., 0].sum().backward()
    assert encoder.face.weight.grad.abs().sum() > 0
    torch.testing.assert_close(
        policy(inp, observer_only=True)[0], baseline, rtol=0, atol=0
    )


def test_completed_table_history_is_opt_in_public_and_only_available_next_round():
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong.player_history import MatchHistory

    from .test_web import MOVES

    history = MatchHistory(window=2)
    table = Table((), 77, player_history=history)
    plain = Table((), 77)
    rounds = 0
    won = False
    for index in MOVES["77"]:
        if table.phase == "round":
            table.deal()
            plain.deal()
        assert table.choices == plain.choices
        table.play(index)
        plain.play(index)
        assert table.result == plain.result
        if table.result is not None:
            rounds += 1
            for win in table.result["wins"]:
                row = history.relative(win["seat"])[0][0]
                assert row.result[0] and row.result[9]
                assert row.result[-WIDTH - 34 : -WIDTH].any()
                won = True
        assert all(len(h) == min(rounds, 2) for h in history.hands)
    assert won
