from dataclasses import replace

import numpy as np
import pytest
import torch

from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import OutcomeReader
from vlm_rl.envs.mahjong.env import Choice, PublicMove
from vlm_rl.envs.mahjong.hands import ORPHANS
from vlm_rl.envs.mahjong.policy import FACE, MahjongPolicy, encode

from .test_open_yaku import pon_offer
from .test_riichi_kan import after_riichi, deal


def rows(obs):
    return encode(obs, action_tokens=True, yaku_features=True).outcomes


@pytest.mark.parametrize(
    ("hand", "pairs", "orphans"),
    [
        ([1, 1, 4, 4, 6, 6, 10, 10, 12, 12, 19, 19, 25], 0, 13),
        ([1, 1, 1, 1, 4, 4, 6, 6, 10, 10, 12, 12, 19], 2, 13),
        (ORPHANS, 6, 0),
        ((*ORPHANS[:-1], 0), 5, 0),
        ((*ORPHANS[:9], 1, 3, 4, 5), 6, 4),
        ([1, 1, 4, 4, 6, 6, 10, 10, 12, 12], -1, -1),
    ],
)
def test_special_distances(hand, pairs, orphans):
    d = yd.distances(
        tuple(hand.count(i) for i in range(34)),
        (0,) * 34,
        (27, 31, 32, 33),
        chi=False,
        open_simple=True,
    )
    assert d[-2:] == (pairs, orphans)


def test_restricted_shapes_and_open_rules():
    def shape(hand, fixed=(), chi=False, open_simple=True):
        return yd.distances(
            tuple(hand.count(i) for i in range(34)),
            tuple(fixed.count(i) for i in range(34)),
            (27, 31, 32, 33),
            chi=chi,
            open_simple=open_simple,
        )

    assert shape([1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 13, 22, 23])[0] == 0
    assert shape([3, 4, 5, 10, 11, 12, 13, 13, 22, 23], [1, 2, 3], True, False)[0] == -1
    assert shape([3, 4, 5, 10, 11, 12, 13, 13, 22, 23], [1, 2, 3], True)[2] == -1
    assert shape([3, 3, 3, 10, 10, 10, 13, 13, 22, 22], [31] * 3) == (-1, 0, 0, -1, -1)
    assert shape([3, 3, 3, 10, 10, 10, 13, 13, 22, 22, 23, 23, 23])[2] == 0
    # With all four melds fixed, a yakuhai triplet cannot fit in the pair slot.
    assert shape([31], [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3)[1] == -1


def test_pon_keeps_each_legal_followup_and_points_together():
    t = pon_offer(31)
    e = encode(t.observation, action_tokens=True, yaku_features=True)
    assert e.candidates.tolist() == [[0, 0], [32, 3]]
    r = e.outcomes
    passing = r[r[:, yd.PARENT] == 1]
    assert passing[0, yd.SHANTEN] == 1 and passing[0, yd.CLOSED]
    pon = r[r[:, yd.PARENT] == 2]
    assert (pon[:, yd.YAKUHAI] == 1).all() and not pon[:, yd.CLOSED].any()
    assert not pon[:, yd.POSSIBLE + 3 : yd.POSSIBLE + 5].any()
    assert set(pon[:, yd.FOLLOWUP]) == {
        FACE[tile] for tile in t.observation.hand if tile // 4 != 31
    }
    ron = pon[pon[:, yd.MODE] == yd.RON]
    assert set(ron[:, yd.POINTS]) == {20, 39}
    assert (ron[:, yd.SHANTEN] == 0).all() and set(ron[:, yd.FOLLOWUP]) == {9}
    no_yaku = rows(pon_offer(3).observation)
    naked = no_yaku[(no_yaku[:, 0] == 2) & (no_yaku[:, yd.SHANTEN] == 0)]
    assert len(naked) > 0 and not naked[:, yd.POINTS].any()


def test_two_chi_same_source_different_material_and_kuikae():
    base = pon_offer(3).observation
    hand = (4, 8, 16, 20, 32, 36, 40, 44, 52, 56, 60, 64, 68)
    o = replace(
        base,
        hand=hand,
        choices=(Choice("pass"), Choice("chi", (4, 8, 12)), Choice("chi", (8, 12, 16))),
        history=(PublicMove(0, "discard", (12,)),),
    )
    e = encode(o, action_tokens=True, yaku_features=True)
    assert e.candidates[1:].tolist() == [[4, 3], [4, 3]]
    assert e.choices[1, 2:5].tolist() == [1, 2, 0]
    assert e.choices[2, 2:5].tolist() == [2, 0, 3]
    assert not (e.outcomes[e.outcomes[:, 0] > 1, yd.POSSIBLE + 2]).any()


def test_pass_on_ron_win_value_and_no_future_ura():
    t = after_riichi(31, north_draw=20)
    o = t.observation
    data = rows(o)
    assert data[0, yd.FURITEN] and not data[0, yd.TEMP]
    assert yd.RON not in data[data[:, yd.PARENT] == 1, yd.MODE]
    win = data[data[:, yd.MODE] == yd.WIN_RON][0]
    assert win[yd.POINTS] * 100 == o.win.points
    assert win[yd.FU] == o.win.fu and win[yd.HAN] == sum(o.win.values)
    assert not win[yd.TYPES + 53]
    t._state.game.mahjong_tiles[55:] = 0
    for seat in t.board.players[1:]:
        seat.hand = []
    np.testing.assert_array_equal(rows(o), data)
    seats = list(o.seats)
    seats[o.seat] = replace(seats[o.seat], reached=False)
    other = rows(replace(o, seats=tuple(seats)))
    assert other[0, yd.TEMP] and not other[0, yd.FURITEN]


def test_ankan_rinshan_and_nine_terminals_are_separate_tokens():
    t = after_riichi(27)
    r = rows(t.observation)
    kan = r[r[:, 0] == 2]
    assert kan[:, yd.KAN].all() and not kan[:, yd.POSSIBLE + 3 : yd.POSSIBLE + 5].any()
    assert not kan[:, yd.TYPES + 4].any()
    t.play(1)
    r = rows(t.observation)
    assert r[r[:, yd.MODE] == yd.WIN_TSUMO][0, yd.TYPES + 4] == 1
    n = deal([0, 8, 9, 17, 18, 26, 27, 28, 29, 4, 5, 6, 7], [12])
    e = rows(n.observation)
    assert e[e[:, 0] == 1, yd.FOLLOWUP].all()
    assert e[e[:, 0] == 2, yd.MODE].tolist() == [yd.ABORT]


def test_outcome_mask_excludes_other_actions_and_padding():
    reader = OutcomeReader(16)
    valid = torch.tensor([[True, True, False]])
    query = torch.zeros(1, 3, 16)
    data = torch.zeros(1, 4, yd.WIDTH, dtype=torch.long)
    data[0, :, 0] = torch.tensor([1, 2, 2, 0])
    original = reader(query, data, valid)
    data[0, 1:, yd.POINTS] = 200
    changed = reader(query, data, valid)
    torch.testing.assert_close(original[:, 0], changed[:, 0])
    assert not torch.equal(original[:, 1], changed[:, 1])
    assert not changed[:, 2].count_nonzero()
    torch.testing.assert_close(changed, reader(query, data[:, [2, 1, 0, 3]], valid))


def test_passing_has_a_learnable_score_and_no_direct_value_or_opponent_leak():
    p = MahjongPolicy(
        16,
        2,
        architecture="opponent_attention",
        opponent_aux=True,
        action_tokens=True,
        yaku_features=True,
    )
    ob = pon_offer(31).observation
    x = p._inputs([ob])
    logits, v, pred = p(x, predictions=True)
    logits[0, 0].backward()
    assert p.actions.kind.weight.grad[2].abs().sum() > 0
    x[-1].zero_()
    x[-1][0, 0, 0] = 1
    x[-1][0, 1:, 0] = 2
    after, v2, p2 = p(x, predictions=True)
    assert not torch.allclose(logits, after)
    torch.testing.assert_close(v, v2)
    torch.testing.assert_close(pred, p2)
