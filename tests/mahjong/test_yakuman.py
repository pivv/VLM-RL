"""Independent expected yaku and payments, beyond legacy parity."""

import pytest

from vlm_rl.envs.mahjong import MahjongBoard
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hands import ORPHANS

from .test_rules import physical


def triplets(*faces):
    return [f for f in faces for _ in range(3)]


ORDINARY = [0, 1, 2, 4, 5, 6, 11, 12, 13, 21, 22, 23, 28, 28]
GATES = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8]


@pytest.mark.parametrize(
    "yaku,faces",
    [
        ("tenhou", ORDINARY),
        ("chihou", ORDINARY),
        ("daisangen", triplets(31, 32, 33) + [1, 2, 3, 20, 20]),
        ("suuankou", triplets(1, 11, 21) + [3, 3, 30, 30, 3]),
        ("suuankou tanki", triplets(1, 11, 21, 3) + [30, 30]),
        ("tsuuiisou", [f for f in range(27, 34) for _ in range(2)]),
        ("ryuuiisou", triplets(19, 20, 23) + [25, 25, 21, 21, 25]),
        ("chinroutou", triplets(0, 8, 9) + [18, 18, 26, 26, 18]),
        ("chuuren pouto", GATES[1:] + [5, 0]),
        ("chuuren pouto 9-wait", GATES + [5]),
        ("kokushi musou", list(ORPHANS[:-1]) + [0, 33]),
        ("kokushi musou 13-wait", list(ORPHANS) + [0]),
        ("daisuushi", triplets(27, 28, 29) + [30, 30, 2, 2, 30]),
        ("shousuushi", triplets(27, 28, 29) + [0, 1, 2, 30, 30]),
        ("suukantsu", [30, 30]),
    ],
)
def test_single_yakuman(yaku, faces):
    b = MahjongBoard()
    seat = 0 if yaku == "tenhou" else 1
    p = b.players[seat]
    p.is_first = yaku in ("tenhou", "chihou")
    kind = "tsumo" if p.is_first or yaku == "suuankou" else "ron"
    if yaku == "suukantsu":
        p.daiminkans = [physical([f] * 4) for f in (0, 11, 22, 31)]
    p.hand = physical(faces)
    value, fu, _, style, values, ids = b.compute_best_agari(seat, p.hand[-1], kind)
    assert [YAKUS[i] for i in ids] == [yaku]
    assert (value, style, values) == (13, "yakuman", [13])
    base, _ = b.compute_basic_score(value, fu)
    scores = b.compute_score(seat, seat if kind == "tsumo" else 2, base, True)
    assert scores[seat] * 100 == (48000 if seat == 0 else 32000)
    assert sum(scores) == 0


def test_stacking_and_counted_limit():
    b = MahjongBoard()
    p = b.players[1]
    p.is_first = False
    p.hand = physical(triplets(27, 28, 29, 30) + [31, 31])
    value, fu, _, style, _, ids = b.compute_best_agari(1, p.hand[-1], "ron")
    assert {YAKUS[i] for i in ids} == {"daisuushi", "suuankou tanki", "tsuuiisou"}
    assert style == "yakuman" and value == 39
    assert b.compute_score(
        1, 2, b.compute_basic_score(value, fu)[0], True
    ).tolist() == [0, 960, -960, 0]
    assert b.compute_value("yaku", [6, 3, 4, 1]) == 13
    assert b.compute_basic_score(13, 30) == (80, 5)


@pytest.mark.parametrize("seat", [0, 3])
@pytest.mark.parametrize("rules,multiple", [("tenhou", 2), ("majsoul", 3)])
def test_first_draw_uses_highest_yakuman_in_either_decomposition_order(
    monkeypatch, seat, rules, multiple
):
    b = MahjongBoard(rules=rules)
    p = b.players[seat]
    p.is_first = True
    # 222333444m can be three triplets or three copies of 234m.
    p.hand = physical(triplets(1, 2, 3, 30) + [31, 31])
    forms = b.acquire_agaris(seat)
    assert sorted(len(form[1]) for form in forms) == [1, 4]
    for order in (forms, forms[::-1]):
        monkeypatch.setattr(b, "acquire_agaris", lambda _, order=order: order)
        value, fu, _, style, _, ids = b.compute_best_agari(seat, p.hand[-1], "tsumo")
        assert (style, value) == ("yakuman", 13 * multiple)
        assert {YAKUS[i] for i in ids} == {
            "tenhou" if seat == 0 else "chihou",
            "suuankou tanki",
        }
        base, _ = b.compute_basic_score(value, fu)
        delta = b.compute_score(seat, seat, base, True)
        assert delta[seat] * 100 == (48000 if seat == 0 else 32000) * multiple
        assert sum(delta) == 0
