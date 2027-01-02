"""Structural routes shared by WU's hand and 34-face draw views."""

from itertools import permutations

import numpy as np
import pytest
import torch

from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import oracle_forecast, vrpo, wu_routes, wu_suits, wu_table
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.prospects import Route

from .test_grouped_responses import chi_table
from .test_wu_responses import READY, build_policy, deal


def counts(s):
    cards = [
        9 * "mpsz".index(group[-1]) + int(rank) - 1
        for group in s.split()
        for rank in group[:-1]
    ]
    return tuple(cards.count(i) for i in range(34))


def distances(s, melds=()):
    values = er.extended(counts(s), er.pack_melds(melds), 0, 0)[34]
    return dict(zip((*er.FAMILIES, *er.SUBTYPES), values, strict=True))


@pytest.mark.parametrize(
    "hand,ready,other",
    [
        ("123789m 123789p 1z", "chanta", "junchan"),
        ("123789m 123789p 1s", "junchan", "chanta"),
        ("1199m 1199p 1199s 1z", "honroutou_or_chinroutou", "chanta"),
        ("111999m 111999p 1s", "honroutou_or_chinroutou", "junchan"),
        ("55566677z 123m 45p", "shousangen", "daisangen"),
        ("555666777z 123m 1s", "daisangen", "shousangen"),
        ("11122233344z 12m", "shousuushi", "daisuushi"),
        ("111222333444z 1p", "daisuushi", "shousuushi"),
        ("112233445566m 1s", "ryanpeikou", "iipeiko"),
    ],
)
def test_subtype_distances(hand, ready, other):
    d = distances(hand)
    assert d[ready] == 0 and d[other] > 0
    assert d["peikou"] == min(d["iipeiko"], d["ryanpeikou"])


def test_open_routes_and_legacy_parent():
    # Keep the historical family even when no suited tile is present.
    d = distances("1112223334445z")
    assert d["outside"] == 0 and d["honroutou_or_chinroutou"] > 0
    # A fixed 234m chi prevents outside hands, closed hands and four winds.
    d = distances("123789p 789s 1z", [("chi", (4, 8, 12))])
    for key in (*er.SUBTYPES[:5], "daisuushi"):
        assert d[key] == -1
    d = distances("666777z 123m 1s", [("pon", (124, 125, 126))])
    assert d["daisangen"] == 0 and d["junchan"] == -1


def test_improvement_inside_unchanged_family_and_dead_tiles():
    before = counts("112233m 4456p 67s 5z")
    edit = er.extended(before, (), 0, 0)
    assert edit[[34, 13], er.FAMILIES.index("peikou")].tolist() == [1, 1]
    flushes = (
        Route(3, 1),
        Route(3, 2),
        Route(2, 4),
        Route(4, 8),
        Route(-1, 0),
        Route(0, 16),
    )

    def pack(visible, draws=True):
        return er.pack_details(before, (), (0, 0), visible, flushes, draws=draws)

    words = pack(before)
    assert ((words[4] >> 12) & 15) - 1 == 2
    assert (words[13] >> 1) & (1 << er.SUBTYPES.index("ryanpeikou"))
    assert not (words & 1).any()
    assert ((words[:5] >> 9) & 7).tolist() == [1, 1, 2, 0, 0]
    visible = list(before)
    visible[13] = 4
    assert pack(visible)[13] == 0
    np.testing.assert_array_equal(pack(before, False), words & np.int16(-4096))


def test_suits_quotes_followups_and_riichi_decline():
    order = torch.tensor(list(permutations(range(3))))
    rows = torch.zeros(6, 6, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 2, 2, 2, 0])
    rows[..., yd.FOLLOWUP] = torch.tensor([0, 0, 4, 4, 5, 0])
    state = torch.zeros(6, 89)
    for i in range(3):
        start = yd.WIDTH + 2 * i * len(yd.ROUTES)
        rows[..., start : start + 4] = torch.tensor([i + 4, 3, i + 1, 6])
        rows[:, :2, yd.IMMEDIATE + 9 * i] = 1 | (512 << i)
    rows[:, 2:4, yd.IMMEDIATE + 27] = 2
    rows[:, 4, yd.IMMEDIATE + 28] = 4
    rows[:, :, yd.IMMEDIATE] |= -32768
    rows[:, :, yd.EXTENDED_END] = 1
    slots = torch.tensor([[1, 15, 15, 16, 0]]).expand(6, -1)
    branches = torch.tensor([[1, 2]]).expand(6, -1)
    facts, flags = wu_routes.features(
        rows, state, slots, branches, wu_suits.View(order)
    )
    improved = wu_routes.draw_bits(flags)
    n = wu_routes.N
    torch.testing.assert_close(facts[:, 0, n], torch.full((6,), 7 / 13))
    torch.testing.assert_close(facts[:, 0, 2 * n - 3 : 2 * n], (order + 1) / 13)
    torch.testing.assert_close(facts[:, 0, -3:], (order == 0).float() / 34)
    for i in range(3):
        assert improved[:, 0, i * 9, 8 + i].all()
    assert improved[:, 1, 27, 0].all() and improved[:, 2, 28, 1].all()
    assert torch.equal(flags[:, 0], flags[:, 3]) and not flags[:, 4].any()


@pytest.mark.parametrize(
    "flags", [(), ("--public-latent",), ("--public-latent", "--public-hybrid")]
)
def test_both_towers_learn_details_from_zero(flags):
    model = build_policy("--public-interaction", *flags)
    tables = [deal(READY, [31]), chi_table()]
    x = model._inputs([t.observation for t in tables])
    rows = torch.stack(
        [torch.as_tensor(wu_table.Lane.from_table(t)._snap) for t in tables]
    )
    packet = oracle_forecast.packet(rows, vrpo.encode_hands(rows))
    logits, _, _, q = model(
        (*x, packet), action_values=True, vector_q=True, predictions=True
    )
    (logits[:, 0].sum() + q.sum()).backward()
    for actions in (model.actions, model.critic_features.actions):
        for block in (actions.draw_encoder, actions.outcomes):
            weight = block.details.weight
            assert not weight.detach().any()
            assert weight.grad.abs().sum() > 0
