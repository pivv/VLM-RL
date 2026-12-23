import numpy as np
import pytest
import torch

from experiments.mahjong_decisions import direct_effects
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import KINDS, MahjongPolicy

from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, deal


def routes(hand, melds=(), opened=False):
    counts = tuple(hand.count(i) for i in range(34))
    fixed = tuple(melds.count(i) for i in range(34))
    return np.array(yd.suit_routes(counts, fixed, (27, 31, 32, 33), opened)).reshape(
        3, 5, 2
    )


def test_flush_shape_requires_one_suit_and_honors_for_mixed():
    mixed = routes([0, 1, 2, 3, 4, 5, 6, 7, 8, 31, 31, 31, 28])
    assert mixed[0, 0].tolist() == [0, 3]
    assert mixed[0, 4].tolist() == [0, 4]
    assert mixed[0, 1, 0] == 4  # four replacements and one winning draw
    # A pure sequence hand with a singleton can form a mixed hand only
    # after discarding again. An empty honor block is not honitsu.
    pure = routes([0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 8])
    assert pure[0, 1].tolist() == [0, 6]
    assert pure[0, 0, 0] >= 1
    # Honor-only hands cannot already have a numbered suit with all four melds fixed.
    only = routes([27], [28] * 3 + [29] * 3 + [30] * 3 + [31] * 3, True)
    assert not only[:, 1].any()
    assert (only[:, 0, 0] == 1).all()


def test_open_constraints_and_seven_distinct_pairs():
    mixed = routes([9, 9, 10, 10, 12, 12, 13, 13, 14, 14, 27, 27, 11])
    assert mixed[1, 2].tolist() == [0, 5]
    assert mixed[1, 3, 0] > 0
    pure = routes([18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24])
    assert pure[2, 3].tolist() == [0, 8]
    open_hand = routes([0, 1, 2, 3, 4, 5, 31, 31, 31, 28], [6, 7, 8], True)
    assert open_hand[0, 0].tolist() == [0, 2]
    assert open_hand[0, 4].tolist() == [0, 3]
    assert not open_hand[1:].any() and not open_hand[:, 2:4].any()
    assert not routes([1, 1, 2, 3, 4, 5, 6], [3, 4, 5, 9, 10, 11], True).any()


@pytest.fixture
def model():
    return MahjongPolicy(
        16,
        2,
        architecture="public_players_hand",
        opponent_aux=True,
        opponent_points=True,
        action_tokens=True,
        hand_shape=True,
        yaku_features=True,
        opponent_history=True,
    )


def test_width_before_tenpai_and_for_legal_wins(model):
    data = model.encode(pon_offer(3).observation).outcomes
    assert data.shape[1] == yd.WIDTH + len(yd.ROUTE_SCALE)
    far = data[data[:, yd.SHANTEN] > 0]
    assert far[:, yd.IMPROVING + 1].max() > 0
    assert far[:, yd.WIDTH : yd.IMPROVING].max() > 0 and not far[:, yd.POINTS].any()
    naked = data[(data[:, yd.PARENT] == 2) & (data[:, yd.SHANTEN] == 0)]
    assert len(naked) and not naked[:, yd.RON_WIDTH :].any()
    obs = deal(READY, [33]).observation
    data = model.encode(obs).outcomes
    quote = data[(data[:, yd.MODE] == yd.RON) & (data[:, yd.WAIT] == 21)]
    assert len(quote) and (quote[:, yd.RON_WIDTH :] == [1, 4, 1, 4]).all()


def test_diagnostics_separate_all_plan_inputs(model):
    effects = direct_effects(model.eval(), [deal(READY, [33]).observation])
    for key in ("suit_routes", "outcome_width", "public_visibility", "discard_calls"):
        assert effects[key]["discard"]["decisions"] == 1


def test_private_hand_never_enters_after_discard_view(model):
    obs = deal(READY, [33]).observation
    inputs = model._inputs([obs, pon_offer(3).observation])
    state, t, c, _, _, prev, flags, _, rows = inputs
    originals = [x.clone() for x in inputs]
    visibility = model._visibility(state, t, c, prev, flags, rows)
    assert visibility[0, :, 0].any() and not visibility[1].any()
    assert not visibility.requires_grad
    for x, x0 in zip(inputs, originals, strict=True):
        assert torch.equal(x, x0)
    # Scramble hidden counts and all unthrown tiles, leaving public effects intact.
    hidden = t.clone()
    hidden[0, :13, 1] = 19
    s = state.clone()
    s[:, 20:88] = 0.125
    altered = model._visibility(s, hidden, c, prev, flags, rows)
    ids = rows[0, :, yd.PARENT] - 1
    chosen = (c[0, ids, 2] == 14) & (visibility[0, :, 0] > 0)
    assert chosen.any()
    torch.testing.assert_close(visibility[0, chosen], altered[0, chosen])
    # The public representation matches manually appending the drawn discard.
    idx = chosen & (c[0, ids, 1] != 1)
    event = torch.zeros_like(t[:1, :1])
    event[0, 0, [0, 1, 6, 7]] = torch.tensor([KINDS.index("discard"), 34, 1, 1])
    view = torch.cat((t[:1, :15], event), 1)
    mem = model._public_memory(state[:1], view)
    public = model.opponents.public_queries(state[:1], view, mem, prev[:1], flags[:1])
    prob = model.opponents.ready_wait(public[0, 0]).sigmoid()
    torch.testing.assert_close(visibility[0, idx][0, 1:], prob[[0, 21]])
    before, v = model(inputs)
    before[0, 0].backward()
    assert model.actions.outcomes.routes.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.actions.outcomes.routes.weight.zero_()
        after, v2 = model(inputs)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(v, v2)
