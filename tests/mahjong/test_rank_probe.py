import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.mahjong_rank_probe import ORDERS, evaluate, examples, predict


def boundary():
    return {
        "actions": [{"kind": "riichi", "seat": 2, "tiles": [0], "tsumogiri": True}],
        "next_round": 1,
        "next_honba": 0,
        "scores": [25000, 26000, 25000, 24000],
    }


def test_features_stop_at_each_observed_boundary():
    first = boundary()
    terminal = {"next_round": None}
    rows = list(examples([first, terminal]))
    assert len(rows) == 1
    state, history, rank = rows[0]
    np.testing.assert_array_equal(rank, [1, 0, 2, 3])
    assert history[2, 7] == 1
    changed = dict(first, actions=[], ura=[135], wall="hidden")
    other = next(examples([changed, boundary(), terminal]))
    np.testing.assert_array_equal(state, other[0])
    assert not other[1].any()
    np.testing.assert_array_equal(rank, other[2])


def test_joint_rank_prediction_normalizes_and_hides_heldout_result():
    x = torch.arange(5 * 4 * 2, dtype=torch.double).view(5, 4, 2)
    train = torch.tensor([True] * 4 + [False])
    y = torch.arange(5)
    w = torch.ones(5, dtype=torch.double)
    probs = predict(train, x, y, w)
    y[-1] = 23
    torch.testing.assert_close(probs, predict(train, x, y, w))
    marginal = torch.einsum(
        "nk,ksr->nsr", probs, F.one_hot(torch.tensor(ORDERS) - 1, 4).double()
    )
    torch.testing.assert_close(marginal.sum(1), torch.ones(1, 4, dtype=torch.double))
    torch.testing.assert_close(marginal.sum(2), torch.ones(1, 4, dtype=torch.double))


def test_same_wall_lineups_do_not_count_as_independent_folds():
    game = {"rounds": [boundary()], "seed": 42, "ranks": [1, 2, 3, 4]}
    with pytest.raises(ValueError, match="distinct wall"):
        evaluate([game] * 8)
