import numpy as np
import pytest

from experiments.mahjong_payout_probe import compare, report


def fold(seed):
    rng = np.random.default_rng(seed)
    y = np.repeat([1000, 2600, 8000, 12000], 4)
    return rng.normal(size=(16, 8)), y, np.full(16, 5000), rng.normal(size=(16, 2))


def test_holdout_labels_do_not_change_predictions_and_tails_are_monotone():
    train, test = fold(100), fold(200)
    original = compare(train, test)
    changed = compare(train, (test[0], test[1] * 10, *test[2:]))
    for k, (points, p) in original.items():
        np.testing.assert_allclose(points, changed[k][0])
        if p is not None:
            np.testing.assert_allclose(p, changed[k][1])
            assert np.all((0 <= p) & (p <= 1)) and np.all(np.diff(p, axis=1) <= 0)
    data = report([train, test])
    assert data["counts"] == [24, 16, 16, 8]
    assert data["constant"]["rmse"] == pytest.approx(train[1].std())
