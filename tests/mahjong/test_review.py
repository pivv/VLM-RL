from collections import Counter

import torch

from experiments.mahjong_review import inspect_offer, opportunity, score, select
from experiments.mahjong_yao9 import opening

from .test_hand_forecast import model
from .test_open_yaku import pon_offer


@torch.no_grad()
def test_checkable_opportunities_use_only_structurally_live_quotes():
    p = model()
    easy = inspect_offer(opening(21100, 13), p)
    poor = inspect_offer(opening(21100, 9), p)
    assert easy["points"] == 48000 and easy["unseen"] == 39
    assert poor["points"] == 0 and score(poor, {}) == 0
    assert easy["key"] != poor["key"] and easy["yaku_error"] is None
    assert inspect_offer(pon_offer(3), p) is None
    assert 0 <= inspect_offer(pon_offer(31), p)["yaku_error"] <= 1


def test_rare_declined_opportunities_are_distinct_from_uncertainty():
    key = opportunity("pon", 12000, 4, True)
    assert key == opportunity("pon", 8000, 5, False)
    rare = {
        "declines": True,
        "gap": 5000,
        "go_probability": 0.01,
        "key": key,
        "entropy": 0.05,
    }
    common = rare | {"key": "other", "entropy": 0.99}
    history = Counter(other=100)
    assert score(rare, history) > score(common, history) > 0
    assert score(rare | {"declines": False}, history) == 0
    methods = select([rare, common], history, 1, 123)
    assert methods["rare_declined"] == [0] and methods["entropy"] == [1]
