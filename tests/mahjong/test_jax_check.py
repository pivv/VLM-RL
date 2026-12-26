"""Check a short independent trace even on machines with no JAX installation."""

from pathlib import Path

import numpy as np
import pytest

from experiments.mahjong_jax_check import audit, physical


@pytest.fixture
def trace():
    # First eight lanes of mahjong_jax_trace --seed 1138 --size 128 --steps 160.
    with np.load(
        Path(__file__).parent / "data/jax-red-four.npz", allow_pickle=False
    ) as data:
        return dict(data)


def test_physical_wall_preserves_red_fives(trace):
    deck = trace["deck"][0]
    assert sorted(physical(deck)) == list(range(136))
    deck[deck == 34] = 4
    with pytest.raises(ValueError, match="red five"):
        physical(deck)


def test_replay_through_settlement(trace):
    report = audit(trace)
    assert report["matched"] == report["games"] == 8
    assert report["counts"]["decisions"] == int((trace["done"].argmax(0) + 1).sum())


def test_native_kan_timing_is_detectable(trace):
    report = audit(dict(trace, dora=trace["native_dora"]))
    assert [(e["lane"], e["kind"]) for e in report["first_errors"]] == [
        (5, "dora"),
        (6, "dora"),
        (7, "dora"),
    ]


def test_audit_reports_the_first_difference_per_lane(trace):
    trace["legal"][0, 0, 0] ^= True
    trace["scores"][trace["done"][:, 1].argmax(), 1, 0] += 1
    trace["rewards"][0, 2, 1] += 1
    trace["done"][:, 3] = False
    report = audit(trace)
    assert [(e["lane"], e["kind"]) for e in report["first_errors"]] == [
        (0, "legal"),
        (1, "settlement"),
        (2, "reward"),
        (3, "termination"),
    ]
