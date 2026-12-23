from dataclasses import replace
from random import Random

import numpy as np
import pytest

from experiments.dalmuti_joker_pairs import contrast
from experiments.dalmuti_opening_check import before_second_tax
from experiments.dalmuti_pair_report import compare, distance, select
from vlm_rl.envs.dalmuti import DECK, DalmutiGame, plays


def opening():
    g = DalmutiGame(seed=0)
    o = g.observe(g.turn)
    hand = (1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 12, 12, 12, 13)
    return replace(
        o,
        seat=g.order[0],
        given=(10, 11),
        received=(1, 2),
        hand=hand,
        choices=plays(hand, ()),
        trick_leader=g.order[0],
    )


def test_joker_pair_holds_natural_count_fixed():
    obs = opening()
    i, j = contrast(obs)
    assert obs.choices[i].cards == (12,) * 4
    assert obs.choices[j].cards == (12,) * 4 + (13,)
    assert contrast(replace(obs, table=(10,))) is None
    assert contrast(replace(obs, hand=(12, 12, 13))) is None


def test_conditioned_openings_preserve_information_and_deck():
    obs = opening()
    rng = Random(9)
    assignments = set()
    for _ in range(8):
        game = before_second_tax(obs, rng)
        game.play(0)
        assert game.observe(game.turn) == obs
        assert sorted(c for h in game.hands for c in h) == list(DECK)
        assignments.add(tuple(game.hands))
    assert len(assignments) == 8
    with pytest.raises(ValueError):
        before_second_tax(replace(obs, history=(None,)), rng)
    with pytest.raises(ValueError):
        before_second_tax(replace(obs, given=(10, 13)), rng)


def test_contrast_selection_is_anchored_and_never_compares_a_deal_to_itself():
    pool = np.array([[1, 2], [0, 2], [0, 1]])
    assert select(pool, np.array([1.0, -2.0, 3.0])).tolist() == [1, 2, 1]
    rows = [
        {
            "seed": i,
            "state": [i],
            "actions": [i],
            "hand": [12],
            "keep": [3],
            "spend": [2],
        }
        for i in range(6)
    ]
    assert np.isinf(np.diag(distance(rows, "state"))).all()
    with pytest.raises(ValueError):
        compare(rows, [dict(r, offset=0) for r in rows])
    result = compare(rows, [dict(r, offset=1) for r in rows])
    assert result["state"]["screened"]["opposite"] == 0
