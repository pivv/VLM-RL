import pytest
import torch

from experiments.dalmuti_opportunity import candidates
from experiments.dalmuti_opportunity_audit import choose, score
from experiments.dalmuti_opportunity_features import nearest_by_deal
from experiments.dalmuti_opportunity_labels import confirm, nominated


def test_capped_probes_include_second_choice_even_with_little_mass():
    assert candidates([0.0001, 0.9999], 42) == [1, 0]
    p = [0.03, 0.5, 0.01, 0.25, 0.01, 0.2]
    actions = candidates(p, 10)
    assert actions[:2] == [1, 3]
    assert len(set(actions)) == len(actions) == 4
    assert actions == candidates(p, 10)


def test_neighborhood_does_not_count_repeated_decisions_in_one_deal_twice():
    assert nearest_by_deal(torch.tensor([0.5, 0.3, 0.4, 0.2]), [0, 0, 1, 2]) == [
        3,
        1,
        2,
    ]


def test_search_and_ranking_never_depend_on_the_answer_or_eval_returns():
    d = {
        "choices": ["aa", "ab", "ac"],
        "actions": [0, 1, 2],
        "probabilities": [0.5, 0.3, 0.2],
        "ranks": [[3, 3, 3, 3], [2, 2, 2, 2], [1, 3, 1, 3]],
    }
    f = {
        "state_radius": 0.3,
        "set_radius": 0.4,
        "immediate_finish": False,
        "choices": d["choices"],
        "opportunities_and_taken": [[55, 19], [5, 0], [0, 0]],
    }
    r = score(d, f)
    assert r["upside"] == 1
    assert r["search"] == "ab"
    assert r["uncovered"] == 0
    restricted = dict(
        d, probabilities=[0.41, 0.19, 0.40], actions=[0, 1], ranks=d["ranks"][:2]
    )
    assert score(restricted, f)["uncovered"] == pytest.approx(0.40)
    assert score(restricted, f)["near_ties"] == 2
    assert r == score(dict(d, astra="ac", reward=999), dict(f, action="ac"))
    with pytest.raises(ValueError):
        score(d, dict(f, choices=["ac", "ab", "aa"]))


def label(i):
    return {
        "deal": i,
        "turn": 0,
        "mode": "x",
        "astra": "y",
        "trials": [{"ppo": 3, "mode": 4, "astra": 1} for _ in range(64)],
    }


def test_guide_must_beat_simple_search_to_count_as_additional_utility():
    rows = [label(0), label(1)]
    assert nominated(rows[0])
    assert not nominated(dict(rows[0], astra="x"))
    assert all(r["confirmed"] for r in confirm(rows).values())
    result = confirm(rows, {(0, 0): {"ranks": [1] * 64}, (1, 0): {"ranks": [3] * 64}})
    assert not result[0, 0]["confirmed"]
    assert result[0, 0]["over_search"] == 0
    assert result[1, 0]["confirmed"] and result[1, 0]["over_search"] == 2


def test_a_single_repeated_state_does_not_fill_the_review_budget():
    rows = [{"deal": 0, "p": 0.8}, {"deal": 0, "p": 0.9}, {"deal": 1, "p": 0.1}]
    assert choose(rows, "p", 2) == [rows[1], rows[2]]


def test_tied_actions_are_relative_to_mode_and_include_boundary():
    from experiments.dalmuti_opportunity import near_ties

    assert near_ties([0.3, 0.285, 0.28, 0.135]) == [0, 1]


def test_exhaustive_search_uses_probe_ranks_and_breaks_ties_by_policy():
    from types import SimpleNamespace

    from experiments.dalmuti_opportunity_expand import complete

    probe = {
        "actions": [2, 0, 1],
        "probabilities": [0.3, 0.2, 0.5],
        "ranks": [[3, 1], [2, 1], [1, 2]],
        "choices": ["a", "b", "c"],
    }
    assert complete(None, SimpleNamespace(deal=1, turn=3), probe) == ("a", 0)
