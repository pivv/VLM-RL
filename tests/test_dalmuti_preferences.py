from experiments.dalmuti_preferences import aggregate, indicators
from vlm_rl.envs.dalmuti import JESTER as J


def test_max_rank_and_largest_set_are_separate_opportunities():
    d = dict(indicators((10, 10, 10, 11, 12), (), (12,)))
    assert d["lead.highest"] and d["lead.small_twelve"]
    assert not d["lead.largest"] and "lead.max_for_rank" not in d
    d = dict(indicators((10, 10, 11), (), (10, 10)))
    assert not d["lead.highest"] and d["lead.ten_over_eleven"]
    assert d["lead.largest"] and d["lead.max_for_rank"]


def test_optional_wild_and_extended_move_are_distinct():
    hand = (12,) * 5 + (J,)
    d = dict(indicators(hand, (), (12,) * 4))
    assert not d["lead.optional_joker"] and not d["lead.extend_with_joker"]
    assert not d["lead.big_max"] and d["lead.big_four_five"]
    assert not d["lead.finish_if_possible"]
    d = dict(indicators(hand, (), hand))
    assert d["lead.extend_with_joker"] and d["lead.big_max"]
    assert "lead.optional_joker" not in d
    assert d["lead.five_twelves_and_joker"] and d["lead.finish_if_possible"]


def test_response_pass_is_an_option_but_forced_size_is_not():
    hand = (7, 9, J)
    table = (10, 10)
    d = dict(indicators(hand, table, (9, J)))
    assert d["response.joker_or_pass"] and "response.optional_joker" not in d
    assert d["response.highest"] and not any(k.startswith("lead.") for k in d)
    d = dict(indicators((7, 7, 9, J), table, (7, J)))
    assert d["response.optional_joker"] and d["response.natural_alternative"]
    rates = aggregate([(hand, table, ()), (hand, table, (7, J))])["rates"]
    assert rates["response.joker_or_pass"]["rate"] == 0.5
    assert rates["response.pass"]["rate"] == 0.5


def test_lone_joker_is_not_a_numeric_thirteen():
    d = dict(indicators((10, 11, J), (), (J,)))
    assert d["lead.joker_alone"] and not d["lead.highest"]
    assert "lead.optional_joker" not in d
    assert "lead.highest" not in dict(indicators((12, J), (), (12,)))


def test_four_is_total_and_joker_head_only_competes_within_that_total():
    from types import SimpleNamespace

    import torch

    from experiments.dalmuti_factors import ConditionalActor, action_paths
    from vlm_rl.envs.dalmuti import plays

    actor = ConditionalActor(1, "balanced")
    for natural, expected in [(3, [1.0]), (4, [0.75, 0.25])]:
        choices = plays((12,) * natural + (J,), ())
        tree = action_paths(
            [SimpleNamespace(choices=choices)], "rank-first", len(choices), "cpu"
        )
        with torch.no_grad():
            actor.heads.bias[29] = torch.tensor(3.0).log()
        logs = actor.log_conditionals(
            torch.zeros(1, 1, 1), torch.zeros(1, len(choices)), tree
        )
        ids = [i for i, c in enumerate(choices) if len(c.cards) == 4]
        assert all(tree.components[0, i, 2] == 14 + 4 for i in ids)
        probs = logs[0, ids, 3].exp()
        torch.testing.assert_close(probs, torch.tensor(expected))
        assert tree.components[0, ids[-1], 3] == 29 + 1
        if natural == 4:
            # Four natural cards with a joker is a five-card play.
            i = next(i for i, c in enumerate(choices) if len(c.cards) == 5)
            assert tree.components[0, i].tolist() == [1, 1 + 12, 14 + 5, 29 + 1]
