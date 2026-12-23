import torch

from experiments.dalmuti import ACTION_ID, ACTIONS
from experiments.dalmuti_rarity import SIZES, opportunities, shortlist, windows
from vlm_rl.envs.dalmuti import Action, plays


def test_twelve_twelves_are_one_opportunity_even_with_multiple_large_plays():
    hand = (4,) + (12,) * 12
    choices = plays(hand, ())
    bundle = ACTION_ID[Action("play", (12,) * 12)]
    single = ACTION_ID[Action("play", (12,))]
    legal = torch.zeros((2, len(ACTIONS)), dtype=torch.bool)
    legal[:, [ACTION_ID[a] for a in choices]] = True
    assert legal[:, bundle].all()
    assert opportunities(legal, torch.tensor([bundle, single]), SIZES >= 4) == {
        "available": 2,
        "chosen": 1,
    }
    assert Action("play", (12,) * 12) not in plays(hand, (10,))


def test_windows_cannot_bridge_a_terminal_move():
    assert windows(torch.tensor([0, 0, 1, 1, 1, 2]), 3).tolist() == [[2, 3, 4]]
    assert windows(torch.tensor([0, 0]), 4).shape == (0, 4)


def test_rare_action_survives_common_states_and_shared_picks_do_not_spend_twice():
    states = torch.tensor([4, 3, 2, 1])
    event = torch.tensor([0, 1, 2, 3])
    assert shortlist([states, event], 2).tolist() == [True, False, False, True]
    assert shortlist([event, event], 2).tolist() == [False, False, True, True]
    assert not shortlist([states, event], 0).any()
