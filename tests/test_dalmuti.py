from collections import Counter
from itertools import chain, combinations
from random import Random

import pytest
import torch

from experiments.dalmuti import ACTION_ID, DalmutiTransformer
from experiments.dalmuti_league import League, LeagueEnv
from play.dalmuti_server import Table, Tables
from vlm_rl.envs.dalmuti import (
    DECK,
    DECLARE,
    DECLINE,
    PASS,
    Action,
    DalmutiEnv,
    DalmutiGame,
    plays,
)
from vlm_rl.intervention import Plan, Sampling, Trigger
from vlm_rl.training import collect_batch


def choose(game, action):
    game.play(game.choices.index(action))


@pytest.mark.parametrize("players", range(4, 9))
def test_deck_cards_scores_and_successive_deals(players):
    assert Counter(DECK) == {**{i: i for i in range(1, 13)}, 13: 2}
    rng = Random(players)
    for seed in range(6):
        g = DalmutiGame(players, seed=seed, hands=3)
        assert [len(g.hands[s]) for s in g.order] == [
            80 // players + (i < 80 % players) for i in range(players)
        ]
        for _ in range(3 * (80 * players + 3)):
            assert len(g.choices) == len(set(g.choices))
            assert all(a in ACTION_ID for a in g.choices)
            number, scores, finish = g.hand_number, g.scores[:], g.finished[:]
            g.play(rng.randrange(len(g.choices)))
            pile = chain.from_iterable(e.action.cards for e in g.history)
            assert Counter(chain(chain.from_iterable(g.hands), pile)) == Counter(DECK)
            if g.hand_number != number or g.turn is None:
                order = g.order if g.turn is not None else g.finished
                assert list(order[: len(finish)]) == finish
                assert [g.scores[s] - scores[s] for s in order] == list(
                    reversed(range(players))
                )
            if g.turn is None:
                break
        assert not g.choices and g.hand_number == 3
        assert sum(g.scores) == 3 * players * (players - 1) // 2


def test_options_and_invalid_seats():
    for n, total in [(4, 57), (5, 68)]:
        g = DalmutiGame(n, seed=0, stripped=True, first_revolution=True)
        assert len(g.deck) == total and g.deck.count(13) == 2
        assert g.choices[0].kind != "tax"
    for config in [
        {"players": 3},
        {"players": 9},
        {"seat": 6},
        {"stripped": True},
        {"hands": 0},
    ]:
        with pytest.raises(ValueError):
            DalmutiEnv(**config)
    for invalid in [False, -1, len(g.choices)]:
        with pytest.raises(ValueError):
            g.play(invalid)


@pytest.mark.parametrize("table", [(), (13,), (6,), (9, 9), (8, 13), (12, 12, 13)])
def test_legal_sets_against_physical_card_combinations(table):
    hand = (1, 2, 2, 7, 7, 7, 8, 13, 13)
    valid = {PASS} if table else set()
    for n in range(1, len(hand) + 1):
        for cards in combinations(hand, n):
            if len(set(cards) - {13}) > 1:
                continue
            if table and (n != len(table) or cards[0] >= table[0]):
                continue
            valid.add(Action("play", cards))
    actual = plays(hand, table)
    assert set(actual) == valid and len(actual) == len(valid)


def test_tax_simultaneous_and_private_even_when_giving_jesters():
    g = DalmutiGame(seed=9)
    high, second, *_, low, last = g.order
    assert g.turn == high
    choose(g, DECLINE)
    before = g.hands[:]
    choose(g, Action("tax", (13, 13)))
    assert not g.history and not any(g.given) and g.hands == before
    assert g.turn == second and not g.observe(high).choices
    g.play(0)
    assert g.turn == high
    assert g.received[high] == before[last][:2]
    assert g.received[second] == before[low][:1]
    assert g.received[last] == (13, 13) and g.received[low] == before[second][:1]
    assert not g.observe(g.order[2]).given and not g.history


@pytest.mark.parametrize(
    "seed,reverse,first", [(4, False, False), (21, True, False), (21, True, True)]
)
def test_revolution(seed, reverse, first):
    g = DalmutiGame(seed=seed, first_revolution=first)
    order, hands = g.order, g.hands[:]
    choose(g, DECLARE)
    assert g.order == (order[::-1] if reverse else order)
    assert g.turn == g.order[0] and g.hands == hands and not any(g.given)


def position(hands):
    g = DalmutiGame(4, seed=0)
    g.order = (0, 1, 2, 3)
    g.hands = hands
    g._lead(0)
    return g


def test_reenter_after_pass():
    g = position([(11, 12), (1, 2), (8, 9), (7, 10)])
    for action in [Action("play", (11,)), PASS, Action("play", (8,)), PASS, PASS]:
        choose(g, action)
    assert g.turn == 1 and Action("play", (1,)) in g.choices


def test_all_remaining_players_can_beat_departing_leader():
    g = position([(9,), (10,), (11,), (1, 12)])
    for action in [Action("play", (9,)), PASS, PASS]:
        choose(g, action)
    assert g.turn == 3 and Action("play", (1,)) in g.choices
    choose(g, PASS)
    assert g.turn == 1 and not g.table and PASS not in g.choices


def test_snapshot_replay_and_score_delta():
    env = DalmutiEnv(hands=2)
    start = env.reset(19)
    snapshot = env.snapshot()

    def complete():
        steps = []
        while True:
            steps.append(env.step(0))
            if steps[-1].done:
                return steps

    path = complete()
    assert sum(x.reward for x in path) == path[-1].observation.scores[0]
    assert env.restore(snapshot) == start and complete() == path
    assert env.restore(snapshot, seed=42) == start
    with pytest.raises(ValueError):
        DalmutiEnv().restore(snapshot)


def test_frozen_league_and_branch_restore():
    policy = DalmutiTransformer()
    league = League(3)
    league.publish(0, policy)
    with torch.no_grad():
        policy.actor.bias.add_(1)
    assert torch.equal(league.models[0].actor.bias, torch.zeros_like(policy.actor.bias))
    assert not any(p.requires_grad for p in league.models[0].parameters())
    league.publish(1, policy)
    league.publish(2, policy)
    env = LeagueEnv(league, seat=2)
    obs = env.reset(123)
    saved = env.snapshot()
    lineup = env.lineup
    assert lineup[2] is None and set(lineup) == {None, 0, 1, 2}
    state = torch.get_rng_state()
    expected = env.step(0)
    env.reset(5)
    assert env.restore(saved) == obs
    assert env.lineup == lineup and env.step(0) == expected
    assert env.restore(saved, seed=321) == obs and env.lineup == lineup
    assert torch.equal(state, torch.get_rng_state())
    league.publish(3, policy)
    with pytest.raises(ValueError, match="expired"):
        env.restore(saved)


def test_transformer_masks_and_counterfactual_collection():
    policy = DalmutiTransformer().eval()
    env = DalmutiEnv()
    observations = [env.reset(i) for i in range(6)]
    x, ids = policy._inputs(observations)
    logits, value = policy((x, ids))
    assert x.shape == (6, 12, 18) and value.shape == (6,)
    assert (ids < 0).any() and torch.equal(torch.isneginf(logits), ids < 0)
    batch = collect_batch(
        env,
        policy,
        seeds=[21],
        horizon=600,
        update=0,
        trigger=Trigger(100, 1, (1,), metric="random", warmup_updates=0),
        guide=lambda req: Plan((0,)),
        sampling=Sampling(controls=1, evaluations=1, training=1),
    )
    branch = batch.branches[0]
    assert not branch.error and len(branch.guided) == 1
    assert branch.controls[0].steps[0].obs == branch.guided[0].obs
    assert branch.controls[0].terminated and -5 <= branch.advantage(1) <= 5


def test_table_privacy_and_watch():
    t = Table((), 4)
    assert t.describe(t.game.order[0])["turn"] is None
    api = Tables(())
    room = api.dispatch({"cmd": "new", "mode": "friends", "players": 8})
    assert "hands" not in room
    code = room["code"]
    guest = api.dispatch({"cmd": "join", "name": "guest", "code": code})
    start = api.dispatch({"cmd": "start", "code": code, "token": room["token"]})
    view = api.dispatch({"cmd": "view", "code": code, "token": guest["token"]})
    assert [i for i, h in enumerate(start["hands"]) if h is not None] == [0]
    assert [i for i, h in enumerate(view["hands"]) if h is not None] == [1]
    watch = api.dispatch({"cmd": "new", "mode": "watch", "players": 4})
    assert len(watch["hands"]) == 4 and all(watch["hands"]) and not watch["choices"]


def test_automatic_names_collision_and_rejoining_without_allocating_a_seat():
    api = Tables(())
    host = api.dispatch({"cmd": "new", "mode": "friends", "players": 6})
    code = host["code"]

    def join(name=""):
        return api.dispatch({"cmd": "join", "code": code, "name": name})

    assert host["names"][0] == "플레이어 1"
    assert join()["names"][1] == "플레이어 2"
    user = join("달토끼")
    other = join("달토끼")
    assert other["names"][3] == "달토끼 (2)"
    api.dispatch({"cmd": "leave", "code": code, "token": user["token"]})
    assert join("플레이어 1")["names"][2:4] == ["플레이어 1 (2)", "달토끼 (2)"]
    api.dispatch({"cmd": "start", "token": host["token"], "code": code})
    back = api.dispatch({"cmd": "join", "token": other["token"], "code": code})
    assert back["seat"] == 3 and back["names"][3] == "달토끼 (2)"
    with pytest.raises(ValueError):
        join("달토끼 (2)")
