import json
from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from experiments.astra_options import strategy_payload
from experiments.dalmuti_astra import plans
from experiments.dalmuti_prompt import (
    CONTEXT,
    body,
    cards,
    memory,
    name,
    observe,
    review,
)
from vlm_rl.context import StrategyContext
from vlm_rl.envs.dalmuti import DECLARE, JESTER, DalmutiGame
from vlm_rl.rollout import PolicyStep


@pytest.mark.parametrize(
    ("players", "stripped"), [(n, False) for n in range(4, 9)] + [(4, True), (5, True)]
)
def test_memory_matches_public_history_and_physical_cards(players, stripped):
    game = DalmutiGame(players, seed=93, hands=2, stripped=stripped)
    rng = Random(815)
    while game.turn is not None:
        o = game.observe(game.turn)
        m = memory(o)
        # Ground truth from the simulator is used in the test only.
        others = Counter(
            r for seat, hand in enumerate(game.hands) if seat != game.turn for r in hand
        )
        played = Counter(
            r for e in o.history if e.action.kind == "play" for r in e.action.cards
        )
        assert m["others_by_rank"] == [others[r] for r in range(1, 14)]
        assert m["played_by_rank"] == [played[r] for r in range(1, 14)]
        for seat in range(players):
            events = [e.action for e in o.history if e.player == seat]
            assert m["sets_by_seat"][seat] == [
                cards(a.cards) for a in events if a.kind == "play"
            ]
            assert sum(m["passes_by_size"][seat].values()) == sum(
                a.kind == "pass" for a in events
            )
        assert len(observe(o)["recent"]) <= players
        if stripped:
            assert observe(o)["max_rank"] == players + 6
        game.play(rng.randrange(len(game.choices)))


def test_jester_counts_once_and_pass_is_tagged_by_the_physical_width():
    # Find a legal opening with one J, followed by a pass and another decision.
    for seed in range(100):
        game = DalmutiGame(4, seed=seed)
        while game.choices[0].kind != "play":
            game.play(0)
        move = next(
            (
                a
                for a in game.choices
                if len(a.cards) == 2 and a.cards[0] != JESTER and a.cards[-1] == JESTER
            ),
            None,
        )
        if move:
            break
    assert move
    leader = game.turn
    before = game.observe(leader)
    game.play(game.choices.index(move))
    passing = game.turn
    game.play(0)
    current = game.observe(game.turn)
    row = CONTEXT.handoff(current, [name(move)])
    m = row["memory"]
    assert memory(before)["played_by_rank"][-1] == 0
    assert m["played_by_rank"][-1] == 1
    assert m["played_by_rank"][move.cards[0] - 1] == 1
    assert m["sets_by_seat"][leader] == [[move.cards[0], "J"]]
    assert m["passes_by_size"][passing] == {"2": 1}
    assert row["legal"] == [name(a) for a in current.choices]
    assert "ppo" not in row and "value" not in row


def test_no_backtracking_into_hidden_exchange_or_other_deal():
    game = DalmutiGame(4, seed=42)
    if DECLARE in game.choices:
        game.play(0)
    before = game.observe(game.turn)
    assert before.choices[0].kind == "tax"
    game.play(0)
    game.play(0)
    after = game.observe(game.turn)
    assert before.seat == after.seat and after.received
    for previous in (before, replace(after, hand_number=0)):
        steps = [PolicyStep(o, 0, 0, 0, 0) for o in (previous, after)]
        w, case = review(steps, 1)
        assert w.start == 1 and case["allowed_b"] == [0]
        assert case["trajectory"][0]["received"] == cards(after.received)


def test_review_payload_excludes_diagnostics_outcomes_and_later_steps():
    game = DalmutiGame(4, seed=32)
    while game.choices[0].kind != "play":
        game.play(0)
    o = game.observe(game.turn)
    step = PolicyStep(o, 0, 12345678, -12345678, 98765432)
    _, case = review([step, None], 0)
    _, changed = review([replace(step, reward=1, value=2, log_prob=3)], 0)
    assert case == changed

    class Capture:
        def get(self, kind, items, size):
            req = body(kind, items)
            assert "diagnostics" not in req["input"]
            assert "12345678" not in req["input"] and "98765432" not in req["input"]
            assert "entropy" not in req["instructions"]
            return json.loads(req["input"])["cases"]

    (result,) = plans(Capture(), [{"case": case, "diagnostics": {"policy": "private"}}])
    assert set(result) == {"id", "trajectory", "candidate", "allowed_b"}
    (row,) = result["trajectory"]
    assert set(row).isdisjoint({"value", "ppo", "r", "log_prob", "signals", "history"})
    assert row["legal_actions"] == [name(a) for a in o.choices]
    assert row["played"] == name(o.choices[0])


def test_another_environment_can_supply_only_bounded_observable_evidence():
    ctx = StrategyContext(
        observe=lambda o: {"position": o[0]},
        memory=lambda o: {"visited": o[1]},
        actions=lambda o: {5: "left", 9: "right"},
    )
    steps = [
        None,
        PolicyStep((1, 10), 5, 0, 0, 1),
        PolicyStep((2, 11), 9, 0, 0, 2),
        None,
    ]
    window, case = ctx.review(steps, 2)
    assert window.absolute(0) == 1
    assert case["allowed_b"] == [0, 1]
    req = strategy_payload("window", [case], rules="Reach the exit.")
    assert "Dalmuti" not in str(req)
    assert [r["played"] for r in case["trajectory"]] == ["left", "right"]
    assert ctx.handoff((3, 12), ["left"]) == {
        "position": 3,
        "memory": {"visited": 12},
        "legal": ["left", "right"],
        "guided_moves": ["left"],
    }


def test_terminal_assessment_observes_the_end_without_requesting_more_moves():
    from experiments.astra_options import validate

    game = DalmutiGame(4, seed=55)
    while game.turn is not None:
        game.play(0)
    terminal = game.observe(0)
    assert not terminal.choices
    state = CONTEXT.assessment(terminal, ["play 1"], "terminal")
    assert state["finished"] == terminal.finished
    assert set(state).isdisjoint({"r", "reward", "value", "legal", "legal_actions"})
    items = [{"plan": {"goal": "finish first"}, "state": state}]
    request = body("assess", items)
    assert json.loads(request["input"])["observations"][0]["stop"] == "terminal"
    verdict = {
        "id": 0,
        "status": "achieved",
        "evidence": "Final order",
        "rationale": "Finished first.",
    }
    validate("assess", items, [verdict], request=request)
    for invalid in [dict(verdict, action="pass"), dict(verdict, status="continue")]:
        with pytest.raises(ValueError):
            validate("assess", items, [invalid], request=request)
