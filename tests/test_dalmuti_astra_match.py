import json

import pytest

from experiments.astra_options import validate
from experiments.dalmuti_astra_match import Player, analyze, build, deals
from vlm_rl.envs.dalmuti import DalmutiGame


def test_no_cross_table_action_or_private_state():
    items = [{"plan": {}, "state": {"legal": [a]}} for a in ["pass", "play 1"]]
    req = build("play", items)
    assert req["store"] is False
    assert "rules" in json.loads(req["input"])
    results = [{"id": i, "action": "play 1", "intent": "lead"} for i in range(2)]
    with pytest.raises(ValueError, match="illegal move"):
        validate("play", items, results, request=req)


def test_decision_history_survives_shrinking_batch_without_leaking_other_hands():
    class Stub:
        def get(self, kind, items, size):
            self.last = items
            return [
                {"action": x["state"]["legal"][0], "intent": str(i)}
                for i, x in enumerate(items)
            ]

    advisor = Stub()
    actor = Player(advisor, 9)
    tables = [DalmutiGame(6, seed=j) for j in range(2)]
    obs = [g.observe(g.turn) for g in tables]
    assert actor([0, 1], obs) == [0, 0]
    assert actor([1], obs[1:]) == [0]
    (row,) = advisor.last
    assert row["plan"]["previous_intent"] == "1"
    assert row["state"]["hand"] == ["J" if c == 13 else c for c in obs[1].hand]
    assert len(row["state"]["own_moves"]) == 1
    assert not {"hands", "seed", "ppo", "policy", "reward"} & row["state"].keys()


def test_deal_balance_and_paired_control_denominators():
    with pytest.raises(ValueError):
        deals(42, 5)
    assert [d[2] for d in deals(42, 12)] == list(range(6)) * 2
    games = [
        {"start": j, "astra": 1, "ppo": 3, "ppo_ranks": [3, 1]} for j in range(1, 7)
    ]
    report = analyze(games)
    assert report["astra"]["histogram"] == [6, 0, 0, 0, 0, 0]
    assert report["ppo_repeated"]["first_rate"] == 0.5
    assert report["places_gained_ci"] == [1, 1]
    assert report["first_rate_delta_ci"] == [0.5, 0.5]
    assert report["better_same_worse_vs_first_control"] == [6, 0, 0]
