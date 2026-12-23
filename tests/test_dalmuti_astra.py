import json

import pytest
import torch

from experiments.astra_options import Advisor, digest, validate
from experiments.dalmuti_astra import (
    body,
    branch_metrics,
    execute,
    label_training,
    plans,
    verify_group,
)
from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_audit import name
from experiments.dalmuti_compare import collect
from experiments.dalmuti_league import League

PLAN = {
    "b": 0,
    "first": "play 1",
    "evidence": "An opponent has one card.",
    "goal": "Regain initiative with a pair intact.",
    "rationale": "The single costs the highest card but blocks an opposing finish.",
    "handoff": "Our turn to lead with a pair available.",
    "abort": "The pair has been broken before regaining the lead.",
}


def test_first_plan_replays_from_public_window_without_network(tmp_path):
    case = {"allowed_b": [0], "trajectory": [{"legal_actions": ["play 1", "pass"]}]}
    items = [case]
    request = body("window", items)
    assert request["store"] is False
    assert "Dalmuti" in request["input"]
    assert "blackjack" not in request["instructions"].lower()
    row = PLAN
    log = {
        "kind": "window",
        "items": items,
        "payload_hash": digest(request),
        "results": [{"id": 0, **row}],
    }
    path = tmp_path / "log"
    path.write_text(json.dumps(log))
    client = Advisor(path, 0, build=body)
    assert plans(client, [{"case": case}]) == [row]
    assert client.client is None
    case["candidate"] = 0
    with pytest.raises(RuntimeError, match="no calls"):
        plans(client, [{"case": case}])


@pytest.mark.parametrize("key", ["evidence", "goal", "rationale", "handoff", "abort"])
def test_explained_plans_require_a_nonempty_strategy(key):
    items = [{"allowed_b": [0], "trajectory": [{"legal_actions": ["play 1"]}]}]
    request = body("window", items)
    result = {"id": 0, **PLAN, key: "  "}
    with pytest.raises(ValueError, match="empty"):
        validate("window", items, [result], request=request)
    del result[key]
    with pytest.raises(ValueError, match="missing"):
        validate("window", items, [result], request=request)


@pytest.mark.parametrize(
    ("status", "action"),
    [
        ("achieved", "pass"),
        ("aborted", "pass"),
        ("continue", None),
        ("continue", "play 7"),
        ("unknown", None),
    ],
)
def test_execution_decision_must_match_its_status_and_specific_row(status, action):
    items = [{"plan": PLAN, "state": {"legal": [a]}} for a in ("pass", "play 7")]
    request = body("execute", items)
    result = {
        "id": 0,
        "evidence": "The table is occupied.",
        "status": status,
        "action": action,
        "rationale": "Keep the pair.",
    }
    second = dict(result, id=1, status="continue", action="play 7")
    with pytest.raises(ValueError):
        validate("execute", items, [result, second], request=request)


def test_release_before_sample_and_validation_separation(tmp_path):
    class Release:
        def get(self, kind, items, size):
            assert kind == "execute"
            assert "blackjack" not in body(kind, items)["instructions"].lower()
            assert all(
                "memory" in x["state"]
                and set(x["state"]).isdisjoint(
                    {"snapshot", "r", "ppo", "value", "diagnostics"}
                )
                for x in items
            )
            assert all(x["plan"] == plan for x in items)
            return [
                {
                    "action": None,
                    "status": status,
                    "evidence": "The lead changed.",
                    "rationale": "Check the agreed condition.",
                }
                for status in ("achieved", "aborted")
            ]

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(781)
        model = TableAttention("split", 16, 2).eval()
        pool = League()
        pool.publish(0, model)
        ckpt = tmp_path / "model.pt"
        torch.save(
            {
                "attention": model.config,
                "model": model.state_dict(),
                "league": pool.state(10),
            },
            ckpt,
        )
        paths = collect(model, 300, 1, skip_passes=True, league=pool, save_states=True)
        original = paths[0]
        obs = original.rollout.steps[1].obs
        cases = [{"episode": 0, "start": 1, "case": {"allowed_b": [0]}}]
        plan = {
            **PLAN,
            "first": name(obs.choices[0]),
        }
        # No rollout-policy inference is necessary to decide whether to release.
        records = execute(None, pool, paths, cases, [plan], Release())
        assert [x["repeat"] for x in records] == [0, 1]
        assert [x["stop"] for x in records] == ["achieved", "aborted"]
        assert [x["goal_achieved"] for x in records] == [True, False]
        for x in records:
            assert len(x["moves"]) == 1
            assert x["checks"][0]["after_moves"] == 1
            assert x["checks"][0]["status"] == x["stop"]
            assert x["moves"][0].obs == obs
        ((row, branch),) = verify_group(
            (ckpt, [(0, original.snapshots[1], records)], 2)
        )
        assert len(branch.training) == 1 and len(branch.evaluations) == 2
        assert len(branch.controls) == 2 and len(row["runs"]) == 2
        assert row["runs"][0]["checks"] == records[0]["checks"]
        label_training([row], [branch], "goal")
        assert row["imitation_weight"] == 1
        assert branch.goal_achieved is True
        assert branch.advantage(1.0) == row["runs"][0]["gain"]
        assert branch.training[0].steps[0].obs != obs
        assert branch.training[0].terminated

        class Continue:
            def get(self, kind, items, size):
                if kind == "assess":
                    assert all(x["state"]["stop"] == "cap" for x in items)
                    assert all("legal" not in x["state"] for x in items)
                    assert all(len(x["state"]["guided_moves"]) == 2 for x in items)
                    return [
                        {
                            "status": status,
                            "evidence": "The table is occupied.",
                            "rationale": "The original test requires initiative.",
                        }
                        for status in ("not_achieved", "uncertain")
                    ]
                return [
                    {
                        "action": item["state"]["legal"][0],
                        "status": "continue",
                        "evidence": "Still following.",
                        "rationale": "Keep the pair.",
                    }
                    for item in items
                ]

        limited = execute(None, pool, paths, cases, [plan], Continue(), cap=2)
        assert [x["goal_achieved"] for x in limited] == [False, None]
        for x in limited:
            assert x["stop"] == "cap" and len(x["moves"]) == 2
            assert x["checks"][-1]["after_moves"] == 2
            assert x["checks"][0]["status"] == "continue"
            assert x["checks"][0]["rationale"] == "Keep the pair."
    finally:
        torch.set_num_threads(threads)


def test_validation_cannot_select_the_training_examples():
    def row(gains):
        return {
            "players": 4,
            "original": "pass",
            "can_win": True,
            "first_only": [1],
            "runs": [
                {
                    "gain": g,
                    "guided": [1 + g],
                    "control": [1],
                    "stop": "release",
                    "moves": ["play 3"],
                }
                for g in gains
            ],
        }

    stats = branch_metrics([row([1, -1]), row([0, 1])])
    assert stats["selected_for_imitation"]["deals"] == 1
    assert stats["selected_validation"]["delta"][0] == pytest.approx(-1 / 3)

    rows = [row([1, -1]), row([-1, 1])]
    for i, item in enumerate(rows):
        item["runs"][0]["goal_achieved"] = bool(i)
        item["runs"][1]["goal_achieved"] = not bool(i)
        item["imitation_mode"] = "goal"
        item["imitation_weight"] = float(i)
    stats = branch_metrics(rows)
    assert stats["goal_checks"]["achieved_nonpositive"] == 1
    assert stats["goal_checks"]["positive_without_confirmed_goal"] == 1
    assert stats["selected_validation"]["delta"][0] == pytest.approx(1 / 3)
    assert stats["validation_by_selection"]["goal_reward"]["deals"] == 0
