from types import SimpleNamespace

import numpy as np
import pytest

from experiments import astra_options
from experiments.astra_handoff import Simulation
from experiments.astra_options import Advisor, validate
from experiments.blackjack_prompt import public_state
from experiments.option_window import local
from vlm_rl.context import Window
from vlm_rl.envs.blackjack import SPLIT, STAND, Blackjack


def test_long_observation_stream_only_materializes_window():
    seen = []

    def render(i):
        seen.append(i)
        return i

    trajectory = range(1000000)
    window = Window.around(len(trajectory), 750000, before=2, after=1)
    assert window.extract(trajectory, render) == [749998, 749999, 750000, 750001]
    assert len(seen) == 4 and window.absolute(window.candidate) == 750000
    for b in (-1, 4, True):
        with pytest.raises(ValueError):
            window.absolute(b)
    assert Window.around(2, 0, before=10, after=0).start == 0
    assert Window.around(2, 1, before=0, after=10).stop == 2


def test_observations_outside_window_and_codebook_are_not_sent():
    obs = Blackjack().reset(938)
    step = {
        "state": public_state(obs),
        "action": "stand",
        "reward": 0,
        "optimal": "secret",
    }
    w, x = local(
        {"candidate": 2, "trajectory": [None, step, step, step, None]},
        {"relative_entropy": 0.2},
    )
    assert x["candidate"] == 1 and w.absolute(0) == 1
    assert x["clipped_left"] and x["clipped_right"]
    assert "secret" not in str(x)
    with pytest.raises(ValueError):
        validate(
            "window",
            [x],
            [{"id": 0, "b": 3, "first": "stand", "goal": "x", "handoff": "y"}],
        )


def test_invalid_executor_decision_is_rejected():
    item = {"state": {"legal": ["stand", "hit"]}}
    for move, flag in [("split", False), ("hit", 1)]:
        with pytest.raises(ValueError):
            validate("execute", [item], [{"id": 0, "action": move, "release": flag}])


def test_call_budget_is_enforced_before_submitting(tmp_path, monkeypatch):
    requests = []

    def fake(client, kind, items):
        requests.append(items)
        return {"error": "stop"}

    monkeypatch.setattr(astra_options, "ask", fake)
    advisor = Advisor(tmp_path / "simulated", 1)
    advisor.client = object()
    with pytest.raises(RuntimeError):
        advisor.get("execute", [{"i": i} for i in range(10)], 2)
    assert len(requests) == 1
    assert advisor.calls == 1


def test_model_handoff_before_move_is_permanent_and_ppo_finishes():
    calls = []

    def decide(kind, items, size):
        calls.append(kind)
        assert items[0]["state"]["ppo"] == "stand"
        return [{"release": True, "action": "hit"}]

    # The first move splits eights, so a second hand must still be played.
    sim = object.__new__(Simulation)
    sim.plans = [{"first": "split", "goal": "x", "handoff": "y"}]
    sim.start = [Blackjack().reset(938)]
    sim.n = sim.repeats = 1
    sim.proposals = lambda envs, ids, depth: [STAND] * len(ids)
    moves, k, unused = sim.guided(SimpleNamespace(get=decide))
    assert moves == [[SPLIT]] and k.tolist() == [1]
    assert calls == ["execute"] and np.isnan(unused[0])
    returns, n = sim.arm(moves, k)
    assert n.tolist() == [3] and np.isfinite(returns[0])
    assert calls == ["execute"]


def test_local_plan_cache_has_complete_legal_replays_without_network():
    from pathlib import Path

    from experiments.astra_options import full_comparison
    from experiments.astra_selected import read_log
    from experiments.option_window import local_plans

    root = Path("docs/blackjack/handoff")
    advisor = Advisor(root / "requests.jsonl", 0)
    paths = read_log(root / "paths.jsonl")
    planned = local_plans(advisor, paths)
    assert len(planned) == len(paths) == 120
    assert [(x["b"], x["first"]) for x in planned] == [
        (x["b"], x["first"]) for x in full_comparison(advisor, paths)
    ]
    for path, plan in zip(paths, planned, strict=True):
        assert abs(path["candidate"] - plan["b"]) <= 1
        assert plan["first"] in path["trajectory"][plan["b"]]["state"]["legal_actions"]
    assert advisor.client is None
