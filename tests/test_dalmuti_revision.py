import json
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_prompt import review
from experiments.dalmuti_rehearsal import forward_kl
from experiments.dalmuti_retention import measure
from experiments.dalmuti_revision import (
    build,
    choose,
    lock_branch,
    pick,
    proposal,
    responses,
    stream,
    summarize,
)
from vlm_rl.envs.dalmuti import PASS, Action, DalmutiGame
from vlm_rl.rollout import Original, PolicyStep, Rollout


def test_revision_uses_only_locked_decision_and_completed_development_evidence():
    game = DalmutiGame(4, seed=91)
    while game.choices[0].kind != "play":
        game.play(0)
    steps = []
    for _ in range(2):
        obs = game.observe(game.turn)
        steps.append(PolicyStep(obs, 0, 0.0, -1.0, 7.0))
        game.play(0)
    original = Original(Rollout(tuple(steps), 0.0, False, True), (), 2)
    _, case = review(steps, 1)
    row = json.loads(json.dumps({"start": 0, "case": case, "episode": 0}))
    plan = {
        "b": 0,
        "first": case["trajectory"][0]["played"],
        "goal": "goal",
        "handoff": "ok",
        "abort": "abort",
    }
    locked, fixed = lock_branch(row, plan, original)
    assert locked["case"]["allowed_b"] == [0]
    assert locked["case"]["trajectory"] == row["case"]["trajectory"][:1]
    run = {
        "moves": [fixed["first"]],
        "responses": [],
        "status": "aborted",
        "evidence": "lost lead",
        "mean_score": 0.0,
        "snapshot": "private",
    }
    trial = {"plan": fixed, "runs": [run], "score": 0.0, "test": "private"}
    payload = proposal(locked["case"], [trial], 0.25)
    request = build("window", [payload])
    assert "private" not in request["input"]
    assert (
        "lost lead" in request["input"] and "autonomous_mean_score" in request["input"]
    )
    assert request["store"] is False
    row["case"]["trajectory"][0]["played"] = "bogus"
    with pytest.raises(ValueError, match="does not match"):
        lock_branch(row, plan, original)


def test_public_response_is_bounded_and_excludes_own_forced_passes():
    obs = SimpleNamespace(history=(), seat=0)
    end = SimpleNamespace(
        history=[SimpleNamespace(player=i % 2, action=PASS) for i in range(22)],
        last_player=2,
        trick_leader=3,
        sizes=(2, 3, 4, 5),
    )
    row = responses({"moves": [SimpleNamespace(obs=obs)], "end_observation": end})[0]
    assert row["recent"] == [(1, "pass")] * 8 and row["omitted"] == 3
    assert row["table_owner"] == 2 and row["opener"] == 3


def test_revisions_hold_out_seeds_and_freeze_choice_before_validation():
    for stage in range(1, 6):
        assert stream(stage) > stream(stage - 1) + 2**21 + 100 * 16
    trials = [
        {"score": s, "plan": {"first": a}}
        for s, a in [(0.2, "pass"), (0.5, "play 3"), (0.5, "pass")]
    ]
    idx = pick(trials)
    assert idx == 1
    row = {
        "trials": trials,
        "selected": idx,
        "test_control": {"score": 0.25, "first_rate": 0.0},
        "test": [{"score": s, "first_rate": 0.0} for s in (0.3, 0.1, 0.8)],
    }
    report = summarize([row])
    assert report["picked_vs_first"]["delta"] == pytest.approx(-0.2)
    assert report["last_vs_first"]["delta"] == pytest.approx(0.5)


def test_sampling_stratifies_only_before_first_finish():
    def case(n, finished):
        obs = {
            "order": list(range(n)),
            "finished": finished,
            "legal_actions": ["pass", "play 3"],
        }
        return {"case": {"trajectory": [obs]}}

    cases = [case(n, done) for n in range(4, 9) for done in ([], [1], [])]
    plans = [{"b": 0}] * len(cases)
    idx = choose(cases, plans, 1, 42, [3])
    assert len(idx) == 5 and idx[0] == 3
    assert not {2, 5, 8, 11, 14}.intersection(idx)
    with pytest.raises(ValueError, match="ineligible"):
        choose(cases, plans, 1, 42, [2])


def test_rehearsal_penalty_has_no_old_or_padding_gradient():
    q = torch.tensor([[0.0, 0.0, -torch.inf], [0.0, 0.0, 0.0]], requires_grad=True)
    p = torch.tensor([[0.8, 0.2, 0.0], [0.4, 0.3, 0.3]], requires_grad=True)
    loss = forward_kl(p, q)
    assert loss.isfinite() and loss > 0
    loss.backward()
    assert p.grad is None and q.grad[0, 2] == 0
    assert torch.isfinite(q.grad).all() and q.grad[0, 0] < 0
    assert forward_kl(q.softmax(1), q).item() == pytest.approx(0.0)


def test_retention_ignores_forced_passes_and_compares_legal_actions(monkeypatch):
    play = Action("play", (2,))
    steps = tuple(
        PolicyStep(SimpleNamespace(choices=c), 0, 0.0, 0.0, 0.0)
        for c in ((PASS,), (PASS, play), (play, play))
    )
    paths = [Rollout(steps, 0.0, True, False)]
    monkeypatch.setattr(
        "experiments.dalmuti_retention.probabilities",
        lambda policy, obs: policy[: len(obs)],
    )
    ref = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    cur = torch.tensor([[0.1, 0.9], [0.2, 0.8]])
    report = measure(paths, ref, {"old": ref, "new": cur})
    assert report["decisions"] == 2 and report["optional_passes"] == 1
    assert report["models"]["old"]["kl_nats"] == 0.0
    stats = report["models"]["new"]
    assert stats["pass_kl"] > 0 and stats["other_kl"] == 0
    assert stats["top1_agreement"] == 0.5 and stats[
        "pass_probability"
    ] == pytest.approx(0.1)


def test_compute_actual_scores_with_mixed_terminal_and_continued_executions(
    monkeypatch,
):
    from experiments import dalmuti_revision as rev

    obs = SimpleNamespace(order=(0, 1, 2, 3), choices=[PASS])

    def record(end, reward):
        return {
            "moves": [SimpleNamespace(obs=obs, action=0, reward=reward)],
            "checks": [{"status": "aborted", "evidence": "lost"}],
            "end": end,
        }

    def records(*args, repeats, seed_base):
        assert repeats == 2 and seed_base == stream(0)
        return [record(None, 3), record("suffix", 0)]

    monkeypatch.setattr(rev, "execute", records)
    monkeypatch.setattr(rev, "responses", lambda rec: [])
    monkeypatch.setattr(rev, "LeagueDecisionEnv", lambda pool, players: None)
    draws = iter([3, 1, 0, 0])
    monkeypatch.setattr(rev, "finish", lambda env, state, model, seed: next(draws))
    (result,) = rev.run_round(None, None, None, None, [{}], None, 0, 2, 4)
    assert result["score"] == pytest.approx((1 + 1 / 3) / 2)
    assert result["first_rate"] == pytest.approx((1 + 0.25) / 2)
    assert result["runs"][0]["returns"] == [3]
    assert result["runs"][1]["returns"] == [3, 1, 0, 0]
