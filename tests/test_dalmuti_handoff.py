import json
from types import SimpleNamespace

import pytest

from experiments import dalmuti_handoff as review
from experiments.astra_cost import cost, report
from experiments.astra_options import MODEL, Advisor, ask, validate
from vlm_rl.envs.dalmuti import PASS

ITEM = {
    "plan": {"goal": "save a pair"},
    "state": {"root": {"legal": ["play 2"]}, "handoff": {"legal": ["pass"]}},
}
ANSWER = {
    "id": 0,
    "decision": "extend",
    "action": "pass",
    "evidence": "still paired",
    "hypothesis": "wait",
    "goal_status": "partial",
    "opportunity_used": "mixed",
    "goal": "keep pair",
    "handoff": "lead",
    "abort": "pair broken",
}


@pytest.mark.parametrize(
    ("decision", "action", "valid"),
    [
        ("extend", "pass", True),
        ("extend", "play 2", False),
        ("revise", "play 2", True),
        ("revise", "pass", False),
        ("keep", "pass", False),
        ("gather_more", "pass", False),
    ],
)
def test_validate_review_restarts_at_correct_legal_state(decision, action, valid):
    request = review.build("review", [ITEM])
    assert not request["store"] and "Dalmuti" in request["input"]
    answer = dict(ANSWER, decision=decision, action=action)
    if valid:
        assert validate("review", [ITEM], [answer], request=request)
    else:
        with pytest.raises(ValueError):
            validate("review", [ITEM], [answer], request=request)


def test_log_usage_with_cache_and_replay_without_new_spend(tmp_path):
    details = SimpleNamespace(
        cached_tokens=500,
        cache_write_tokens=300,
        cache_write_tokens_details=SimpleNamespace(ttl_12h_tokens=100),
    )
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=100, input_tokens_details=details
    )
    response = SimpleNamespace(
        status="completed",
        usage=usage,
        output_text=json.dumps({"results": [ANSWER]}),
        service_tier="default",
    )
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: response))
    row = ask(client, "review", [ITEM], build=review.build)
    path = tmp_path / "api.jsonl"
    path.write_text(json.dumps(row) + "\n")
    totals = report(path, 1)
    assert totals["total"]["estimated_usd"] == pytest.approx(
        (200 * 8 + 500 * 0.4 + 200 * 10 + 100 * 20 + 100 * 40) / 1e6
    )
    assert totals["total"]["unknown_cache"] == 0
    cached = Advisor(path, 0, build=review.build)
    assert cached.get("review", [ITEM], 1)[0]["action"] == "pass"
    assert cached.client is None


def test_legacy_cost_reports_missing_breakdown_or_missing_usage():
    old = {"model": MODEL, "input_tokens": 244293, "output_tokens": 26698}
    summary = cost([old, {"error": "timeout"}])
    assert summary["missing_usage"] == 1 and summary["unknown_cache"] == 1
    assert summary["estimated_usd"] == pytest.approx(3.022264)
    with pytest.raises(ValueError):
        cost([dict(old, cached_tokens=300000)])
    with pytest.raises(ValueError):
        cost([dict(old, service_tier="priority")])


def test_review_bounds_public_history_and_drops_secrets():
    before = SimpleNamespace(history=(), choices=(PASS,), secret="private")
    after = SimpleNamespace(
        history=[SimpleNamespace(action=PASS, player=1)] * 15,
        table=(13,),
        trick_leader=0,
        sizes=(5, 1, 2, 3),
        finished=(),
    )
    step = review.transition(before, 0, after)
    assert step["omitted"] == 6 and len(step["public_after"]) == 8
    assert step["next_table"] == ["J"]
    rows = [
        {
            "score": 0.5,
            "place": 2,
            "steps": [dict(step, move=f"play {i}"), step, {"private": "secret"}],
            "snapshot": "private",
        }
        for i in range(20)
    ]
    summary = review.trace_summary(rows)
    assert len(summary["examples"]) == 2 and len(summary["first_counts"]) == 12
    assert summary["other_first"] == 8 and "private" not in json.dumps(summary)


def test_additional_evidence_doubles_both_arms_once_and_stops():
    seeds = []

    class Case:
        case = 81

        def __init__(self):
            self.record = {"repeat": 0, "end": "snap"}

        def compare(self, model, pool, n, seed):
            seeds.extend(range(seed, seed + n))
            return [1] * n, [2] * n

        def request(self, base, post, extra=False):
            assert len(base) == len(post) == (8 if extra else 4)
            return {"extra": extra}

    class RequestMore:
        def get(self, kind, items, size):
            assert kind == "review"
            return [{"decision": "gather_more"}]

    (result,) = review.review([Case()], None, None, RequestMore(), 4)
    assert len(result["reviews"]) == 2 and result["packet"]["extra"]
    assert len(set(seeds)) == 8


def test_extension_preserves_prefix_and_revise_resets_it():
    rec = {
        "moves": [SimpleNamespace(obs="first", reward=1)],
        "end": "snapshot",
        "end_observation": "after",
    }
    trial = review.Trial(2, "root", rec)
    assert trial.restart({"decision": "extend"}) == ("snapshot", "after", 1)
    assert trial.restart({"decision": "revise"}) == ("root", "first", 0)
    rec["end"] = None
    with pytest.raises(ValueError):
        trial.restart({"decision": "extend"})


def test_explicit_mode_disables_remote_writes_without_changing_proposal():
    req = review.build_uncached("review", [ITEM])
    assert req.pop("prompt_cache_options") == {"mode": "explicit"}
    assert req == review.build("review", [ITEM])


def test_terminal_is_one_observation_and_never_extended(monkeypatch):
    rec = {
        "moves": [SimpleNamespace(reward=3)],
        "end": None,
        "end_observation": SimpleNamespace(order=(0, 1, 2, 3)),
    }
    trial = review.Trial(1, "root", rec)
    monkeypatch.setattr(
        review, "simulate", lambda env, model, state, seed: {"score": 0.0, "place": 4}
    )
    base, post = trial.compare(None, None, 8, 21)
    assert len(base) == 8 and post == [{"score": 1.0, "steps": [], "place": 1}]
    item = {
        "plan": ITEM["plan"],
        "state": {"root": ITEM["state"]["root"], "handoff": {"legal": []}},
    }
    with pytest.raises(ValueError):
        validate("review", [item], [ANSWER], request=review.build("review", [item]))
