import json

import pytest
import torch

from experiments.astra_options import validate
from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_league import League
from experiments.dalmuti_plan_audit import preview, review_queue
from experiments.dalmuti_plans import (
    Branch,
    archive,
    choose_methods,
    compare,
    decisions,
    options,
    play,
    train_and_predict,
    validation_branches,
)
from vlm_rl.planning import OptionPlanner, choose_option, review_level


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def table():
    torch.manual_seed(31)
    model = TableAttention(
        "split", 16, 2, play_features=True, seat_features=True
    ).eval()
    league = League()
    league.publish(0, model)
    path = archive(model, league, 1)[0]
    t = next(i for i in decisions(path) if i >= 2 and i + 3 < len(path.rollout.steps))
    return model, league, path, t


def test_terminal_score_is_separate_from_continuation_and_detached():
    torch.manual_seed(41)
    z = torch.randn(24, 4, requires_grad=True)
    actions = torch.randn(24, 3)
    done = torch.arange(24) % 2 == 0
    target = z.detach().clone()
    target[done] = torch.nan
    model = OptionPlanner(4, 3)
    model.fit(z, actions, target, done, torch.arange(24) // 2, done.float())
    pred = model(z, actions)
    assert pred.shape == (5, 24)
    assert not pred.requires_grad and z.grad is None
    torch.testing.assert_close(pred.mean(0), model.world(z, actions).terminal)
    restored = OptionPlanner(4, 3)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(pred, restored(z, actions))


def test_horizon_selection_measures_relative_gain_and_prefers_ppo_on_tie():
    short = torch.tensor([[0.6, 0.7, 0.6], [0.4, 0.4, 0.3], [0.0, 0.0, 0.5]])
    long = torch.tensor([[0.0, 0.1, 0.2], [0.3, 0.3, 0.1], [0.0, 0.5, 0.4]])
    assert choose_option(short, long).tolist() == [4, 0, 2]


def test_tactical_and_strategic_review_are_separately_budgeted(table):
    _, _, path, t = table
    flat = torch.full((2, 4), 0.5)
    disputed = torch.tensor([[0.5, 0.3, 0.5, 0.5], [0.5, 0.8, 0.5, 0.5]])
    strong = flat.clone()
    strong[:, 2] += 0.1
    assert review_level(disputed, strong)[0] == "none"
    estimates = {}
    for h, ensemble in [
        (1, [disputed, disputed, flat, flat]),
        (4, [flat, flat, disputed, strong]),
    ]:
        values = torch.stack(ensemble, 1)
        estimates[h] = {
            "ensemble": values,
            "selected": torch.tensor([[0, 1, 1]] * 4),
            "public": torch.zeros(4, 4, 3),
        }
        for key in ("world", "direct", "replay"):
            estimates[h][key] = values.mean(0)
    methods = choose_methods(estimates)
    cases = [(i + 1, i, t) for i in range(4)]
    rows = review_queue(
        cases, [path] * 4, estimates, methods, {"local": 1, "strategy": 1}
    )
    assert [r["review"] for r in rows] == ["local", "local", "strategy", "none"]
    assert [r["queued"] for r in rows] == [False, True, True, False]
    for r, length, allowed in [(rows[1], 3, [1]), (rows[2], 6, [0, 1, 2])]:
        body = preview(path, r)
        case = json.loads(body["input"])["cases"][0]
        assert len(case["trajectory"]) == length and case["allowed_b"] == allowed
        assert "episode" not in case and "score" not in case
        b = length - 1
        action = case["trajectory"][b]["legal_actions"][0]
        result = {"id": 0, "b": b, "first": action, "goal": "goal", "handoff": "test"}
        with pytest.raises(ValueError, match="illegal branch"):
            validate("window", [case], [result])


def test_modes_are_closed_loop_and_share_same_snapshot_and_first_move(table):
    model, league, path, t = table
    centers = torch.rand(1, 16).expand(3, -1)
    start = path.rollout.steps[t].obs
    _, short, selected = options(model, model, [start], centers, 1)
    _, long, _ = options(model, model, [start], centers, 4)
    torch.testing.assert_close(short[:, 1], short[:, 2])
    assert not torch.equal(long[:, 1], long[:, 2])

    def run(h):
        return play(model, model, centers, league, [path], Branch(0, t, 1, h, 0))

    one, four = run(1), run(4)
    assert one["first"] == four["first"] == int(selected[0, 0])
    assert one["ends"].get(1) == four["ends"].get(1)
    assert run(4) == four


def test_comparison_replays_selected_modes_only_and_training_rejects_overlap():
    cases = [(0.3, 1, 5)]
    predictions = {
        1: torch.tensor([[0.2, 0.2, 0.3, 0.2]]),
        4: torch.tensor([[0.2, 0.5, 0.2, 0.2]]),
    }
    estimates = {
        h: {k: x for k in ("world", "direct", "replay")} for h, x in predictions.items()
    }
    methods = choose_methods(estimates)
    verified = [
        {**vars(b), "score": float(b.mode == 3), "steps": 5}
        for b in validation_branches(cases, 2)
    ]
    assert compare(cases, methods, verified)["world_both"]["score"] == 0
    assert methods["world_same_first"].item() == 1
    with pytest.raises(ValueError, match="held-out"):
        train_and_predict(None, None, None, None, verified[:7], cases, 4)
