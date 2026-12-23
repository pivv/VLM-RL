import csv
from pathlib import Path

import pytest
import torch

from experiments.astra_evaluation import difference, plans
from experiments.astra_selected import fetch, read_log
from experiments.astra_transfer import replay
from experiments.policy import WagerTransformer
from experiments.wager_diagnostics import rollouts
from vlm_rl.envs.blackjack import DOUBLE, NAMES
from vlm_rl.intervention import Request

DATA = Path("docs/blackjack/astra")


def test_paired_gain_is_profit_and_wins_exclude_pushes():
    metrics = difference([1, 0, -1, -1], [2, 0, -0.5, -2])
    assert metrics["win_delta"] == 0
    assert metrics["gain"] == 0.125
    assert metrics["control_win"] == 0.25
    with pytest.raises(ValueError):
        difference([1, 2], [1])


def test_recorded_actions_cover_all_selected_prompts_offline(monkeypatch, tmp_path):
    pytest.importorskip("openai")
    log = DATA / "responses.jsonl"
    groups = plans(log)
    rows = [(row, req, a, k) for group in groups.values() for row, req, a, k in group]
    assert len(rows) == 120
    assert len(read_log(log)) == len({k for *_, k in rows}) == 112
    with (DATA / "branches.csv").open() as f:
        for (row, req, a, key), r in zip(rows, csv.DictReader(f), strict=True):
            assert a in req.observation.legal
            assert len(req.history) == int(row["step"])
            assert req.horizon == 1
            assert (row["seed"], row["batch"], key, NAMES[a]) == (
                r["seed"],
                r["batch"],
                r["key"],
                r["astra"],
            )

    def forbidden(*args):
        raise AssertionError("cached trials must not make requests")

    monkeypatch.setattr("experiments.astra_selected.query", forbidden)
    fetch(log, 120)
    fetch(tmp_path / "absent", 0)


def test_paired_training_gain_uses_fresh_trials_and_disjoint_suffixes():
    from experiments.astra_selected import recover

    with Path("docs/blackjack/picks.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["method"] == "diverse_untried" and r["step"] == "1"
        )
    req = recover(row)
    assert isinstance(req, Request)
    policy = WagerTransformer().eval()
    item = (row, req, DOUBLE, "test")
    torch.manual_seed(123)
    paired, steps = replay(policy, item, 300, 20)
    assert steps >= 2
    assert len(paired.guided) == 1 and not paired.training
    assert paired.guided[0].obs == req.observation
    assert paired.guided[0].action == DOUBLE
    torch.manual_seed(123)
    single, _ = replay(policy, item, 300, 0)
    control, c = rollouts(policy, req.observation, range(300, 320), with_steps=True)
    forced, g = rollouts(
        policy, req.observation, range(300, 320), DOUBLE, with_steps=True
    )
    assert paired.advantage(1) == pytest.approx(difference(control, forced)["gain"])
    assert paired.env_steps == single.env_steps + c + g
    with pytest.raises(ValueError):
        paired.advantage(0.9)
