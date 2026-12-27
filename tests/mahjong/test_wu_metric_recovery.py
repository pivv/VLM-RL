import json

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recovery as recovery
from experiments import mahjong_wu_review as review
from experiments.run_storage import digest, write_json


def test_numeric_metrics_on_disk_and_stdout(tmp_path, capsys):
    log = tmp_path / "metrics.jsonl"
    row = {
        "iteration": 1,
        "matches": np.int16(2048),
        "hit": np.bool_(True),
        "loss": np.float32(0.125),
        "branch_reviews": [{"actions": (np.int16(3), np.int32(1))}],
    }
    ppo.log_metrics(log, row)
    actual = json.loads(log.read_text())
    assert actual.pop("branch_reviews") == [{"actions": [3, 1]}]
    assert (
        json.loads(capsys.readouterr().out)
        == actual
        == {
            "iteration": 1,
            "matches": 2048,
            "hit": True,
            "loss": 0.125,
        }
    )
    before = log.read_bytes()
    with pytest.raises(ValueError):
        ppo.log_metrics(log, {"loss": np.float32(np.nan)})
    with pytest.raises(TypeError):
        ppo.log_metrics(log, {"value": object()})
    assert log.read_bytes() == before


def interrupted(out):
    (out / "fleet").touch()
    config = {"batch": 2, "wu_tables": 2, "device": "cpu", "self_grp": {"window": 10}}
    write_json(out / "config.json", config)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters())
    state = {
        "config": config,
        "iteration": 0,
        "rollout_shards": 2,
        "self_grp": {"active": None, "seen": 0, "games": []},
        "shuffle_rng": torch.get_rng_state(),
        "optimizer": opt.state_dict(),
        "policy": model.state_dict(),
    }
    recovery.commit(out, state, True)
    model(torch.ones(1, 1)).sum().backward()
    opt.step()
    state.update(iteration=1, optimizer=opt.state_dict())
    state["self_grp"].update(seen=2, games=[{"seed": 1}, {"seed": 2}])

    def fail(_):
        json.dumps({"sample": np.int16(2)})

    with pytest.raises(TypeError, match="int16"):
        recovery.commit(out, state, False, before_publish=fail)
    write_json(out / "failed.json", {})
    assert recovery.recover(out)["iteration"] == 0
    return state


def test_repair_publishes_completed_first_step_only(tmp_path):
    state = interrupted(tmp_path)
    path = tmp_path / "recovery-0001.pt"
    sha = digest(path)
    recovery.recover_first_update(tmp_path)
    assert digest(path) == sha
    saved = recovery.recover(tmp_path)
    assert saved["iteration"] == 1
    torch.testing.assert_close(saved["policy"], state["policy"])
    torch.testing.assert_close(saved["optimizer"], state["optimizer"])
    assert saved["self_grp"] == state["self_grp"]
    rows = review.committed(tmp_path / "metrics.jsonl", 1)
    assert rows[0]["matches"] == 2 and rows[0]["metrics_incomplete"]
    assert review.prism_metrics(rows)["matches"] == 0
    assert "loss" not in rows[0]
    with pytest.raises(ValueError):
        recovery.recover_first_update(tmp_path)


def test_repair_refuses_wrong_step_and_existing_metrics(tmp_path):
    state = interrupted(tmp_path)
    log = tmp_path / "metrics.jsonl"
    log.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="replace"):
        recovery.recover_first_update(tmp_path)
    assert log.read_bytes() == b"unknown"
    torch.save(dict(state, iteration=3), tmp_path / "recovery-0001.pt")
    with pytest.raises(ValueError, match="inconsistent"):
        recovery.recover_first_update(tmp_path)
    assert recovery.recover(tmp_path)["iteration"] == 0
