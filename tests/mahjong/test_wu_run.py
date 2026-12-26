"""The three machines share only a result folder and an ordinary Git remote."""

import json
import shutil
import subprocess

import pytest

from experiments import mahjong_ppo as ppo, mahjong_recipe as recipe
from experiments import mahjong_wu as wu, mahjong_wu_review as review
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_recovery import commit
from experiments.run_storage import write_json


def result(tmp_path):
    out = tmp_path / "wu-test"
    out.mkdir()
    command = recipe.command("public_players_forecast_critic", "train", experiment="WU")
    cfg = ppo.training_config(ppo.parse_args(command[4:])[1])
    cfg.update(updates=2, out=str(out))
    model = policy_from_config(cfg)
    commit(out, dict(config=cfg, iteration=2, policy=model.state_dict()), True)
    rows = [
        dict(
            start="normal",
            iteration=1,
            seconds=1,
            rounds=9,
            seat_rounds=36,
            matches=1,
            wins=3,
            dealt_in=2,
        ),
        dict(
            start="yaku",
            iteration=2,
            seconds=2,
            rounds=32,
            practice_rounds=32,
            seat_rounds=32,
            wins=30,
        ),
    ]
    # Simulate a crash between the metrics append and the commit marker.
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + '{"iteration":3'
    )
    (out / "train.log").write_text("private diagnostics")
    (out / "devices.jsonl").write_text('{"step":1}\n{"step":')
    write_json(
        out / "run.json",
        dict(
            revision="a" * 40,
            device="cpu",
            schedule=["normal", "yaku"],
            goals=dict(matches=1, practice_rounds=32),
        ),
    )
    return out


def test_committed_only_and_mixed_denominators(tmp_path, capsys):
    out = result(tmp_path)
    assert wu.status(out) == 2
    assert "화료 8.33%" in capsys.readouterr().out
    package = review.pack(out)
    assert review.pack(out) == package
    assert (package / "devices.jsonl").read_text() == '{"step":1}\n'
    assert {p.name for p in package.iterdir()} == review.REQUIRED | {
        "manifest.json",
        "devices.jsonl",
    }
    s = review.read(package / "summary.json")
    assert s["finished"] and s["normal"]["deal_in_rate"] == 2 / 36
    assert s["practice"]["win_rate"] == 30 / 32
    (package / ".env").write_text("unrelated")
    with pytest.raises(ValueError, match="unexpected"):
        review.verify(package)
    (package / ".env").unlink()
    (package / "model.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        review.verify(package)


def test_three_hosts(tmp_path, monkeypatch):
    source = review.pack(result(tmp_path))

    def scp(cmd, check):
        assert check and cmd[:-1] == ["scp", "-r", "-P", "2222", "gpu:/export"]
        shutil.copytree(source, cmd[-1])

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", scp)
        received = review.receive("gpu:/export", 2222, tmp_path / "incoming")
    remote = tmp_path / "remote.git"
    review.git("init", "--bare", "-q", remote)
    work = tmp_path / "client"
    review.git("init", "-q", "-b", "master", work)
    monkeypatch.chdir(work)
    review.git("config", "user.email", "wu-test@example.org")
    review.git("config", "user.name", "WU test")
    (work / "unrelated").write_text("unrelated")
    review.git("add", "unrelated")
    review.publish(received, remote.as_uri())
    assert review.git("branch", "--show-current") == "master"
    assert review.git("diff", "--cached", "--name-only") == "unrelated"
    assert review.git("ls-remote", "--heads", remote).split()[1:] == [
        "refs/heads/results/wu/wu-test-0002"
    ]
    pulled = review.pull("wu-test-0002", remote.as_uri(), tmp_path / "here")
    assert review.verify(pulled) == review.verify(source)
    assert review.pull("wu-test-0002", remote.as_uri(), tmp_path / "here") == pulled


def test_partial_run_and_missing_rows(tmp_path):
    assert not review.summary([], 388)["finished"]
    assert review.committed(tmp_path / "missing", 0) == []
    log = tmp_path / "log"
    log.write_text('{"iteration":2}\n')
    with pytest.raises(ValueError, match="unordered"):
        review.committed(log, 1)
    with pytest.raises(ValueError):
        review.name("../other")
