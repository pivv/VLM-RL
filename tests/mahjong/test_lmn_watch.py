import fcntl
import json
import time

from experiments import mahjong_lmn_watch as monitor


def setup(tmp_path):
    out = tmp_path / "L"
    out.mkdir()
    (tmp_path / "plan.json").write_text(
        json.dumps({"training_matches_each": 1024, "paths": {"L": str(out)}})
    )
    metrics = out / "metrics.jsonl"
    metrics.write_text(
        '{"iteration":33,"matches":8,"kind":"self_play"}\n{"iteration":3'
    )
    return metrics


def test_distinguish_active_stalled_and_one_dead_worker(tmp_path):
    metrics = setup(tmp_path)
    now = metrics.stat().st_mtime
    with (tmp_path / "run.lock").open("a") as runner:
        fcntl.flock(runner, fcntl.LOCK_EX)
        with (tmp_path / "L.log").open("a") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX)
            row = monitor.status(tmp_path, now)
            assert row["phase"] == "training" and row["matches"] == {"L": 264}
            assert monitor.status(tmp_path, now + 899)["phase"] == "training"
            assert monitor.status(tmp_path, now + 900)["phase"] == "stalled"
        assert monitor.status(tmp_path, now)["phase"] == "stopped"
    assert monitor.status(tmp_path, now)["detail"] == "run.log"


def test_evaluation_stall_ignores_heartbeat_and_completion_wins(tmp_path):
    metrics = setup(tmp_path)
    metrics.write_text('{"iteration":128,"matches":8,"kind":"self_play"}\n')
    with (tmp_path / "run.lock").open("a") as runner:
        fcntl.flock(runner, fcntl.LOCK_EX)
        now = time.time()
        (tmp_path / "status.json").touch()
        assert monitor.status(tmp_path, now)["phase"] == "running"
        assert monitor.status(tmp_path, now + 901)["phase"] == "stalled"
    (tmp_path / "summary.json").write_text("{}")
    assert monitor.status(tmp_path, now)["phase"] == "complete"


def test_alert_once_then_recovery_and_exit(tmp_path, monkeypatch):
    alerts = []
    phases = iter(["training", "stalled", "stalled", "training", "stopped"])
    monkeypatch.setattr(
        monitor, "status", lambda *args: {"phase": next(phases), "detail": "L"}
    )
    monkeypatch.setattr(monitor.time, "sleep", lambda n: None)
    monkeypatch.setattr(
        monitor.subprocess,
        "Popen",
        lambda args: alerts.append(json.loads(args[-1])["phase"]),
    )

    def on_terminal(row):
        assert not monitor.locked(tmp_path / "watch.lock")
        alerts.append(row["phase"])

    monkeypatch.setattr(monitor, "alert", on_terminal)
    monitor.watch(tmp_path, True)
    assert alerts == ["stalled", "stopped"]
    assert json.loads((tmp_path / "status.json").read_text())["phase"] == "stopped"
