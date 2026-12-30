import json
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import mahjong_wu as wu
from experiments import mahjong_wu_e2e as probe
from experiments import mahjong_wu_progress as live
from experiments import mahjong_wu_sample as sample
from experiments.rollout_pool import Pool
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import wt_kernels


def test_preflight_status_before_run_metadata(tmp_path, capsys, monkeypatch):
    watchdog = Mock()
    monkeypatch.setattr(live, "faulthandler", watchdog)
    with live.preflight(tmp_path, 10) as mark:
        with wt_kernels.trace(mark):
            wt_kernels.report("GPU 1/2  입력 계산")
            assert wu.status(tmp_path) is None
            assert "GPU 1/2" in capsys.readouterr().out
        wt_kernels.report("outside")
    assert not (tmp_path / "preflight.json").exists()
    assert "outside" not in (tmp_path / "preflight.log").read_text()
    assert watchdog.dump_traceback_later.call_count == 2
    watchdog.cancel_dump_traceback_later.assert_called_once()
    assert wu.status(tmp_path) is None


@pytest.mark.parametrize("fail", [False, True])
def test_e2e_status_before_train_log(tmp_path, capsys, monkeypatch, fail):
    def child(*args, **kwargs):
        assert wu.status(tmp_path) is None
        assert "WU E2E" in capsys.readouterr().out
        scratch = tmp_path / ".wu-e2e-test"
        scratch.mkdir()
        write_json(scratch / "learner-progress.json", {"update": 1, "phase": "PPO"})
        stop = Mock()
        stop.wait.side_effect = [False, True]
        probe._progress(scratch, stop, Mock())
        assert wu.status(tmp_path) is None
        assert "1/2  PPO" in capsys.readouterr().out
        if fail:
            raise RuntimeError("probe failed")

    monkeypatch.setattr(wu, "fleet_command", Mock(return_value=["probe"]))
    monkeypatch.setattr(wu.subprocess, "run", child)
    args = SimpleNamespace(out=tmp_path, device="cuda")
    if fail:
        with pytest.raises(RuntimeError, match="probe failed"):
            wu.e2e(args, {"profile": "large"})
    else:
        wu.e2e(args, {"profile": "large"})
    log = (tmp_path / "preflight.log").read_text()
    assert ("E2E 중단" if fail else "E2E 통과") in log
    assert "1/2  PPO" in log
    assert not (tmp_path / "preflight.json").exists()


def test_e2e_reports_live_steps_while_learner_waits(tmp_path):
    write_json(
        tmp_path / "learner-progress.json", {"update": 1, "phase": "수집 작업 배포"}
    )
    pool = Pool(tmp_path / "rollouts")
    meta = pool.publish(lambda f: f.write(b"test"), 1, ttl=10)
    lease = pool.claim(meta, now=0)
    live.Progress(lease.folder / f"{lease.token}.progress")(
        "자기대국", tables=1, done=0, unit="반장", rounds=7, steps=670
    )
    stop = Mock()
    stop.wait.side_effect = [False, True]
    stream = Mock()
    probe._progress(tmp_path, stop, stream)
    assert "수집 1 자기대국 7국 670스텝" in stream.write.call_args_list[0].args[0]


def test_sample_live_e2e_and_previous_format(tmp_path, capsys, monkeypatch):
    out = tmp_path / ".wu-e2e-test"
    out.mkdir()
    (out / "probe.log").touch()
    live.probe_status(tmp_path, "WU E2E 수집기 시작 준비")
    assert sample.probe_folder(tmp_path) == out
    old = tmp_path / ".wu-e2e-stale"
    old.mkdir()
    (old / "probe.log").touch()
    assert sample.probe_folder(tmp_path) is None
    live.probe_status(tmp_path, "WU E2E 수집기 시작 준비", scratch=out)
    pool = Pool(out / "rollouts")
    meta = pool.publish(lambda f: f.write(b"test"), 1, ttl=10)
    lease = pool.claim(meta, now=0)
    live.Progress(lease.folder / f"{lease.token}.progress")(
        "자기대국", tables=1, done=0, unit="반장", rounds=6, steps=512
    )
    monkeypatch.setattr(sample, "cpu_times", lambda _: {})
    sample.sample(tmp_path, 0)
    assert "512스텝" in capsys.readouterr().out
    for folder in (tmp_path, out):
        wu.status(folder)
        assert "수집 1 자기대국 6국 512스텝" in capsys.readouterr().out
    (tmp_path / "preflight.json").unlink()
    assert sample.probe_folder(tmp_path) is None


def test_sample_learner_instead_of_idle_collectors(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sample, "cpu_times", lambda _: {})
    stage = {"update": 1, "phase": "PPO DDP", "current": 4096, "time": 1}
    records = iter([stage, dict(stage, current=8192)])
    monkeypatch.setattr(sample, "learner", lambda _: next(records))
    sample.sample(tmp_path, 0)
    assert "학습기  PPO DDP  +4,096행" in capsys.readouterr().out


def test_only_current_worker_and_update_are_visible(tmp_path, capsys):
    write_json(tmp_path / "run.json", {"schedule": ["normal"], "device": "cpu"})
    pool = Pool(tmp_path / "rollouts")
    meta = pool.publish(lambda f: f.write(b"test"), 1, ttl=10)
    old = pool.claim(meta, now=0)
    publish = live.Progress(old.folder / f"{old.token}.progress")
    publish("자기대국", tables=1024, done=0, unit="반장", rounds=12, steps=23564)
    wu.status(tmp_path, detail=False)
    line = capsys.readouterr().out
    assert "0/1,024반장" in line and "정산 12국" in line and "23,564스텝" in line
    new = pool.claim(meta, now=11)
    publish("stale")
    assert not live.details(tmp_path, 0)
    live.Progress(new.folder / f"{new.token}.progress")("PRISM", current=10, total=20)
    assert "50.0%" in live.details(tmp_path, 0)[0]
    assert new.finish(lambda f: f.write(b"ok"))
    assert not live.details(tmp_path, 0)
    pool.close(meta)
    publish("already gone")
    train = live.Progress(tmp_path / "learner-progress.json")
    train("PPO", update=1, current=20, total=80)
    assert "25.0%" in live.details(tmp_path, 0)[0]
    assert not live.details(tmp_path, 1)


def test_counter_updates_are_throttled_and_transitions_are_immediate(
    tmp_path, monkeypatch
):
    clock = Mock()
    monkeypatch.setattr(live, "time", clock)
    clock.time.return_value = 0
    clock.monotonic.return_value = 0
    path = tmp_path / "live.json"
    report = live.Progress(path)
    report("PPO", current=0, total=10)
    report("PPO", current=2, total=10)
    assert json.loads(path.read_bytes())["current"] == 0
    clock.monotonic.return_value = 5
    report("PPO", current=4, total=10)
    assert json.loads(path.read_bytes())["current"] == 4
    report("저장")
    assert json.loads(path.read_bytes())["phase"] == "저장"


def test_monitor_watchdog_reports_once_per_blocked_stage(tmp_path, monkeypatch, capsys):
    stop = Mock()
    stop.wait.side_effect = [False, False, False, True]
    monkeypatch.setattr(live, "Event", lambda: stop)
    clock = Mock()
    clock.monotonic.side_effect = [0, 5, 61, 72, 91]
    monkeypatch.setattr(live, "time", clock)
    worker = Mock()
    monkeypatch.setattr(live, "Thread", worker)
    capture = Mock()
    monkeypatch.setattr(live, "faulthandler", capture)
    with (
        (tmp_path / "train.log").open("ab") as log,
        live.monitor_watchdog(log, 10) as mark,
    ):
        mark("분석 파일 갱신")
        worker.call_args.kwargs["target"]()
    assert capsys.readouterr().out.count("화면 갱신 지연") == 1
    assert "분석 파일 갱신" in (tmp_path / "train.log").read_text()
    capture.dump_traceback.assert_called_once()


def test_monitor_failure_does_not_stop_learner(tmp_path, monkeypatch, capsys):
    from experiments import mahjong_wu_evaluation as evaluation

    args = SimpleNamespace(out=tmp_path, interval=10, verbose=False)
    session = {
        "prism_actions": "wide",
        "prism_layout": "q2",
        "prism_keep": {"discard": 0.25},
        "prediction_prism_rate": 0.5,
    }
    info = {"revision": "abc", "sessions": [session]}
    monkeypatch.setattr(wu, "fleet_command", lambda *_: ["learner"])
    child = Mock(returncode=0)
    child.wait.side_effect = [wu.subprocess.TimeoutExpired("learner", 10), 0]
    child.poll.return_value = 0
    monkeypatch.setattr(wu.subprocess, "Popen", Mock(return_value=child))
    monitor = Mock(side_effect=[OSError("busy"), 1, 2])
    monkeypatch.setattr(wu, "status", monitor)
    monkeypatch.setattr(evaluation, "refresh", Mock())
    assert wu.watch(args, info) == 2
    env = wu.subprocess.Popen.call_args.kwargs["env"]
    assert json.loads(env["WU_LEARNER_SESSION"]) == {"revision": "abc", **session}
    assert env["WU_PRISM_LAYOUT"] == "q2"
    assert env["WU_PRISM_KEEP"] == "discard=0.25"
    assert env["WU_PREDICTION_PRISM_RATE"] == "0.5"
    assert env["WU_PREDICTION_PRISM"] == "1"
    assert monitor.call_count == 3 and "상태 표시 실패" in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc, expected",
    [
        (KeyboardInterrupt(), "SIGINT"),
        (SystemExit(128 + signal.SIGHUP), "SIGHUP"),
        (SystemExit(128 + signal.SIGTERM), "SIGTERM"),
        (ValueError("monitor"), "ValueError"),
    ],
)
def test_record_stopping_cause_even_when_learner_log_has_only_warnings(
    tmp_path, exc, expected
):
    log = tmp_path / "train.log"
    log.write_text("resource_tracker: leaked semaphore objects\n")
    wu._record_failure(tmp_path, exc)
    marker = json.loads((tmp_path / "failed.json").read_text())
    assert expected in marker["reason"]
    assert marker["reason"] in log.read_text()
    assert marker["time"] in log.read_text()
    assert "resource_tracker" in log.read_text()


def test_signal_killed_child_is_distinct_from_interrupted_launcher(
    tmp_path, monkeypatch
):
    from experiments import mahjong_wu_evaluation as evaluation

    args = SimpleNamespace(out=tmp_path, interval=10, verbose=False)
    info = {"revision": "abc", "sessions": [{"prism_actions": "wide"}]}
    child = Mock(returncode=-signal.SIGKILL)
    child.poll.return_value = child.returncode
    monkeypatch.setattr(wu, "fleet_command", lambda *_: ["learner"])
    monkeypatch.setattr(wu.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(wu, "status", Mock())
    monkeypatch.setattr(evaluation, "refresh", Mock())
    with pytest.raises(SystemExit, match="학습 프로세스가 SIGKILL 수신"):
        wu.watch(args, info)


def test_background_reports_coalesce_while_storage_is_slow(monkeypatch):
    from threading import Event

    start, release = Event(), Event()
    saved = []

    def slow(path, value):
        start.set()
        saved.append((value, release.wait(5)))

    monkeypatch.setattr(live, "_publish", slow)
    with live.background_reports() as send:
        send("progress", 1)
        try:
            assert start.wait(2)
            for step in range(2, 21):
                send("progress", step)
        finally:
            release.set()
    assert saved == [(1, True), (20, True)]


def test_prism_mix_during_ddp_uses_the_full_collection_once():
    line = live.describe(
        {
            "phase": "PPO DDP",
            "current": 32,
            "total": 200,
            "time": 0,
            "prism_data": {"original": 100, "roots": 3, "rollin": 10},
        }
    )
    assert "롤인 +10행 (9.09%)" in line
    assert "비교 포함 11.82%" in line


def test_restart_checks_learner_before_replacing_progress(tmp_path, monkeypatch):
    from experiments.rollout_pool import LockBusy, lock

    out = tmp_path / "wu-test"
    out.mkdir()
    meta = out / "run.json"
    meta.write_text('{"sessions": []}')
    path = out / "learner.lock"
    preflight = Mock()
    monkeypatch.setattr(wu, "preflight", preflight)
    monkeypatch.setattr(wu, "time", Mock())
    wu.time.monotonic.side_effect = [0, 1, 16]
    with lock(path), pytest.raises(LockBusy, match="learner.lock"):
        wu.train(SimpleNamespace(out=out))
    preflight.assert_not_called()
    assert meta.read_text() == '{"sessions": []}'
    assert not (out / "failed.json").exists()
    wu.time.monotonic.side_effect = [17]
    wu._await_previous_learner(out)


def test_restart_waits_for_shutdown(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from experiments.rollout_pool import lock

    with ExitStack() as learner:
        learner.enter_context(lock(tmp_path / "learner.lock"))
        clock = Mock()
        clock.monotonic.side_effect = [0, 1]
        clock.sleep.side_effect = lambda _: learner.close()
        monkeypatch.setattr(wu, "time", clock)
        wu._await_previous_learner(tmp_path)
        clock.sleep.assert_called_once()


def test_eagain_message_carries_last_frame(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        '  File "/usr/lib/python3.12/subprocess.py", line 1880, in _execute_child\n'
        "    self.pid = _fork_exec(\n"
        "BlockingIOError: [Errno 11] Resource temporarily unavailable\n"
    )
    assert "(subprocess.py:1880 _execute_child)" in live.last_error(tmp_path)
