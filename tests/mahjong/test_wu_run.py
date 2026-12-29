"""The three machines share only a result folder and an ordinary Git remote."""

import json
import os
import shutil
import subprocess

import pytest

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_wu as wu
from experiments import mahjong_wu_review as review
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_recovery import commit
from experiments.run_storage import write_json


def result(tmp_path):
    out = tmp_path / "wu-test"
    out.mkdir(exist_ok=True)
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


def test_skip_checks_keeps_run_settings_and_skips_model(tmp_path, monkeypatch):
    import sys

    from experiments import mahjong_mixed

    monkeypatch.delenv("WU_PRISM_ACTIONS", raising=False)
    out = tmp_path / "wu-skip"
    monkeypatch.setattr(wu, "watch", lambda args, info: 0)
    monkeypatch.setattr(
        mahjong_mixed, "policy_from_config", lambda *_: pytest.fail("unexpected probe")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wu",
            "train",
            "--device",
            "cpu",
            "--profile",
            "large",
            "--critic-mode",
            "vrpo",
            "--skip-checks",
            "--out",
            str(out),
        ],
    )
    wu.main()
    info = review.read(out / "run.json")
    assert "WU_PRISM_ACTIONS" not in os.environ
    assert info["sessions"][-1]["prism_actions"] == "seven"
    assert info["sessions"][-1]["skip_checks"] and info["prism_rollin"]
    assert info["sessions"][-1]["skip_e2e"]
    assert info["critic_mode"] == "vrpo" and info["goals"]["matches"] == 204800
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--ppo-microbatch", "4096"])
    wu.main()
    resumed = review.read(out / "run.json")
    assert resumed["sessions"][-1]["ppo_microbatch"] == 4096
    assert resumed["schedule"] == info["schedule"]
    with pytest.raises(ValueError, match="new run"):
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--critic-mode", "ppo"])
        wu.main()


@pytest.mark.parametrize("skip", [True, False])
def test_skip_only_e2e_preserves_preflight_and_arena_settings(
    tmp_path, monkeypatch, skip
):
    import sys

    out = tmp_path / "wu-probe"
    calls = []
    monkeypatch.setattr(wu, "watch", lambda *_: calls.append("train") or 0)
    monkeypatch.setattr(wu, "e2e", lambda *_: calls.append("e2e"))
    flags = ["--skip-e2e"] if skip else []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wu",
            "train",
            "--device",
            "cpu",
            "--profile",
            "large",
            "--out",
            str(out),
            *flags,
        ],
    )
    wu.main()
    assert calls == (["train"] if skip else ["e2e", "train"])
    info = review.read(out / "run.json")
    assert info["sessions"][-1]["skip_e2e"] is skip
    assert not info["sessions"][-1]["skip_checks"]
    assert "Actor·Critic 순전파" in (out / "preflight.log").read_text()


def test_train_arena_preserves_failure_code_without_second_traceback(
    tmp_path, monkeypatch, capsys
):
    import sys

    def fail(cmd, check):
        assert check and cmd[2] == "train"
        raise subprocess.CalledProcessError(2, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(
        sys, "argv", ["wu", "train-arena", "--out", str(tmp_path / "wu-test")]
    )
    with pytest.raises(SystemExit) as exc:
        wu.main()
    assert exc.value.code == 2
    assert "대결 생략" in capsys.readouterr().out


@pytest.mark.parametrize("suite", ["standard", "all", "core"])
def test_train_arena_chain(tmp_path, monkeypatch, suite):
    import sys

    from experiments import mahjong_wu_pipeline as pipeline

    out = tmp_path / "wu-test"
    flags = [
        "--gpus",
        "2",
        "--actor-width",
        "128",
        "--prism-keep",
        "discard=0.5,pressure=0",
        "--prediction-prism-rate",
        "0.75",
        "--skip-e2e" if suite == "core" else "--skip-checks",
    ]
    calls = []

    def process(cmd, check):
        assert check
        calls.append(cmd)
        if cmd[2] == "train":
            assert cmd[3:] == ["--out", str(out), *flags]
            result_dir = result(tmp_path)
            (result_dir / "complete").touch()
            review.pack(result_dir)
            return
        assert cmd[2] == "compare" and cmd[4] == suite
        assert cmd[cmd.index("--workers") + 1] == "3"
        assert cmd[cmd.index("--pairs") + 1] == "128"
        assert cmd[3] == str(out / "review/wu-test-0002/model.pt")
        checksum = review.digest(out / "review/wu-test-0002/model.pt")
        for key in pipeline.arena.SUITES[suite]:
            folder = out / "arena" / key
            folder.mkdir(parents=True, exist_ok=True)
            local = key in pipeline.arena.REFERENCES
            b_hash = pipeline.arena.REFERENCES[key][1] if local else None
            write_json(
                folder / "config.json",
                {"opponent": "past" if local else key, "checkpoint": checksum},
            )
            write_json(
                folder / "comparison.json",
                {
                    "pairs": 128,
                    "A": {"path": "/server/private", "sha256": checksum},
                    "B": {"sha256": b_hash},
                },
            )

    monkeypatch.setattr(pipeline.subprocess, "run", process)
    args = ["wu", "train-arena", *flags, "--out", str(out), "--workers", "3"]
    extra = ["--arena-suite", suite] if suite != "standard" else []
    monkeypatch.setattr(sys, "argv", [*args, *extra])
    wu.main()
    assert [c[2] for c in calls] == ["train", "compare"]
    suffix = "" if suite == "all" else f"-{suite}"
    combined = out / f"review/wu-test-arena128{suffix}-0002"
    assert set(review.read(combined / "arena.json")) == set(
        pipeline.arena.SUITES[suite]
    )
    assert "arena.json" in review.verify(combined)["files"]
    assert "arena.json" not in review.verify(out / "review/wu-test-0002")["files"]
    assert "/server/private" not in (combined / "arena.json").read_text()
    calls.clear()
    monkeypatch.setattr(sys, "argv", args)
    wu.main()
    assert [c[2] for c in calls] == ["compare"]


def test_train_arena_wait_and_partial_stop(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from experiments import mahjong_wu_pipeline as pipeline
    from experiments.rollout_pool import lock

    out = result(tmp_path)
    (out / "complete").touch()
    write_json(out / "run.json", {"schedule": ["normal", "yaku", "normal"]})
    assert not pipeline.finished(out)
    args = SimpleNamespace(out=out, workers=2, pairs=128, wait_only=False)
    seen = Event()

    def observe(path, *, wait=True):
        if path.name == "wu.lock" and wait:
            seen.set()
        return lock(path, wait=wait)

    monkeypatch.setattr(pipeline, "lock", observe)
    monkeypatch.setattr(
        pipeline.subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected launch")
    )
    with ThreadPoolExecutor(max_workers=1) as threads:
        with lock(out / "wu.lock"):
            future = threads.submit(pipeline.run, args, [])
            assert seen.wait(5) and not future.done()
        with pytest.raises(SystemExit, match="최종 저장"):
            future.result(timeout=5)
    args.wait_only = True
    with pytest.raises(SystemExit, match="최종 저장"):
        pipeline.run(args, [])


def test_wait_only_follows_detached_fleet_and_exports_final(
    tmp_path, monkeypatch, capsys
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from experiments import mahjong_wu_pipeline as pipeline
    from experiments.rollout_pool import lock

    out = result(tmp_path)
    (out / "wu.lock").touch()
    failure = out / "failed.json"
    write_json(failure, {"reason": "학습 중단 (1) BlockingIOError"})
    os.utime(failure, (1, 1))
    args = SimpleNamespace(out=out, workers=2, pairs=128, wait_only=True)
    seen = Event()
    calls = []

    def observe(path, *, wait=True):
        if path.name == "learner.lock":
            seen.set()
        return lock(path, wait=wait)

    def process(cmd, check):
        assert check
        calls.append(cmd[2])
        if cmd[2] == "pack":
            review.pack(out)

    monkeypatch.setattr(pipeline, "lock", observe)
    monkeypatch.setattr(pipeline.subprocess, "run", process)
    monkeypatch.setattr(pipeline, "bundle", lambda *args: out)
    with ThreadPoolExecutor(max_workers=1) as threads:
        with lock(out / "learner.lock"):
            future = threads.submit(pipeline.run, args, [])
            assert seen.wait(5) and not future.done() and not calls
            assert not pipeline.finished(out)
            (out / "complete").touch()
        future.result(timeout=10)
    assert calls == ["pack", "compare"]
    assert failure.exists()
    wu.status(out)
    text = capsys.readouterr().out
    assert "학습 완료" in text and "중단됨" not in text
    # A new failure after the final commit must still prevent a tournament.
    later = (out / "complete").stat().st_mtime + 1
    os.utime(failure, (later, later))
    assert not pipeline.finished(out)


def test_lock_diagnostics_do_not_claim_a_run(tmp_path, monkeypatch, capsys):
    import fcntl
    import socket

    from experiments.rollout_pool import lock, lock_state

    path = tmp_path / "train-arena.lock"
    assert lock_state(path) == "없음"
    assert not path.exists()
    with lock(path, wait=False):
        owner = path.read_bytes()
        assert json.loads(owner)["host"] == socket.gethostname()
        monkeypatch.setattr("sys.argv", ["wu", "locks", "--out", str(tmp_path)])
        wu.main()
        output = capsys.readouterr().out
        assert "train-arena.lock" in output and f"PID {os.getpid()}" in output
        assert list(tmp_path.iterdir()) == [path]
        monkeypatch.setattr("sys.argv", ["wu", "train-arena", "--out", str(tmp_path)])
        with pytest.raises(SystemExit, match=r"train-arena\.lock"):
            wu.main()
        assert path.read_bytes() == owner
        assert not (tmp_path / "failed.json").exists()
    assert lock_state(path) == "비어 있음"
    # Empty lock files left by a pre-upgrade process.
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert lock_state(path).startswith("사용 중")
    path.write_bytes(owner)
    assert lock_state(path) == "비어 있음"


def test_launch_does_not_misclassify_process_limit(monkeypatch):
    def fail():
        raise BlockingIOError(11, "fork")

    monkeypatch.setattr(wu, "_main", fail)
    with pytest.raises(BlockingIOError, match="fork"):
        wu.main()
