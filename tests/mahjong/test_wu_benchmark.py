import json

import pytest

from experiments import mahjong_wu_benchmark as bench


def test_speed_report_does_not_count_drills_or_uncommitted_steps(tmp_path, monkeypatch):
    base = {
        "start": "normal",
        "matches": 2048,
        "env_steps": 2_000_000,
        "branch_steps": 1_000_000,
        "ppo_steps": 1_900_000,
        "prism_rollin_rows": 100_000,
        "ppo_epochs": 1,
        "update_seconds": 700,
        "collect_seconds": 500,
        "ppo_update_seconds": 190,
        "prism_after_play_seconds": 180,
    }
    rows = [
        dict(base, iteration=1),
        dict(base, iteration=2, start="tenpai"),
        dict(base, iteration=3, update_seconds=800),
        dict(base, iteration=4),
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "commit-0003.json").write_text('{"step":3}')
    output = tmp_path / "report.json"
    upstream = tmp_path / "previous.json"
    ref = {
        "revision": bench.reference.REV,
        "devices": ["a", "b"],
        "rows": 100_000,
        "per_device": 1000,
        "horizon": 50,
        "minibatch": 1000,
        "median_seconds": {"train_step": 10, "rollout": 6, "update": 4},
    }
    upstream.write_text(json.dumps({"mahjax": ref}))
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare-speed",
            "--out",
            str(tmp_path),
            "--report",
            str(output),
            "--jax-result",
            str(upstream),
        ],
    )
    bench.main()
    report = json.loads(output.read_text())
    wu = report["wu"]
    assert [r["iteration"] for r in wu["updates"]] == [1, 3]
    assert wu["wall_seconds"] == {
        "total": 1500,
        "collection": 1000,
        "ppo": 380,
        "other": 120,
        "prism_tail_within_collection": 360,
    }
    assert wu["trained_rows"] == 4_000_000
    assert report["comparison"]["end_to_end"]["ratio"] == 3.75
    # The raw per-worker output uses the same key for a version string.
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(dict(ref, mahjax="0.4.1")))
    combined = tmp_path / "from-raw.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare-speed",
            "--out",
            str(tmp_path),
            "--report",
            str(combined),
            "--jax-result",
            str(raw),
        ],
    )
    bench.main()
    assert json.loads(combined.read_text())["comparison"] == report["comparison"]
    assert report["comparison"]["collection_per_all_steps"][
        "wu_seconds"
    ] == pytest.approx(1000 / 6)
    assert report["comparison"]["learning_per_training_row"]["wu_seconds"] == 95
    wu["updates"][0]["devices"] = ["a"]
    with pytest.raises(ValueError, match="device counts"):
        bench.compare(wu, ref)


def test_review_time_is_in_other_and_collection_tail_is_separate(capsys):
    row = {
        "iteration": 43,
        "start": "normal",
        "matches": 8192,
        "env_steps": 7171840,
        "ppo_steps": 7043715,
        "update_seconds": 716.8,
        "collect_seconds": 390.8,
        "ppo_update_seconds": 272.2,
        "prism_before_seconds": 35.357,
        "prism_after_seconds": 17.085,
        "checkpoint_seconds": 0.216,
        "prism_review_batch": 1024,
        "prism_after_play_seconds": 28.2,
    }
    wu = bench.wu_summary([row], 1, {})
    assert wu["wall_seconds"]["other"] == pytest.approx(53.8)
    bench.display(wu, None, None)
    text = capsys.readouterr().out
    assert "기타 중 PRISM 사전 평가 35.4초" in text
    assert "합계 52.4초 (7.3%)  최대 1,024행  저장 0.22초" in text
    assert "수집 중 대국 종료 후 PRISM 28.2초" in text
    older = dict(row, iteration=42)
    del older["prism_before_seconds"]
    mixed = bench.wu_summary([older, row], 2, {})
    bench.display(mixed, None, None)
    assert "기타 중 PRISM" not in capsys.readouterr().out


def test_reference_source_check_rejects_changed_download(tmp_path):
    (tmp_path / "feature.py").write_text("pass")
    with pytest.raises(ValueError, match="Missing or changed"):
        bench.reference.source(tmp_path)


def test_interim_arena_status_before_and_after_journal(tmp_path):
    from experiments.mahjong_wu_evaluation import arena_lines, arena_status

    run = {"tables_per_gpu": 1024, "shards": 2, "wu_packing": "68x4"}
    status = arena_status(tmp_path, run, 103)
    assert status["next"] == (119, 9600, "wh", 32)
    assert status["state"] == "저장 전"
    assert arena_status(tmp_path, run, 119)["state"] == "시작 기록 없음"
    folder = tmp_path / "arena-progress/0119/wh"
    folder.mkdir(parents=True)
    (folder / "match.log").touch()
    assert "결과 대기" in arena_status(tmp_path, run, 119)["state"]
    row = {
        "type": "arena",
        "opponent": "wh",
        "step": 119,
        "result": {"rank_gap": -0.125, "pairs": 16},
    }
    (tmp_path / "arena.jsonl").write_text(json.dumps(row) + "\n" + '{"partial":')
    lines = list(arena_lines(arena_status(tmp_path, run, 119)))
    assert "wh 32반장" in lines[0] and "-0.125" in lines[0]
    (tmp_path / "arena-options.json").write_text('{"suite":"core"}')
    assert arena_status(tmp_path, run, 119)["next"] == (351, 54400, "mahjax", 32)


def test_runtime_selects_matching_python_and_isolates_cpu_arena(tmp_path, monkeypatch):
    runtime = bench.runtime
    monkeypatch.setenv("MAHJONG_JAX_VENV", str(tmp_path))
    site = tmp_path / "lib/python3.11/site-packages"
    (site / "jax").mkdir(parents=True)
    (site / "jax/__init__.py").touch()
    monkeypatch.setattr(
        runtime, "interpreters", lambda: [("broken-link", "3.12"), ("matching", "3.11")]
    )
    checked = []
    monkeypatch.setattr(
        runtime, "validate", lambda py, env, devices=0: checked.append((py, devices))
    )
    py, env = runtime.resolve(
        {
            "PYTHONPATH": "mahjax-deps",
            "PYTHONHOME": "inherited",
            "CUDA_VISIBLE_DEVICES": "4,5",
        },
        devices=2,
    )
    assert py == "matching"
    assert env["PYTHONPATH"] == str(site) and "PYTHONHOME" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "4,5" and env["JAX_PLATFORMS"] == "cuda"
    assert checked == [("matching", 0), ("matching", 2)]
    with pytest.raises(ValueError, match="--prepare --python-version 3.12"):
        runtime.resolve({}, version="3.12")


def test_cross_prepare_does_not_reuse_incompatible_venv(tmp_path, monkeypatch):
    from pathlib import Path

    runtime = bench.runtime
    monkeypatch.setenv("MAHJONG_JAX_VENV", str(tmp_path))
    monkeypatch.setattr(runtime, "HERE", "3.11")
    monkeypatch.setattr(runtime, "interpreters", lambda: [("cpu", "3.11")])
    calls = []

    def mock_run(cmd, check):
        assert check
        calls.append(cmd)
        if "--target" in cmd:
            target = Path(cmd[cmd.index("--target") + 1])
            target.mkdir()

    monkeypatch.setattr(runtime.subprocess, "run", mock_run)
    runtime.prepare("3.12")
    runtime.prepare("3.12")
    assert len(calls) == 2
    assert (
        "--only-binary=:all:" in calls[1]
        and calls[1][calls[1].index("--python-version") + 1] == "3.12"
    )
    assert (tmp_path / "packages/python3.12/.wu-installed").is_file()


def test_saved_probe_survives_missing_jax_and_combines_on_another_node(
    tmp_path, monkeypatch
):
    out = tmp_path / "train"
    out.mkdir()
    row = {
        "iteration": 1,
        "start": "normal",
        "matches": 2,
        "env_steps": 200,
        "branch_steps": 50,
        "ppo_steps": 190,
        "update_seconds": 7,
        "collect_seconds": 5,
        "ppo_update_seconds": 1.9,
    }
    (out / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    (out / "commit-0001.json").write_text('{"step":1}')
    probe = tmp_path / "probe.json"

    def missing(*args):
        raise ValueError("No installed jax")

    monkeypatch.setattr(bench, "upstream", missing)
    monkeypatch.setattr(bench, "probe", lambda *args: [{"device": i} for i in range(2)])
    cmd = ["compare-speed", "--out", str(out), "--gpus", "2"]
    monkeypatch.setattr("sys.argv", cmd + ["--probe", "--report", str(probe)])
    with pytest.raises(SystemExit, match="미완료 mahjax"):
        bench.main()
    partial = json.loads(probe.read_text())
    assert (
        partial["mahjax_error"] == "No installed jax"
        and len(partial["graph_probe"]) == 2
    )
    assert "comparison" not in partial
    ref = tmp_path / "ref.json"
    ref.write_text(
        json.dumps(
            {
                "mahjax": {
                    "revision": bench.reference.REV,
                    "devices": ["a", "b"],
                    "per_device": 10,
                    "horizon": 5,
                    "minibatch": 20,
                    "rows": 100,
                    "median_seconds": {"train_step": 1, "rollout": 0.6, "update": 0.4},
                }
            }
        )
    )
    joined = tmp_path / "joined.json"
    monkeypatch.setattr(bench, "probe", missing)
    monkeypatch.setattr(
        "sys.argv",
        cmd
        + [
            "--jax-result",
            str(ref),
            "--probe-result",
            str(probe),
            "--report",
            str(joined),
        ],
    )
    bench.main()
    res = json.loads(joined.read_text())
    assert res["comparison"]["end_to_end"]["ratio"] == 3.5
    assert res["graph_probe"] == partial["graph_probe"]
    assert len(list(out.iterdir())) == 2


def test_retry_partial_graph_without_overwriting_or_running_jax(
    tmp_path, monkeypatch, capsys
):
    import shlex

    out = tmp_path / "training with spaces"
    out.mkdir()
    (out / "commit-0001.json").write_text('{"step":1}')
    # One fully committed update is enough to exercise report merging.
    row = {
        "iteration": 1,
        "start": "normal",
        "matches": 4096,
        "env_steps": 3382467,
        "branch_steps": 4455605,
        "ppo_steps": 3927424,
        "update_seconds": 1544.7,
        "collect_seconds": 1239.6,
        "ppo_update_seconds": 285.5,
        "prism_after_play_seconds": 421.6,
    }
    (out / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    jax = tmp_path / "speed-jax.json"
    jax.write_text(
        json.dumps(
            {
                "mahjax": {
                    "revision": bench.reference.REV,
                    "devices": ["H100", "H100"],
                    "rows": 524288,
                    "per_device": 1024,
                    "horizon": 256,
                    "minibatch": 2048,
                    "median_seconds": {
                        "train_step": 4.170,
                        "rollout": 1.487,
                        "update": 2.535,
                    },
                }
            }
        )
    )
    probe = tmp_path / "speed-wu.json"
    original = '{"wu": {}, "graph_probe_error": "exit 1"}'
    probe.write_text(original)
    report = tmp_path / "speed-combined.json"
    report.write_text("old measurement")
    monkeypatch.setattr(bench, "upstream", lambda *args: pytest.fail("ran JAX again"))
    monkeypatch.setattr(
        bench, "probe", lambda *args: pytest.fail("started GPU during merge")
    )
    cmd = ["compare-speed", "--out", str(out), "--jax-result", str(jax)]
    monkeypatch.setattr(
        "sys.argv", cmd + ["--probe-result", str(probe), "--report", str(report)]
    )
    with pytest.raises(SystemExit, match="미완료 graph_probe"):
        bench.main()
    captured = capsys.readouterr()
    assert "80.2%" in captured.out and "2.32배" in captured.out
    assert "exit 1" in captured.err and "probe_info" not in captured.err
    partial = json.loads((tmp_path / "speed-combined-2.json").read_text())
    assert partial["comparison"]["collection_per_all_steps"]["ratio"] == pytest.approx(
        55.76, abs=0.05
    )
    retry = shlex.split(captured.err.strip().splitlines()[-1])
    assert retry[:3] == ["bash", "scripts/mahjong_wu.sh", "compare-speed"]
    assert (
        "--probe" in retry and "--probe-result" not in retry and "--report" not in retry
    )

    monkeypatch.setattr(bench, "probe", lambda *args: [{"device": i} for i in range(2)])
    monkeypatch.setattr("sys.argv", retry[2:] + ["--report", str(report)])
    bench.main()
    completed = json.loads((tmp_path / "speed-combined-3.json").read_text())
    assert completed["mahjax"] == partial["mahjax"]
    assert completed["comparison"] == partial["comparison"]
    assert len(completed["graph_probe"]) == 2
    assert probe.read_text() == original and report.read_text() == "old measurement"


def test_update_version_excludes_failed_lock_and_prefers_learner(
    tmp_path, monkeypatch, capsys
):
    old, failed, actual = "a" * 40, "b" * 40, "c" * 40
    sessions = [
        {"revision": old, "start_unix": 1},
        {"revision": failed, "start_unix": 10.2, "collection": {"graph": True}},
    ]
    (tmp_path / "run.json").write_text(json.dumps({"sessions": sessions}))
    (tmp_path / "train.log").write_text(
        f"[1970-01-01 00:00:01 UTC] {old}\n"
        "BlockingIOError: [Errno 11] Resource temporarily unavailable\n"
        f"[1970-01-01 00:00:10 UTC] {failed}\n"
        '    with lock(out / "learner.lock", wait=False):\n'
        "    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "BlockingIOError: [Errno 11] Resource temporarily unavailable\n"
    )
    base = {
        "start": "normal",
        "matches": 2048,
        "env_steps": 10000,
        "ppo_steps": 9000,
        "update_seconds": 791.4,
        "collect_seconds": 634.7,
        "ppo_update_seconds": 146.8,
        "rounds": 50,
        "seat_rounds": 200,
        "wins": 32,
        "dealt_in": 21,
    }
    rows = [
        dict(base, iteration=1, start_unix=13),
        dict(base, iteration=2, start_unix=900, start="tenpai"),
        dict(
            base,
            iteration=3,
            start_unix=1100,
            learner_session={"revision": actual, "start_unix": 1050},
            collector_latency=[
                {
                    "normal": {
                        "batches": 2,
                        "wall": {},
                        "native": {"graph_calls": 1, "eager_calls": 1},
                    }
                }
            ],
        ),
    ]
    (tmp_path / "commit-0003.json").write_text('{"step":3}')
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    path = tmp_path / "speed.json"
    cmd = ["compare-speed", "--out", str(tmp_path), "--wu-only", "--report", str(path)]
    monkeypatch.setattr("sys.argv", cmd + ["--through", "2", "--last", "1"])
    bench.main()
    report = json.loads(path.read_text())["wu"]
    assert [s["revision"] for s in report["rejected_launches"]] == [failed]
    (update,) = report["updates"]
    assert update["revision"] == old and update["revision_source"] == "estimated"
    assert update["collection"] is None and update["win_rate"] == 0.16
    screen = capsys.readouterr().out
    assert "2.59반장/s" in screen and "그래프 사용 기록 없음" in screen
    assert "실행 시각 추정" in screen and "화료 16.00%" in screen
    monkeypatch.setattr("sys.argv", cmd)
    bench.main()
    update = json.loads((tmp_path / "speed-2.json").read_text())["wu"]["updates"][-1]
    assert update["revision"] == actual and update["revision_source"] == "learner"
    screen = capsys.readouterr().out
    assert "여러 실행" in screen and "그래프 1/2회" in screen
    monkeypatch.setattr("sys.argv", cmd + ["--through", "4"])
    with pytest.raises(SystemExit):
        bench.main()


def test_probe_preserves_latest_committed_snapshot(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    weights = run / "recovery-0272.pt"
    weights.write_bytes(b"committed")
    info = {"step": 272, "file": weights.name, "sha256": bench.digest(weights)}
    (run / "commit-0272.json").write_text(json.dumps(info))
    (run / "recovery-0273.pt").write_bytes(b"pending")
    assert bench.snapshot_for_probe(run, tmp_path) == 272
    assert (tmp_path / "probe.pt").read_bytes() == b"committed"
    weights.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="무결성"):
        bench.snapshot_for_probe(run, tmp_path)


def test_failed_capture_keeps_each_workers_draw_comparison(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from experiments import mahjong_wu_graph_probe as gpu

    row = {
        "iteration": 1,
        "start": "normal",
        "matches": 2,
        "env_steps": 200,
        "branch_steps": 50,
        "ppo_steps": 190,
        "update_seconds": 7,
        "collect_seconds": 5,
        "ppo_update_seconds": 1.9,
    }
    (tmp_path / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "commit-0001.json").write_text('{"step":1}')
    report = tmp_path / "failed.json"

    def measure(index, args, stats, save):
        stats["draw_comparison"] = {"direct": index}
        save()
        assert json.loads((args.result / f"{index}.json").read_text()) == stats
        if index:
            raise RuntimeError("before capture_end")

    def probe(args, folder, manifest):
        local = SimpleNamespace(result=folder)
        gpu.worker(0, local)
        with pytest.raises(RuntimeError, match="before capture_end"):
            gpu.worker(1, local)
        raise bench.subprocess.CalledProcessError(1, "probe")

    monkeypatch.setattr(gpu, "_measure_worker", measure)
    monkeypatch.setattr(bench, "probe", probe)
    monkeypatch.setattr(bench, "snapshot_for_probe", lambda *args: 1)
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare-speed",
            "--out",
            str(tmp_path),
            "--wu-only",
            "--probe-latest",
            "--report",
            str(report),
            "--gpus",
            "2",
        ],
    )
    with pytest.raises(SystemExit, match="미완료 graph_probe"):
        bench.main()
    data = json.loads(report.read_text())
    assert "graph_probe" not in data
    assert data["probe_info"]["checkpoint_step"] == 1
    partial = data["graph_probe_partial"]
    assert partial["0"]["draw_comparison"]["direct"] == 0
    assert partial["1"]["draw_comparison"]["direct"] == 1
    assert "before capture_end" in partial["1"]["failed"]
    with pytest.raises(TypeError, match="exit 1"):
        bench.saved_probe(report, {}, 2)


def test_compare_normal_baseline_uses_only_later_commits(tmp_path, monkeypatch, capsys):
    row = {
        "start": "normal",
        "matches": 2048,
        "env_steps": 800,
        "branch_steps": 1200,
        "ppo_steps": 700,
        "prism_rollin_rows": 300,
        "ppo_epochs": 1,
        "update_seconds": 550,
        "collect_seconds": 405,
        "ppo_update_seconds": 134,
    }
    rows = [
        dict(row, iteration=1),
        dict(row, iteration=2, start="yaku"),
        dict(
            row,
            iteration=3,
            matches=1024,
            update_seconds=137.5,
            collect_seconds=90,
            ppo_update_seconds=45,
            ppo_timing={"rollin_ties_skipped": 230},
            learner_session={"collection": {"graph": False, "join_prism": True}},
            collector_latency=[
                {
                    "normal": {
                        "batches": 6,
                        "wall": {"inference": 0.5},
                        "towers": {"actor": 0.3, "observer": 0.12},
                        "native": {
                            "eager_calls": 6,
                            "prism_joined_waves": 5,
                            "prism_joined_ticks": 2,
                        },
                    }
                }
            ],
        ),
        dict(row, iteration=4),
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "commit-0003.json").write_text('{"step":3}')
    output = tmp_path / "new.json"
    cmd = [
        "compare-speed",
        "--out",
        str(tmp_path),
        "--report",
        str(output),
        "--wu-only",
        "--baseline-update",
    ]
    monkeypatch.setattr("sys.argv", cmd + ["1"])
    bench.main()
    screen = capsys.readouterr().out
    assert "그래프 끔" in screen and "PRISM 통합 배정 사용" in screen
    assert "5묶음 → 2회 배정" in screen
    assert "normal 수집 추론/배치  예측기 20.0ms  Actor 50.0ms" in screen
    current = json.loads(output.read_text())["wu"]
    assert current["matches"] == 1024
    assert current["trained_rows"] == 1000
    assert current["rollin_ties_skipped"] == 230
    delta = current["baseline"]
    assert delta["speedup"] == 2 and delta["mixed_sizes"]
    assert delta["collection_speedup_per_step"] == pytest.approx(405 / 90)
    assert delta["ppo_speedup_per_row"] == pytest.approx(134 / 45)
    assert delta["ppo_speedup_per_processed_row"] == pytest.approx(0.77 * 134 / 45)
    assert delta["ppo_processed_rows_per_second"] == pytest.approx(
        [1000 / 134, 770 / 45]
    )
    assert delta["current_seconds"]["total"] == delta["goal_seconds"] == 275
    (tmp_path / "commit-0004.json").write_text('{"step":4}')
    subset = tmp_path / "subset.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare-speed",
            "--out",
            str(tmp_path),
            "--wu-only",
            "--report",
            str(subset),
            "--baseline-update",
            "1",
            "--matches-per-update",
            "1024",
            "--last",
            "1",
        ],
    )
    bench.main()
    filtered = json.loads(subset.read_text())["wu"]
    assert filtered["updates"] == current["updates"]
    (tmp_path / "commit-0004.json").unlink()
    for bad in ("0", "2", "3", "4"):
        monkeypatch.setattr("sys.argv", cmd + [bad])
        with pytest.raises(SystemExit):
            bench.main()


def test_since_restart_projects_only_new_full_normal_updates(
    tmp_path, monkeypatch, capsys
):
    old = {"start_unix": 1, "gpus": ["H100"] * 8, "revision": "original"}
    new = dict(old, start_unix=100, revision="optimized")
    manifest = {
        "sessions": [old, new],
        "tables_per_gpu": 1024,
        "goals": {"matches": 18_000_000, "practice_rounds": 912_000},
    }
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    full = {
        "start": "normal",
        "learner_session": new,
        "matches": 8192,
        "env_steps": 7_171_840,
        "branch_steps": 13_186_469,
        "ppo_steps": 7_043_715,
        "ppo_epochs": 1,
        "prism_rollin_rows": 300,
        "ppo_timing": {
            "rollin_ties_skipped": 50,
            "rollin_joint_rows": 200,
            "rollin_limit_rows": 30,
            "rollin_split_rows": 20,
            "rollin_no_reader_grad_rows": 50,
            "batched_grad_copy": True,
            "ms_per_step": {"loss": 20.3, "forward": 100.2, "backward": 131.5},
            "detail_ms_per_step": {"prediction_loss": 17.4},
        },
        "update_seconds": 350,
        "collect_seconds": 196,
        "ppo_update_seconds": 130,
        "prism_before_seconds": 12,
        "prism_after_seconds": 8,
        "prism_review_batch": 1024,
        "prism_review_rows": 100,
        "prism_review_reused": 90,
        "gpu_samples": [{"0": 63}],
        "device_samples": [["PPO", 0, 61440]],
    }
    rows = [
        dict(
            full,
            learner_session=old,
            update_seconds=716.8,
            prism_before_seconds=35.4,
            prism_after_seconds=17.0,
        ),
        dict(full, learner_session=old, update_seconds=800),
        dict(full, start="wait_drill", practice_rounds=16_384, update_seconds=9999),
        dict(full, matches=1408),
        full,
        dict(
            full,
            update_seconds=366.8,
            learner_pid=99,
            learner_before_collect_mib=[512, 34000],
        ),
        dict(full, update_seconds=9999),
    ]
    (tmp_path / "metrics.jsonl").write_text(
        "".join(json.dumps(dict(r, iteration=i)) + "\n" for i, r in enumerate(rows, 1))
    )
    report = tmp_path / "projection.json"
    argv = ["compare-speed", "--out", str(tmp_path), "--since-restart", "--last", "3"]
    monkeypatch.setattr(
        "sys.argv", argv + ["--baseline-update", "1", "--report", str(report)]
    )
    (tmp_path / "commit-0004.json").write_text('{"step":4}')
    bench.main()
    assert "이번 실행" in capsys.readouterr().out
    assert not report.exists()
    (tmp_path / "commit-0006.json").write_text('{"step":6}')
    bench.main()
    text = capsys.readouterr().out
    assert text.startswith(
        "일반 자기대국 1,800만 반장 예상  18일 5시간 30분 → 9일 2시간 45분"
    )
    assert "2.00배" in text and "1,000만" not in text
    assert "학습기 PID 99  GPU별 할당(MiB) G0 512  G1 34,000" in text
    assert "PRISM 사전·사후 평가 평균 20.0초  기준 대비 -32.4초" in text
    assert "수집값 재사용 180/200행 (90.0%)  재추론 20행" in text
    assert "PPO 동률 생략 제외  54,184 → 54,184행/s  1.00배" in text
    assert "400/500행" in text and "중앙값 63%" in text and "60.0 GiB" in text
    assert "⅓ 한도 초과 60행  배치 분할 40행" in text
    assert "예측기 역전파용 저장 절감 100행" in text
    assert (
        "PPO 6회 optimizer 1회당  forward 100.2ms  loss 20.3ms  backward 131.5ms"
        in text
    )
    assert "DDP 기울기 복사 묶음" in text and "예측 손실·진단 17.4ms" in text
    assert "사유 미기록" not in text
    wu = json.loads(report.read_text())["wu"]
    assert [u["iteration"] for u in wu["updates"]] == [5, 6]
    left = 18_000_000 - 4 * 8192 - 1408
    assert wu["projection"] == pytest.approx(
        {
            "matches": 18_000_000,
            "seconds": 787_500,
            "baseline_seconds": 1_575_000,
            "target_matches": 18_000_000,
            "remaining_matches": left,
            "remaining_seconds": left * 358.4 / 8192,
        }
    )
    monkeypatch.setattr("sys.argv", argv)
    bench.main()
    assert "2회 기준" in capsys.readouterr().out
    monkeypatch.setattr(
        "sys.argv", argv + ["--baseline-update", "2", "--baseline-last", "2"]
    )
    bench.main()
    text = capsys.readouterr().out
    assert "[1, 2]회 기준  8,192반장 환산  758.4 → 358.4초" in text
    assert "기준 대비 -16.2초" in text
    assert "본 대국 100행당 롤인" in text
    monkeypatch.setattr(
        "sys.argv", argv + ["--baseline-update", "1", "--baseline-last", "2"]
    )
    with pytest.raises(SystemExit):
        bench.main()
    assert "기준 실행" in capsys.readouterr().err


def test_since_restart_rejects_different_hardware_and_incomplete_rows():
    from argparse import Namespace

    old = {"gpus": ["A100"] * 2, "start_unix": 1}
    new = {"gpus": ["H100"] * 2, "start_unix": 10}
    args = Namespace(last=3, matches_per_update=None, baseline_update=1)
    info = {"tables_per_gpu": 1024, "sessions": [old, new]}
    row = {
        "iteration": 1,
        "learner_session": old,
        "start": "normal",
        "matches": 2048,
        "update_seconds": 200,
    }
    current = dict(row, iteration=2, learner_session=new)
    assert (
        bench.restart_summary([row, dict(current, metrics_incomplete=True)], info, args)
        is None
    )
    with pytest.raises(ValueError, match="같은 GPU"):
        bench.restart_summary([row, current], info, args)
