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
