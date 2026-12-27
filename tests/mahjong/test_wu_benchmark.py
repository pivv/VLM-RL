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
