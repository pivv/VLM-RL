"""Committed timings survive packing and filter stale attempts on resume."""

import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_recovery as recovery
from experiments import mahjong_shard as shard
from experiments import mahjong_wu_practice as practice
from experiments import mahjong_wu_profile as profile
from vlm_rl.envs.mahjong import wu_rollout as wr
from vlm_rl.rollout import PolicyStep, Rollout


def test_separate_rollin_explains_only_recorded_routes():
    assert profile.separate_rollin_text({}) == ""
    assert (
        profile.separate_rollin_text({}, separate=32)
        == "롤인 별도 처리  사유 미기록 32행"
    )
    stats = {"rollin_disabled_rows": 100, "rollin_unsupported_rows": 20}
    actual = profile.separate_rollin_text(stats, separate=128)
    assert "합산 끔 100행  경로 미지원 20행  사유 미기록 8행" in actual


def test_match_projection_weights_short_updates_and_excludes_practice():
    def update(task, count, seconds):
        return {"start": task, "matches": count, "update_seconds": seconds}

    normal, practice = profile.summarize(
        [
            update("normal", 100, 10),
            update("normal", 40, 10),
            update("normal", 100, 0),
            update("tenpai", 990, 1000),
        ]
    )
    projection = normal["normal_projection"]
    assert projection["updates"] == 2 and projection["matches"] == 140
    assert projection["matches_per_second"] == 7
    assert projection["days_per_10m_matches"] == pytest.approx(10_000_000 / 7 / 86400)
    assert projection["days_per_18m_matches"] == pytest.approx(18_000_000 / 7 / 86400)
    assert practice["normal_projection"] is None


def test_profile_reads_committed_times_and_filters_attempts(tmp_path, capsys):
    rows = [
        {
            "iteration": 1,
            "wu_phase": 1,
            "start": "normal",
            "start_unix": 10,
            "end_unix": 18,
            "branch_steps": 10,
            "prism_tail_steps": 1,
            "update_seconds": 8,
        },
        {
            "iteration": 2,
            "wu_phase": 1,
            "start": "tenpai",
            "start_unix": 20,
            "end_unix": 32,
            "workers_timing": [{"prefetch": "hit", "prism_first_seconds": 3}],
            "prefetch_max_seconds": 7,
            "prism_before_seconds": 1.0,
            "prism_after_seconds": 0.5,
            "prefetch_gpu_copy_ms": 12.5,
            "prefetch_gpu_wait_ms": 0.13,
            "prefetch_late_max_seconds": 0,
            "collector_latency": [
                {
                    "practice": {
                        "batches": 4,
                        "wall": {"credit": 0.4},
                        "native": {"schedule_wait_ns": 8_000_000, "draws": 3},
                    }
                }
            ],
        },
    ]
    path = tmp_path / "metrics.jsonl"
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(text + '{"iteration":3')
    (tmp_path / "commit-0002.json").write_text('{"step":2}')
    (tmp_path / "devices.jsonl").write_text(
        "".join(
            json.dumps({"step": 1, "unix": t, "util_percent": {"0": v}}) + "\n"
            for t, v in [(15, 99), (25, 0), (27, 70)]
        )
        + '{"'
    )
    a, b = profile.summarize(profile.read(tmp_path))
    assert a["prism_tail_step_fraction"] == 0.1
    assert a["per_second"]["branch_steps"]["median"] == 1.25
    assert b["prefetch_ms"]["prefetch_gpu_wait_ms"]["median"] == 0.13
    assert b["prefetch_ms"]["prefetch_gpu_copy_ms"]["p95"] == 12.5
    assert b["wait_ms_per_batch"]["practice"] == {"schedule_wait": 2}
    assert b["gpu_util_percent"]["0"] == {
        "n": 2,
        "median": 35,
        "max": 70,
        "p95": 70,
        "zero_samples": 1,
    }
    assert b["host_ms_per_batch"]["practice"]["credit"] == 100
    assert b["seconds"]["prefetch_late_max_seconds"]["max"] == 0
    profile.show(tmp_path, 1, False)
    output = capsys.readouterr().out
    assert "tenpai" in output
    assert "PRISM 사전 평가 1.000/1.000" in output
    assert "PRISM 사후 평가 0.500/0.500" in output
    package = tmp_path / "packed"
    package.mkdir()
    (package / "summary.json").write_text('{"step":2}')
    (package / "metrics.jsonl.gz").write_bytes(gzip.compress(text.encode()))
    profile.show(package, 0, True)
    assert len(json.loads(capsys.readouterr().out)) == 2


def test_stream_checkpoint_digest_matches_recovery_file(tmp_path):
    state = {
        "iteration": 4,
        "config": {"device": "cpu"},
        "policy": {"w": torch.randn(257, 7)},
    }
    recovery.commit(tmp_path, state, True)
    info = json.loads((tmp_path / "commit-0004.json").read_text())
    assert info["sha256"] == recovery.digest(tmp_path / info["file"])
    torch.testing.assert_close(
        torch.load(tmp_path / info["file"], weights_only=True)["policy"],
        state["policy"],
    )


def test_checkpoint_visibility_after_metrics(tmp_path):
    state = {"iteration": 1, "config": {"device": "cpu"}}

    def record(stats):
        assert not (tmp_path / "commit-0001.json").exists()
        assert stats["checkpoint_write_seconds"] >= 0
        assert stats["checkpoint_hash_seconds"] >= 0
        assert stats["checkpoint_mib"] > 0
        raise OSError("metrics failed")

    with pytest.raises(IOError, match="metrics failed"):
        recovery.commit(tmp_path, state, False, before_publish=record)
    assert not (tmp_path / "commit-0001.json").exists()
    recovery.commit(tmp_path, state, False)
    assert (tmp_path / "commit-0001.json").exists()


def test_device_rewards_excluded_from_file():
    obs = object()
    step = PolicyStep(obs, 0, 0.25, -0.1, 0.2)
    boundaries, cols = shard.encode(
        [Rollout((step,), 0, True, False)], [()], device_rows=True, device_rewards=True
    )
    assert cols[1] is None
    bank = wr.Bank(torch.empty(0), None, None, [])
    with pytest.raises(ValueError, match="missing WU device rewards"):
        shard.decode(boundaries, cols, bank=bank)
    bank.rewards = torch.tensor([0.25], dtype=torch.float64)
    paths, _ = shard.decode(boundaries, cols, bank=bank)
    torch.testing.assert_close(wr.payments(paths[0].steps, "cpu"), bank.rewards)


@pytest.mark.parametrize("workers", [2, 8])
def test_practice_shards_balance_cases_and_keep_coverage(workers):
    first = 1222
    seeds = list(range(first, first + 16384))
    groups = practice.groups(seeds, workers)
    assert [s for g in groups for s in g] == seeds
    for group in groups:
        assert [sum((s - first) % 8 == i for s in group) for i in range(8)] == [
            2048 // workers
        ] * 8
    for base, extra in [(10, 1), (11, 7), (31, 18)]:
        subset = seeds[: base + extra]
        groups = practice.groups(subset, workers, (first + base, 0, 1222))
        assert sorted(s for g in groups for s in g) == subset
        assert all(group == sorted(group) for group in groups)
        for counts in [
            list(map(len, groups)),
            [sum(s >= first + base for s in g) for g in groups],
        ]:
            assert max(counts) - min(counts) <= 1


def test_profile_reports_forward_sizes_and_separates_practice_experiments():
    old = {
        "microbatch": 8192,
        "batch_range": [2032, 2033],
        "peak_mib": [6000] * 8,
        "rows_per_second": 2937,
        "measured_steps": 0,
    }
    text = profile.ppo_text(old)
    assert "순전파 전체 2,032~2,033행" in text and "순전파 상한 8,192행" in text
    assert "254.1행" in text and "1,024.0행" not in text
    new = dict(
        old, backend="ddp", rank_batch_range=[250, 260], optimizer_minibatch=2048
    )
    assert "DDP 장치당 순전파 250~260행" in profile.ppo_text(new)
    latest = dict(new, optimizer_minibatch=4096)
    records = [
        {
            "start": "wait_drill",
            "practice_rounds": 16384,
            "ppo_minibatch": t.get("optimizer_minibatch", 2048),
            "ppo_timing": t,
        }
        for t in (old, new, latest, latest)
    ]
    records.append(dict(records[-1], practice_rounds=2816))
    assert [
        (
            s["practice_minibatch"],
            s["practice_backend"],
            s["practice_rounds"],
            s["updates"],
        )
        for s in profile.summarize(records)
    ] == [
        (2048, "local", 16384, 1),
        (2048, "ddp", 16384, 1),
        (4096, "ddp", 16384, 2),
        (4096, "ddp", 2816, 1),
    ]


def test_practice_chunks_keep_seed_order_and_time(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(practice, "_part", lambda seeds, *_: (list(seeds),))
    times = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        (seeds,) = practice.parallel(
            pool, 2, (list(range(35)), {}, False), SimpleNamespace(), profile=times
        )
    assert seeds == list(range(35))
    assert times["part_sizes"] == [18, 17]
    assert min(times["part_seconds"]) >= 0 and times["join_seconds"] >= 0


def test_preview_report_separates_join_and_weights_parallel_calls():
    def sample(batches, calls, prepare, infer, join):
        return {
            "seconds": 1,
            "native": {
                "device_input_batches": batches,
                "preview_rows": 2 * calls,
                "preview_batches": calls,
            },
            "preview": {
                "measured": calls,
                "pending": 0,
                "prepare": prepare,
                "infer": infer,
                "main_join": join,
                "p95_ms": 125,
            },
        }

    a, b = sample(6, 1, 0.02, 0.08, 0.1), sample(4, 3, 0.03, 0.27, 0.1)
    stats = profile.preview_summary([a, b])
    assert stats["ms_per_batch"] == pytest.approx(40)
    assert stats["ms_per_call"] == pytest.approx(100)
    assert stats["fraction"] == pytest.approx(0.2)
    assert stats["main_join_ms"] == pytest.approx(50)
    assert stats["rows"] == 8
    assert "20.0%" in profile.preview_text(stats)
    assert profile.preview_summary([sample(3, 0, 0, 0, 0)])["ms_per_batch"] == 0
    old = {"native": {"device_input_batches": 5}, "towers": {"preview_forward": 0.01}}
    assert profile.preview_summary([old]) == {"legacy_forward_ms_per_batch": 2}


def test_prism_weighted_coverage():
    def row(n, roots, extra, nonzero):
        return {
            "start": "normal",
            "matches": 1,
            "env_steps": n,
            "branch_steps": 2 * extra,
            "branch_pairs": roots,
            "branch_rollouts": 4 * roots,
            "ppo_steps": n,
            "ppo_prism_pairs": roots,
            "prism_rollin_rows": extra,
            "prism_rollin_share": extra / (n + extra),
            "rollin_nonzero_rows": nonzero,
        }

    rows = [
        row(20, 2, 10, 4),
        row(80, 1, 0, 0),
        {
            "start": "tenpai",
            "seconds": 12,
            "practice_rounds": 1,
            "ppo_steps": 8,
            "ppo_prism_pairs": 1,
            "prism_rollin_share": 0,
        },
    ]
    summary = profile.review.summary(rows, 3)
    normal, practice = profile.summarize(rows)
    a = normal["prism"]
    assert a == summary["normal"]["prism"]
    assert a["total_training_rows"] == 110
    assert a["prism_root_row_share"] == 0.03
    assert a["prism_training_share"] == pytest.approx(13 / 110)
    assert a["prism_step_share"] == pytest.approx(20 / 120)
    assert a["prism_rollin_share"] == pytest.approx(10 / 110)
    assert a["rollin_nonzero_share"] == pytest.approx(4 / 110)
    assert a["rollin_nonzero_rate"] == 0.4 and a["rollin_zero_rows"] == 6
    assert a["points_per_match"] == 1.5 and a["actions_per_point"] == 2
    assert practice["prism"]["prism_training_share"] == 0.125
    assert practice["prism"]["rollin_nonzero_rate"] == 0
    assert "13/110" in profile.review.prism_text(a)


def test_prism_time_counts_only_after_last_worker_and_weights_by_duration():
    from experiments.mahjong_fleet import prism_after_play

    # The first 4 seconds of the longest drain overlap another worker.
    workers = [
        {"prism_begin_ns": 3_000_000_000, "prism_end_ns": 10_000_000_000},
        {"prism_begin_ns": 7_000_000_000, "prism_end_ns": 8_000_000_000},
    ]
    assert prism_after_play(workers) == 3.0
    assert prism_after_play([workers[0], {}]) is None
    rows = [
        {"start": "yaku", "update_seconds": 20, "prism_after_play_seconds": 3},
        {"start": "yaku", "update_seconds": 30, "prism_after_play_seconds": 7},
        {"start": "yaku", "update_seconds": 10, "prism_tail_max_seconds": 4},
    ]
    assert profile.summarize(rows)[0]["prism_after_play"] == {
        "updates": 2,
        "seconds": 10,
        "update_seconds": 50,
        "share": 0.2,
    }


def test_acceleration_counts_rejections_and_prism_waves_separately():
    assert not profile.acceleration([{"native": {"prism_schedule_wait_ns": 45}}])
    stats = profile.acceleration(
        [
            {
                "native": {
                    "graph_calls": 2,
                    "graph_reuses": 1,
                    "graph_eager_unstable": 1,
                    "graph_replay_unstable": 2,
                    "graph_disabled_calls": 37,
                    "graph_padding_rejections": 1,
                    "graph_drift_rows": 1,
                    "graph_error_q": 1,
                    "graph_exact_cold": 54,
                    "graph_oversize": 2,
                    "graph_oversize_outcomes": 1,
                    "graph_oversize_plans": 1,
                    "eager_calls": 1,
                    "prism_ticks": 3,
                    "prism_wave_steps": 8,
                }
            },
            {
                "native": {
                    "prism_ticks": 1,
                    "prism_wave_steps": 2,
                    "prism_sorted_roots": 36,
                }
            },
        ]
    )
    text = profile.acceleration_text(stats)
    assert "그래프 2/3회" in text and "패딩 제외 1회" in text and "재사용 1회" in text
    assert "첫 불일치 q 1" in text and "행 수만 변경해도 불일치 1회" in text
    assert "패딩 제외 후 원본 크기 대기 54회" in text
    assert "기본 반복 불일치 1회" in text and "그래프 반복 불일치 2회" in text
    assert "그래프 해제 후 기본 추론 37회" in text
    assert "크기 초과 2회" in text and "초과 원인 점수 후보 1, 쯔모 전망 1" in text
    assert "분기 묶음 처리 10회 (배정당 2.5개)" in text and "정렬 36지점" in text


def test_profile_reports_save_share_over_only_measured_updates(monkeypatch, capsys):
    rows = [
        {
            "start": "normal",
            "matches": 1,
            "update_seconds": 5,
            "checkpoint_seconds": 0.2,
        },
        {
            "start": "normal",
            "matches": 1,
            "update_seconds": 15,
            "checkpoint_seconds": 0.3,
        },
        {"start": "normal", "matches": 1, "update_seconds": 100},
    ]
    monkeypatch.setattr(profile, "read", lambda out: rows)
    profile.show(None, 0, False)
    assert (
        "모델 저장  2/3회 측정  0.50초 / 갱신 20.0초 (2.50%)" in capsys.readouterr().out
    )
