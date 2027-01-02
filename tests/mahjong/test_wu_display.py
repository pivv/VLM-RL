"""Read the same fleet files as a live GPU run, without starting the learner."""

import json
import os
import sys
import time
from unittest.mock import Mock

import pytest

from experiments import mahjong_wu as wu
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_monitor as monitor
from experiments import mahjong_wu_sample as sample
from experiments.rollout_pool import Pool
from experiments.run_storage import write_json


@pytest.fixture
def out(tmp_path, monkeypatch):
    write_json(
        tmp_path / "run.json",
        {
            "device": "cuda",
            "schedule": ["normal", "yaku"],
            "goals": {"matches": 204800, "practice_rounds": 912000},
        },
    )
    monkeypatch.setattr(
        wu,
        "gpu_line",
        lambda: "GPU0 79% 52241/81559 MiB 356.56 W  GPU1 74% 52298/81559 MiB 353.05 W",
    )
    monkeypatch.setenv("COLUMNS", "80")
    return tmp_path


def test_collectors_fit_and_share_one_summary(out, capsys):
    pool = Pool(out / "rollouts")
    meta = pool.publish(lambda f: f.write(b"x"), 2, ttl=100)
    for i in range(2):
        lease = pool.claim(meta)
        write_json(
            lease.folder / f"{lease.token}.progress",
            {
                "time": time.time(),
                "phase": "자기대국",
                "tables": 1024,
                "done": 0,
                "unit": "반장",
                "rounds": 5230,
                "steps": 524605,
                "latency": {
                    "steps": 524605,
                    "seconds": 100,
                    "batches": 600,
                    "p95_ms": 290 + i,
                    "p50_ms": 139,
                    "wall": {"inference": 55, "other": 15, "schedule": 10, "labels": 3},
                    "towers": {"observer": 20},
                    "gc_seconds": 14,
                },
            },
        )
    wu.status(out, record=True)
    compact = capsys.readouterr().out
    assert "10,492스텝/s" in compact and "p95 최대 291ms" in compact
    assert compact.count("524,605스텝") == 2 and compact.count("추론 55%") == 1
    assert "GC 포함 14%" in compact and "추론 내역" not in compact
    assert len(compact.splitlines()) == 9
    assert "874스텝/배치" in compact and "GPU0     일반" in compact
    assert max(map(display.cells, compact.splitlines())) < 80
    log = json.loads((out / "devices.jsonl").read_text())
    assert log["progress"][1]["timing"]["wall"]["labels"] == 3
    assert log["util_percent"] == {"0": 79, "1": 74}
    wu.status(out, verbose=True)
    full = capsys.readouterr().out
    assert "추론 내역" in full and "라벨·후보" in full
    assert len((out / "devices.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("columns", [48, 64, 80, 120])
def test_ddp_progress_on_narrow_displays(out, monkeypatch, capsys, columns):
    monkeypatch.setenv("COLUMNS", str(columns))
    write_json(
        out / "learner-progress.json",
        {
            "time": time.time(),
            "phase": "PPO 1/1 epoch DDP",
            "update": 1,
            "current": 523968,
            "total": 2177703,
            "prism_data": {"original": 2177703, "roots": 6327, "rollin": 225495},
            "ppo": {
                "rows_per_second": 10074,
                "microbatch": 2048,
                "backend": "ddp",
                "ms_per_step": {"forward": 286.3, "backward": 404.0, "rollin": 72.8},
            },
        },
    )
    wu.status(out)
    text = capsys.readouterr().out
    assert "523,968/2,177,703행 (24.1%)" in text and "PPO 잔여 약 2분 44초" in text
    assert "10,074행/s" in text and "학습행 비중 9.65%" in text
    assert "역전파·DDP 404ms" in text
    assert max(map(display.cells, text.splitlines())) < columns
    assert "수집 외 단계" not in text and not (out / "devices.jsonl").exists()


def test_watch_exits_without_signalling_or_writing(out, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["wu", "status", "--out", str(out), "--watch", "5"]
    )
    wait = Mock(side_effect=[None, KeyboardInterrupt()])
    monkeypatch.setattr(wu.time, "sleep", wait)
    committed = Mock(wraps=wu.review.committed)
    monkeypatch.setattr(wu.review, "committed", committed)
    wu.main()
    committed.assert_called_once()
    text = capsys.readouterr().out
    assert text.count("저장 0/2") == 2 and "\x1b" not in text
    assert {f.name for f in out.iterdir()} == {"run.json"}


@pytest.mark.parametrize("columns", [48, 80])
def test_between_commits_keep_counts_and_eta_without_reloading(
    out, monkeypatch, capsys, columns
):
    monkeypatch.setenv("COLUMNS", str(columns))
    info = wu.review.read(out / "run.json")
    info["schedule"] = ["normal", "yaku"] * 3
    write_json(out / "run.json", info)
    rows = [
        {
            "iteration": i,
            "start": task,
            "matches": 2048 if task == "normal" else 0,
            "practice_rounds": 3840 if task == "yaku" else 0,
            "seconds": 60 * i,
            "actor": 0.1,
        }
        for i, task in enumerate(info["schedule"], 1)
    ]
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(out / "commit-0004.json", {"step": 4})
    committed = Mock(wraps=wu.review.committed)
    monkeypatch.setattr(wu.review, "committed", committed)
    cache = {}
    for detail in (True, False, False):
        wu.status(out, detail=detail, saved_cache=cache, record=True)
        screen = capsys.readouterr().out
        assert screen.count("일반 4,096/204,800반장 (2.0%)") == 1
        assert screen.count("연습 7,680/912,000국 (0.8%)") == 1
        assert "학습 잔여 약 2분 0초" in screen
        assert ("직전" in screen) == detail
        assert max(map(display.cells, screen.splitlines())) < columns
    committed.assert_called_once()
    write_json(out / "commit-0005.json", {"step": 5})
    wu.status(out, detail=False, saved_cache=cache)
    screen = capsys.readouterr().out
    assert "일반 6,144/204,800반장 (3.0%)" in screen
    assert "학습 잔여 약 1분 0초" in screen
    assert committed.call_count == 2 and len(cache) == 1


def test_resume_separates_session_elapsed_and_checkpoint_age(out, monkeypatch, capsys):
    info = json.loads((out / "run.json").read_bytes())
    info["sessions"] = [
        {"start": "1970-01-01 00:00:00 UTC"},
        {"start": "1970-01-01 01:01:00 UTC"},
    ]
    write_json(out / "run.json", info)
    pointer = out / "commit-0000.json"
    write_json(pointer, {"step": 0})
    os.utime(pointer, (3600, 3600))
    monkeypatch.setattr(time, "time", lambda: 3780)
    wu.status(out)
    text = capsys.readouterr().out
    assert "이번 실행 2분 0초" in text and "마지막 저장 후 3분" in text


@pytest.mark.parametrize("verbose", [False, True])
def test_resume_ignores_old_reports_for_same_update(out, monkeypatch, capsys, verbose):
    info = json.loads((out / "run.json").read_bytes())
    info["sessions"] = [{"start_unix": 3000.25}]
    write_json(out / "run.json", info)
    monkeypatch.setattr(time, "time", lambda: 3001)
    old = {
        "update": 1,
        "time": 3000.1,
        "phase": "PPO 1/2",
        "current": 1702,
        "total": 13614,
    }
    write_json(out / "learner-progress.json", old)
    wu.status(out, record=True, verbose=verbose)
    text = capsys.readouterr().out
    assert "이번 실행 보고 대기" in text and "1,702" not in text
    assert json.loads((out / "devices.jsonl").read_text())["progress"] == []
    assert not sample.learner(out)
    pool = Pool(out / "rollouts")
    job = pool.publish(lambda f: f.write(b"x"), 1, ttl=10)
    lease = pool.claim(job)
    path = lease.folder / f"{lease.token}.progress"
    write_json(path, old)
    wu.status(out, verbose=verbose)
    assert "1,702" not in capsys.readouterr().out
    assert not sample.collectors(out)
    write_json(path, dict(old, time=3000.5))
    wu.status(out, verbose=verbose)
    assert "1,702" in capsys.readouterr().out
    assert sample.collectors(out)


def test_stale_in_session_does_not_predict_completion(out, monkeypatch, capsys):
    monkeypatch.setattr(time, "time", lambda: 200)
    row = {
        "update": 1,
        "time": 130,
        "phase": "PPO 1/2",
        "current": 1702,
        "total": 13614,
        "ppo": {
            "microbatch": 4096,
            "rows_per_second": 1612,
            "batch_range": [1701, 1702],
            "predictor_training": False,
        },
    }
    write_json(out / "learner-progress.json", row)
    wu.status(out)
    text = capsys.readouterr().out
    assert "보고 지연" in text and "PPO 잔여" not in text
    write_json(out / "learner-progress.json", dict(row, time=199))
    wu.status(out)
    text = capsys.readouterr().out
    assert (
        "PPO 잔여" in text and "순전파 1,701~1,702행" in text and "예측기 고정" in text
    )


def test_prism_counts_and_failed_run(out, capsys):
    write_json(
        out / "learner-progress.json",
        {
            "time": time.time(),
            "phase": "PRISM 정산",
            "update": 1,
            "current": 3178,
            "total": 3178,
            "prism_rollouts": 17888,
        },
    )
    wu.status(out)
    text = capsys.readouterr().out
    assert "3,178/3,178지점" in text and "17,888분기" in text
    write_json(out / "failed.json", {})
    wu.status(out)
    text = capsys.readouterr().out
    assert "중단됨" in text and "train.log" in text and "분기" not in text


@pytest.mark.parametrize("verbose", [False, True])
def test_failed_status_recovers_only_last_attempt_error(out, capsys, verbose):
    write_json(out / "failed.json", {"time": "2026-12-27 16:19:41 UTC"})
    log = out / "train.log"
    log.write_text(
        "RuntimeError: old attempt\n[2026-12-27 15:44:16 UTC] "
        + "a" * 40
        + "\n"
        + json.dumps({"actor": -0.00597})
        + "\n"
    )
    wu.status(out, verbose=verbose)
    text = capsys.readouterr().out
    assert "old attempt" not in text and "원인 미기록" in text
    with log.open("a") as f:
        print("torch.AcceleratorError: CUDA error: misaligned address", file=f)
        print("For debugging consider passing CUDA_LAUNCH_BLOCKING=1", file=f)
    wu.status(out, verbose=verbose)
    text = capsys.readouterr().out
    assert "16:19:41 UTC" in text and "misaligned address" in text
    assert "actor" not in text
    write_json(out / "failed.json", {"reason": "KeyboardInterrupt"})
    wu.status(out, verbose=verbose)
    text = capsys.readouterr().out
    assert "KeyboardInterrupt" in text and "misaligned address" not in text


@pytest.mark.parametrize("verbose", [False, True])
def test_duplicate_launch_failure_does_not_hide_learner(out, capsys, verbose):
    from experiments.rollout_pool import lock

    marker = {"reason": "BlockingIOError: [Errno 11] Resource temporarily unavailable"}
    write_json(out / "failed.json", marker)
    write_json(
        out / "learner-progress.json",
        {"time": time.time(), "update": 1, "phase": "PRISM 사후 평가"},
    )
    with lock(out / "learner.lock"):
        wu.status(out, verbose=verbose)
        text = capsys.readouterr().out
        if verbose:
            assert "학습기 잠금" in text and "이전 실행기 오류" in text
            assert "BlockingIOError" in text
        else:
            assert "기존 학습 진행 중" in text and "BlockingIOError" not in text
        assert "PRISM 사후 평가" in text and "중단됨" not in text
    assert wu.review.read(out / "failed.json") == marker
    wu.status(out, verbose=verbose)
    assert "중단됨" in capsys.readouterr().out


def test_learner_lock_alone_is_not_a_progress_report(out, capsys):
    from experiments.rollout_pool import lock

    write_json(out / "failed.json", {"reason": "학습 중단 (1) BlockingIOError"})
    with lock(out / "learner.lock"):
        wu.status(out)
        text = capsys.readouterr().out
        assert "진행 상황 확인 필요" in text
        assert "진행 중" not in text and "학습 중단" not in text


def test_collector_memory_in_display_and_profile(out, monkeypatch, capsys):
    from experiments.mahjong_wu_profile import device_samples, summarize

    info = wu.review.read(out / "run.json")
    info.update(gpu_indices=[1, 0])
    write_json(out / "run.json", info)
    pool = Pool(out / "rollouts")
    meta = pool.publish(lambda f: f.write(b"x"), 2, ttl=100)
    for i, phase in enumerate(["연습", "PRISM 후보 평가"]):
        lease = pool.claim(meta)
        write_json(
            lease.folder / f"{lease.token}.progress",
            {
                "phase": phase,
                "gpu_index": i,
                "time": time.time(),
                "tables": 1920,
                "done": 480,
                "rounds": 480,
                "steps": 72000,
                "unit": "국",
                "active_limit": 1024,
                "prism_live": 710,
                "prism_limit": 2048,
                "prism_queue": 0,
                "prism_refills": 3,
                "prism_peak": 2048,
                "cuda_mib": [4096 + i * 1024, 6144],
                "latency": {
                    "batches": 100,
                    "steps": 72000,
                    "seconds": 12,
                    "p50_ms": 110,
                    "p95_ms": 153,
                    "wall": {"inference": 7, "schedule": 3},
                    "native": {
                        "live_slots": 100000,
                        "slot_budget": 102400,
                        "schedule_wait_ns": 1200000000,
                    },
                    "towers": {"gap_schedule": 0.01},
                },
            },
        )
    wu.status(out, record=True)
    text = capsys.readouterr().out
    assert "GPU1     연습" in text and "GPU0     PRISM" in text
    assert "투입 대기 416국" in text and "평균 가동 98%" in text
    assert "CPU 대기 12.0ms" in text and "GPU 주 스트림 간격 0.10ms" in text
    assert "4.0/6.0 GiB" in text and "5.0/6.0 GiB" in text
    assert "동시 710/2,048" in text and "잔여 분기 정리" in text
    assert "추가 투입 3회" in text and "CUDA 1" in text
    assert max(map(display.cells, text.splitlines())) < 80
    point = json.loads((out / "devices.jsonl").read_bytes())
    values = list(device_samples(point))
    assert values == [("PRISM", 1, 52241), ("연습", 0, 52298)]
    assert list(device_samples(dict(point, unix=point["unix"] + 100))) == []
    row = {
        "start": "yaku",
        "device_samples": values,
        "collector_latency": [
            {"practice": {"device": 0, "peak_mib": 5100, "batches": 4, "wall": {}}},
            {"prism": {"device": 1, "peak_mib": 4000, "batches": 7, "wall": {}}},
        ],
        "ppo_timing": {"peak_mib": [7000, 8000]},
    }
    section = summarize([row])[0]
    assert section["device_memory_mib"]["연습 GPU0"]["max"] == 52298
    assert section["allocator_peak_mib"]["PPO GPU1"]["max"] == 8000
    assert section["allocator_peak_mib"]["PRISM GPU1"]["max"] == 4000


def test_gpu_indices_use_cuda_order(monkeypatch):
    cuda = Mock()
    cuda.get_device_properties.side_effect = [Mock(uuid="a"), Mock(uuid="GPU-b")]
    monkeypatch.setattr(
        wu.subprocess, "run", Mock(return_value=Mock(stdout="3,GPU-b\n1, GPU-A\n"))
    )
    assert wu.gpu_indices(cuda, 2) == [1, 3]


def test_last_commit_shows_prism_wall_time_separately_from_step_share():
    panel = display.Panel(80)
    panel.saved(
        [
            {
                "start": "yaku",
                "seconds": 60,
                "update_seconds": 60,
                "env_steps": 1000,
                "branch_steps": 2000,
                "prism_live_steps": 1500,
                "prism_after_play_seconds": 12,
                "ppo_timing": {"peak_mib": [13500, 11700]},
                "collector_latency": [
                    {"practice": {"peak_mib": 5303}, "prism": {"peak_mib": 6270}},
                    {"practice": {"peak_mib": 5142}, "prism": {"peak_mib": 6133}},
                ],
            },
        ],
        {"goals": {"matches": 204800, "practice_rounds": 912000}, "schedule": ["yaku"]},
    )
    screen = str(panel)
    assert "종료 후 12.0초 / 갱신 60.0초 (20.0%)" in screen
    assert "대국 중 진행 75%" in screen and "분기 스텝 67%" in screen
    assert "PRISM G0 6.1/G1 6.0" in screen and "PPO G0 13.2/G1 11.4" in screen
    assert max(map(display.cells, screen.splitlines())) < 80


def test_saved_panel_identifies_normal_window_and_last_committed_drill():
    rows = [
        {
            "start": "normal",
            "rounds": 100,
            "seat_rounds": 400,
            "wins": 40,
            "dealt_in": 20,
        }
        for _ in range(11)
    ]
    rows.append(
        {
            "start": "one_away",
            "rounds": 20,
            "seat_rounds": 20,
            "lr": 0.0003,
            "seconds": 10,
        }
    )
    panel = display.Panel(90)
    panel.saved(rows, {"schedule": ["normal"] * 13})
    view = " ".join(str(panel).split())
    assert "최근 일반 10회 1,000국" in view and "연습 누적 20국" in view
    assert "직전 12회 1샨텐" in view


def test_predictor_status_uses_last_measured_normal_before_commit(
    out, monkeypatch, capsys
):
    def normal(i, auc):
        binary = {"auc": auc, "n": 12345, "positive": 321, "brier": 0.07}
        metrics = {
            "tenpai": binary,
            "wait_ready": binary,
            "ron_ready": binary,
            "called": dict(binary, auc=None, positive=0),
            "win_points": {"mae": 2408.52, "n": 7782},
        }
        return {
            "iteration": i,
            "start": "normal",
            "matches": 2048,
            "predictor_metrics": metrics,
            "seconds": i * 10,
        }

    rows = [
        normal(1, 0.81),
        normal(2, 0.92),
        {"iteration": 3, "start": "yaku", "practice_rounds": 10, "seconds": 30},
        normal(4, 0.99),
    ]
    write_json(out / "commit-0003.json", {"step": 3})
    write_json(
        out / "run.json",
        {"device": "cpu", "schedule": ["normal", "normal", "yaku", "normal"]},
    )
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    wu.status(out)
    screen = capsys.readouterr().out
    assert (
        "2회 AUC" in screen
        and "텐파이 0.920" in screen
        and "타점 MAE 2,409점" in screen
    )
    assert max(map(display.cells, screen.splitlines())) < 80
    monkeypatch.setattr(sys, "argv", ["wu", "status", "--predictor", "--out", str(out)])
    monkeypatch.setattr(
        wu, "gpu_line", Mock(side_effect=AssertionError("unneeded GPU query"))
    )
    wu.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "일반 2회 / 저장 3회" in text and "직전 측정 1회" in text
    assert "텐파이 0.920 0.810 0.070 321/12,345" in text
    assert "울기 - - 0.070 0/12,345" in text
    assert "0.990" not in text
    assert "MAE 2,409점" in text and "표본 7,782건" in text
    assert not (out / "devices.jsonl").exists()


def test_profile_brief_is_bounded_and_uses_committed_measurements(
    out, monkeypatch, capsys
):
    rows = []
    for i in range(1, 102):
        r = {
            "iteration": i,
            "start": "yaku",
            "practice_rounds": 4096,
            "update_seconds": 255.2,
            "collect_seconds": 102.5,
            "ppo_update_seconds": 145.8,
            "collector_finish_spread_seconds": 67.8,
            "prism_after_play_seconds": 52.4,
            "ppo_minibatch": 4096,
            "ppo_timing": {
                "backend": "ddp",
                "rows_per_second": 12345,
                "rank_batch_range": [503, 504],
            },
        }
        if i in (4, 19, 25, 40):
            r.update(
                start="wait_drill", practice_rounds=2816 if i in (19, 40) else 16384
            )
        if i in (1, 98, 101):
            r.update(
                start="normal",
                matches=8192,
                practice_rounds=0,
                prism_before_seconds=35.357,
                prism_after_seconds=17.085,
                prism_review_batch=1024,
                checkpoint_seconds=0.216,
                predictor_metrics={
                    "tenpai": {"auc": 0.942},
                    "wait_ready": {"auc": 0.549},
                    "ron_ready": {"auc": 0.764},
                    "win_points": {"mae": 2870},
                    "ron_quiet": {"auc": 0.696, "n": 15392, "positive": 191},
                    "ron_riichi": {"auc": 0.561, "n": 893, "positive": 48},
                    "no_safe_riichi": {"n": 8, "wait_auc": 0.665, "ron_auc": 0.557},
                    "hand_ron": {"n": 228, "wait_auc": 0.571, "ron_auc": 0.642},
                },
            )
        rows.append(r)
    write_json(out / "commit-0100.json", {"step": 100})
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "arena.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "type": "arena",
                    "step": i,
                    "opponent": "wh",
                    "result": {"pairs": 16, "rank_gap": -0.125},
                }
            )
            + "\n"
            for i in [21, 44, 85, 101]
        )
    )
    cmd = ["wu", "profile", "--out", str(out), "--brief"]
    monkeypatch.setattr(sys, "argv", cmd)
    wu.main()
    text = capsys.readouterr().out
    assert len(text.splitlines()) <= 16
    assert "PRISM 사전 35.4초  사후 17.1초  최대 1,024행" in text
    assert "저장 0.22초  32.10반장/s" in text
    assert max(map(display.cells, text.splitlines())) < 80
    assert "저장 100회" in text and "101회" not in text
    assert text.count("다면대기 16,384국") == 2 and "2,816국" not in text
    assert "98회 AUC" in text and "론 AUC 0.557  8건" in text
    assert "GPU당 503~504행" in text and "시차 67.8초" in text
    assert "85회 wh" in text and "21회 wh" not in text
    monkeypatch.setattr(sys, "argv", [*cmd, "--last", "1"])
    wu.main()
    short = capsys.readouterr().out
    assert "일반 16,384반장" in short and "다면대기" not in short
    assert "측정값 없음" in short and "85회 wh" in short


def test_predictor_empty_and_old_metrics(out, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["wu", "status", "--predictor", "--out", str(out)])
    wu.main()
    assert "측정값 없음" in capsys.readouterr().out
    assert not display.predictor_summary([{"iteration": 1, "start": "normal"}])


def test_practice_riichi_uses_saved_counts_and_separates_old_denominators(
    out, monkeypatch, capsys
):
    def row(i, task):
        return {
            "iteration": i,
            "start": task,
            "seat_rounds": 100,
            "dealt_in": 6,
            "actions.riichi": 10,
            "offers.riichi": 20,
            "practice_rounds": 0 if task == "normal" else 100,
        }

    records = [
        row(1, "normal"),
        row(2, "wait_drill"),
        row(3, "wait_drill"),
        row(4, "normal"),
        row(5, "normal"),
    ]
    records[1].update(
        {
            "scenario.riichi_3.second_better": 3,
            "scenario.riichi_3.first_better": 1,
            "scenario.riichi_3.ties": 1,
        }
    )
    records[2].update(
        {
            "riichi.first": 12,
            "riichi.first_declared": 9,
            "riichi.declared": 10,
            "riichi.direct": 2,
            "riichi.later": 1,
        }
    )
    write_json(out / "commit-0004.json", {"step": 4})
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    argv = ["wu", "status", "--out", str(out), "--practice-riichi"]
    monkeypatch.setattr(sys, "argv", argv)
    wu.main()
    view = " ".join(capsys.readouterr().out.split())
    assert "다면대기 20/40 (50.0%) 6.0% 75.0% 20.0% 12.5%" in view
    assert "일반 4회~ 10/20 (50.0%) 6.0% - - -" in view
    assert "3면 같은 패 PRISM 5건 선언 우세 60.0% 보류 우세 20.0% 동률 20.0%" in view
    monkeypatch.setattr(sys, "argv", argv + ["--through", "2"])
    wu.main()
    assert "75.0%" not in capsys.readouterr().out


def test_selfplay_watch_counts_offers_and_only_committed_normal_rows(
    out, monkeypatch, capsys
):
    def record(i, declared, held, other):
        return {
            "iteration": i,
            "start": "normal",
            "matches": 8,
            "seat_rounds": 100,
            "wins": 22,
            "dealt_in": 10,
            "draw_seats": 20,
            "tenpai": 10,
            "actions.chi": 4,
            "offers.chi": 40,
            "actions.pon": 5,
            "offers.pon": 20,
            "actions.riichi": declared,
            "offers.riichi": declared + held + other,
            "riichi.choice.closed.declare.offers": declared - 1,
            "riichi.choice.reach.declare.offers": 1,
            "riichi.choice.reach.hold.offers": held,
            "riichi.choice.reach.other.offers": other,
            "riichi.choice.reach.hold.first": held,
            "riichi.choice.reach.hold.redeclaration": 1,
            "riichi.first": declared + held,
            "riichi.first_declared": declared - 1,
            "riichi.declared": declared,
            "riichi.direct": 1,
            "riichi.later": 1,
            "riichi.facing.push": 1,
            "riichi.facing.unsafe_back": 2,
            "riichi.facing.safe_best": 4,
            "riichi.facing.fold": 5,
            "predictor_metrics": {"tenpai": {"auc": 0.92}},
        }

    rows = [
        record(1, 7, 2, 1),
        record(2, 8, 1, 1),
        dict(record(3, 7, 1, 2), start="yaku"),
        dict(record(4, 7, 1, 2), metrics_incomplete=True),
        record(5, 3, 2, 0),
        record(6, 4, 1, 1),
    ]
    write_json(out / "commit-0005.json", {"step": 5})
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    argv = ["wu", "status", "--out", str(out), "--selfplay"]
    monkeypatch.setattr(sys, "argv", argv + ["2"])
    wu.main()
    text = capsys.readouterr().out
    assert max(map(display.cells, text.splitlines())) <= 80
    assert (
        len(
            {
                display.cells(line.split(" | ")[0])
                for line in text.splitlines()
                if " | " in line
            }
        )
        == 1
    )
    view = " ".join(text.replace("|", " ").split())
    assert "일반 2~5회 중 2회 16반장" in view
    assert "항목 2회 5회 합산" in view
    assert "리치율(좌석·국) 8.0% 3.0% 5.5%" in view
    assert "리치 기회 10 5 15 선언율 80.0% 60.0% 73.3%" in view
    assert "같은 패 보류율 10.0% 40.0% 20.0%" in view
    assert "선언/(선언+보류) 88.9% 60.0% 78.6%" in view
    assert "첫 보류 후 선언율 100.0% 50.0% 66.7%" in view
    assert "상대 리치 있음 보류율 33.3% 66.7% 50.0%" in view
    assert "선언 통과 후 방총률 14.3% 50.0% 22.2%" in view
    assert "상대 리치 안전패 선택 75.0% 75.0% 75.0%" in view
    assert "학습 표본 5회 AUC 텐파이 0.920" in view
    monitor.training(rows[:5], {}, "actor", False, 2, compact=True)
    summary = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "첫 보류 후 선언율 100.0% 50.0% 66.7%" in summary
    assert "선언/(선언+보류)" not in summary
    monkeypatch.setattr(sys, "argv", argv + ["--through", "2"])
    wu.main()
    assert "항목 1회 2회 합산" in " ".join(
        capsys.readouterr().out.replace("|", " ").split()
    )
    monkeypatch.setattr(sys, "argv", argv + ["0"])
    with pytest.raises(SystemExit):
        wu.main()


def test_selfplay_summary_handles_unrecorded_choices(capsys):
    display.show_selfplay([])
    assert "측정 대기" in capsys.readouterr().out
    base = {"start": "normal", "offers.riichi": 4, "actions.riichi": 3}
    recent = {
        "riichi.choice.open.declare.offers": 3,
        "riichi.choice.open.hold.offers": 1,
    }
    display.show_selfplay([dict(base, iteration=1), dict(base, **recent, iteration=2)])
    view = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "선언율 75.0% 75.0% 75.0%" in view
    assert "같은 패 보류율 - 25.0% -" in view
    assert "상대 리치 없음 선언율 - 75.0% -" in view
    assert "상대 리치 있음 선언율" not in view


def test_yao9_rates_pool_only_measured_bins(capsys):
    old = {"iteration": 1, "offers.yao9": 90, "actions.yao9": 60}
    current = {
        "iteration": 2,
        "offers.yao9": 10,
        "actions.yao9": 9,
        "offers.yao9.9": 9,
        "actions.yao9.9": 9,
        "offers.yao9.10": 1,
        "actions.yao9.10": 0,
    }
    display.show_selfplay([old], compact=True)
    assert "구종구패 선언 60/90 (66.7%) 종별 미기록" in capsys.readouterr().out
    display.show_selfplay([old, current])
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "구종구패 선언 69/100 (69.0%) 종별 기록 1/2갱신" in text
    assert "9종 9 9 0 100.0%" in text
    assert "10종 1 0 1 0.0%" in text
    assert "13종 0 0 0 -" in text


def test_actor_delayed_riichi_and_ankan_window(out, capsys):
    def row(i):
        return {
            "iteration": 420 + i,
            "start": "normal",
            "matches": 8192,
            "seat_rounds": 300000,
            "wins": 53000,
            "dealt_in": 27000,
            "draw_seats": 40000,
            "offers.chi": 1000,
            "offers.pon": 500,
            "offers.yao9": 200,
            "actions.yao9": 170,
            "offers.yao9.9": 180,
            "actions.yao9.9": 170,
            "offers.yao9.10": 20,
            "actions.yao9.10": 0,
            "offers.riichi": 113000,
            "actions.riichi": 73000,
            "riichi.choice.closed.declare.offers": 73000,
            "riichi.choice.reach.hold.offers": 20000,
            "riichi.choice.reach.other.offers": 20000,
            "riichi.first": 90000,
            "riichi.choice.reach.hold.first": 1000 * i,
            "riichi.choice.reach.hold.redeclaration": 800,
            "riichi.hold.same_hand": 500,
            "riichi.hold.same_discard": 100,
            "riichi.hold.same_wait": 600,
            "riichi.declared": 73000,
            "riichi.ankan.offers": i,
            "riichi.ankan.taken": 1,
            "riichi.facing.fold": 100,
        }

    rows = [row(i) for i in range(1, 6)]
    legacy = [
        {
            k: v
            for k, v in r.items()
            if not k.startswith(("riichi.hold.", "riichi.ankan."))
        }
        for r in rows
    ]
    legacy[-1]["learner_session"] = {"revision": "aa86d042b0d2"}
    monitor.training(legacy, {}, "actor", False, None, compact=True)
    output = capsys.readouterr().out
    assert len(monitor.pages(output, 80, 24)) == 1
    text = " ".join(output.replace("|", " ").split())
    assert "리치 후 안깡 선택률 " + " ".join(["미기록"] * 6) in text
    assert "마지막 일반 저장 425회 학습 코드 aa86d042" in text
    assert (
        text.index("리치율(좌석·국)")
        < text.index("리치 후 안깡 선택률")
        < text.index("유국 텐파이율")
    )
    monitor.training(rows, {}, "actor", False, None, compact=True)
    output = capsys.readouterr().out
    assert len(monitor.pages(output, 80, 24)) == 1
    text = " ".join(output.replace("|", " ").split())
    assert "보류 후 같은 손패 리치 50.0% 25.0% 16.7% 12.5% 10.0% 16.7%" in text
    assert "보류 후 같은 타패 리치 10.0% 5.0% 3.3% 2.5% 2.0% 3.3%" in text
    assert "리치 후 안깡 선택률 100.0% 50.0% 33.3% 25.0% 20.0% 33.3%" in text
    assert "구종구패 85.0% 9종 94.4% 10종 0.0% 11종 - 12종 - 13종 -" in text
    for r in rows:
        r.update(
            {
                "kan.hands": 91000,
                "kan.multi.hands": 1234,
                "kan.multi.eligible": 800,
                "kan.multi.covered": 123,
                "actor_yaku.wins": 53000,
                "actor_yaku.junchan": 42,
                "actor_yaku.yakuman": 2,
                "actor_yaku.ryuuiisou": 1,
                "south4.hands": 8000,
                "south4.ron.4.end": 1234,
                "south4.deal_in.4": 440,
            }
        )
    monitor.training(rows, {}, "actor", False, None, compact=True)
    output = capsys.readouterr().out
    assert len(monitor.pages(output, 80, 24)) == 1, output
    assert "준짱 210" in output and "역만 10" in output
    assert "깡2+ 6,170국" in output and "PRISM 615/4,000국" in output
    rows[1]["riichi.ankan.taken"] = 0
    monitor.training([legacy[0], rows[1]], {}, "actor", True, None)
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "첫 보류 후 선언율 80.0% 40.0% 53.3%" in text
    assert "보류 후 같은 대기 리치 - 30.0% -" in text
    assert "리치 후 안깡 선택률 미기록 0.0% -" in text
    assert "리치 후 안깡 기회 - 2 -" in text
    assert "리치 후 안깡 실행 - 0 -" in text
    assert "녹일색 1" in text and "준짱 42" in text
    rows[1]["riichi.ankan.offers"] = 0
    display.show_selfplay([rows[1]], compact=True)
    assert "리치 후 안깡 선택률 기회 0" in " ".join(
        capsys.readouterr().out.replace("|", " ").split()
    )


def test_response_status_pools_only_committed_normal_measurements(
    out, monkeypatch, capsys
):
    def normal(i, n, positive, p):
        metric = {"n": n, "positive": positive, "mean_p": p}
        metrics = {"response_hold_later_hit": metric, "response_push_later_ron": metric}
        return {
            "iteration": i,
            "start": "normal",
            "seconds": 1,
            "predictor_metrics": metrics,
        }

    rows = [
        normal(1, 10, 1, 0.1),
        dict(normal(2, 100, 80, 0.9), start="yaku"),
        normal(3, 30, 6, 0.2),
        normal(4, 100, 70, 0.8),
    ]
    rows[2]["predictor_metrics"].update(
        {
            "response_hold_noten_later_hit": {"n": 0, "positive": 0, "mean_p": None},
            "response_hold_self_draw": {"n": 5, "positive": 1, "mean_p": 0.15},
            "response_push_noten_later_ron": {"n": 9, "positive": 1, "mean_p": 0.15},
        }
    )
    write_json(out / "commit-0003.json", {"step": 3})
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    argv = ["wu", "status", "--out", str(out), "--responses"]
    monkeypatch.setattr(sys, "argv", argv)
    wu.main()
    text = capsys.readouterr().out
    assert max(map(display.cells, text.splitlines())) <= 80
    view = " ".join(text.split())
    assert "일반 1~3회 중 2회" in view
    assert "밀기 17.50% / 17.50% 7/40 -" in view
    assert "보류 - 17.50% / 17.50% 7/40" in view
    assert "선택 후 노텐 일반 3~3회 중 1회" in view
    assert "밀기 15.00% / 11.11% 1/9 -" in view
    assert "보류 15.00% / 20.00% 1/5 -" in view
    monkeypatch.setattr(sys, "argv", argv + ["1", "--through", "2"])
    wu.main()
    view = " ".join(capsys.readouterr().out.split())
    assert "1/10" in view and "선택 후 노텐 기록 없음" in view
    display.show_responses([], 10)
    assert "예측 기록 없음" in capsys.readouterr().out


def test_south4_flat_offers_and_actual_deal_in(capsys, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    from experiments import mahjong_ppo as ppo
    from vlm_rl.envs.mahjong.env import WinOffer

    c = Counter()
    # Seat 2 is the initial dealer, so seat 3 wins a tie against seat 0.
    view = SimpleNamespace(seat=0, dealer=1, round_index=7, scores=(200, 310, 280, 210))
    view.win = WinOffer(1000, 30, (), (), payments=(10, -10, 0, 0), ends=True)
    ppo._south4_offer(c, view, "ron", True)
    view.win = WinOffer(2000, 30, (), (), payments=(20, -20, 0, 0), ends=True)
    ppo._south4_offer(c, view, "ron", True)  # Moves up to third.
    assert c["south4.ron.4.end"] == c["south4.ron.4.end.pass"] == 1
    view.seat = 1
    view.win = WinOffer(1500, 30, (), (), payments=(-5, 15, -5, -5), ends=False)
    ppo._south4_offer(c, view, "tsumo", False)
    assert c["south4.tsumo.1.continue"] == 1
    table = SimpleNamespace(
        dealer=1,
        round=7,
        phase="end",
        scores=lambda: [26000, 35000, 21000, 18000],
        result={
            "wins": [
                {
                    "kind": "ron",
                    "from": 1,
                    "seat": 0,
                    "payments": [0, 1000, 0, 0],
                    "received": 2000,
                },
                {
                    "kind": "ron",
                    "from": 1,
                    "seat": 3,
                    "payments": [0, 2000, 0, 0],
                    "received": 2000,
                },
            ]
        },
    )
    ppo._south4_result(c, table, [0, 1, 2, 3])
    assert c["south4.deal_in.1"] == c["south4.deal_in.1.stay_end"] == 1
    table.scores = lambda: [32000, 30000, 21000, 17000]
    ppo._south4_result(c, table, [0, 1, 2, 3])
    assert c["south4.deal_in.1"] == 2 and c["south4.deal_in.1.stay"] == 1
    rows = [
        {"iteration": 1, "offers.yao9": 30, "riichi.ankan.offers": 5},
        {"iteration": 2, "offers.yao9": 0, "riichi.ankan.offers": 3, **c},
    ]
    monkeypatch.setenv("COLUMNS", "80")
    display.show_selfplay(rows, compact=True)
    output = capsys.readouterr().out
    assert len(monitor.pages(output, 80, 24)) == 1
    assert "남4 1/2회 순위 유지 시 거부 론 100.0% 쯔모 0.0% 방총 후 유지 1/2" in output
    monkeypatch.setenv("COLUMNS", "160")
    display.show_selfplay(rows)
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "남4국 2국 기록 1/2갱신" in text
    assert "전체 1/1 100.0% 1/1 0/1 0.0% 0/0 1/2 50.0% 1" in text


def test_actor_winning_tags_use_settlement_types(capsys):
    from collections import Counter

    from experiments import mahjong_ppo as ppo

    counts = Counter()
    for yaku, limit, yakuman in [
        ([50, 42], 5, 2),
        ([23, 25], 0, 0),
        ([33, 32], 5, 0),
        ([31, 29], 0, 0),
    ]:
        ppo._actor_win(
            counts, {"yaku": [(k, 1) for k in yaku], "limit": limit, "yakuman": yakuman}
        )
    display._show_actor_yaku([{}, counts], False)
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "1/2회 학습 좌석 실제 화료 4건" in text
    assert "찬타 계열 3 75.0000%" in text
    assert "역만 합계 2 50.0000%" in text
    for name in (
        "량페코",
        "산안커",
        "자일색",
        "소사희",
        "사희 계열",
        "이페코 계열",
        "카조에",
        "삼색동순",
    ):
        assert name + " 1 25.0000%" in text
    counts.clear()
    for k in (44, 45, 46):
        ppo._actor_win(counts, {"yaku": [(k, 1)], "limit": 5, "yakuman": 1})
    display._show_actor_yaku([counts], False)
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "찬타 계열 1 " in text and "혼노두 0 " in text and "청노두 1 " in text
    assert "혼·청일색 2 " in text and "청일색 0 " in text and "구련보등 2 " in text
    assert "역만 합계 3 " in text
