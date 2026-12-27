import os
import subprocess
import sys
import time

import pytest
import torch

from experiments import mahjong_wu_progress as live
from experiments import mahjong_wu_sample as sample
from experiments.mahjong_parallel import infer
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import latency, wt_batch

from .test_grouped_responses import chi_table
from .test_t_inputs import policy


def test_logical_ppo_timer_and_live_progress(monkeypatch):
    now = 0
    monkeypatch.setattr(latency, "perf_counter", lambda: now)
    t = latency.LearnerTimer(torch.zeros(1), 512)
    t.mark()
    for stage in ("inputs", "forward", "loss", "backward") * 2:
        now += 0.1
        t.mark(stage)
    assert t.report(0)["measured_steps"] == 0
    now = 1
    t.mark("step")
    s = t.report(1024)
    assert s["measured_steps"] == 1 and s["ms_per_step"]["forward"] == pytest.approx(
        200
    )
    assert s["rows_per_second"] == 1024
    text = live.describe(
        {
            "phase": "PPO",
            "time": time.time(),
            "current": 1024,
            "total": 2048,
            "ppo": dict(s, peak_mib=[220, 230]),
        }
    )
    assert "512행" in text and "200.0ms" in text and "GPU1 230 MiB" in text


def test_prism_progress_counts_decisions_separately_from_simulations():
    row = {
        "phase": "PRISM 정산",
        "time": time.time(),
        "current": 2135,
        "total": 2135,
        "prism_rollouts": 8540,
        "prism_repeats": 2,
        "prism_shuffle": False,
    }
    text = live.describe(row)
    assert "비교 지점 2,135/2,135" in text and "8,540분기" in text
    assert "원 패산 유지" in text
    assert "미래 패산 재배열" in live.describe(dict(row, prism_shuffle=True))


def test_nested_timing_is_exclusive_and_resets(monkeypatch):
    clock = iter([0, 1, 2, 5, 7, 8, 12, 12, 13, 14, 14])
    monkeypatch.setattr(latency, "perf_counter", lambda: next(clock))

    @latency.timed("inputs")
    def inner():
        pass

    @latency.timed("preview")
    def outer():
        inner()

    with latency.collect() as timer:
        timer.start("normal")
        outer()
        timer.batch(10)
        timer.batch(5)
        timer.finish()
        t = timer.completed["normal"]
        assert t["wall"] == {"inputs": 3, "preview": 3, "other": 6}
        assert sum(t["wall"].values()) == t["seconds"] == 12
        assert (t["p50_ms"], t["p95_ms"]) == (4000, 8000)
        assert t["steps"] == 15
        timer.start("prism")
        timer.batch(2)
        timer.finish()
        assert timer.completed["prism"]["wall"] == {"other": 1}
    assert latency.current() is None


def test_slow_batches_keep_interrupted_stage_and_gc_separate(monkeypatch):
    import gc

    now = 0
    monkeypatch.setattr(latency, "perf_counter", lambda: now)
    monkeypatch.setattr(latency, "perf_counter_ns", lambda: now * 10**9)
    t = latency.Timer()
    t.start("normal")
    for _ in range(19):
        now += 1
        t.batch(3)
    # A live progress report inside a batch must not reset its start time.
    t.switch("legal_choices")
    now += 2
    t.snapshot()
    t.gc_event("start", {"generation": 2})
    now += 1
    t.gc_event("stop", {"generation": 2})
    t.switch("round_summary")
    now += 4
    t.batch(3)
    t.finish()
    row = t.completed["normal"]
    assert row["slowest_5pct"] == {
        "batches": 1,
        "wall": {"legal_choices": 3, "round_summary": 4},
        "gc_seconds": 1,
    }
    assert row["seconds"] == sum(row["wall"].values()) == 26
    assert row["gc_collections"] == {2: 1}
    text = live.timing(row)
    assert "느린 5%" in text and "행동 목록 구성" in text and "GC" in text
    with pytest.raises(ValueError), latency.collect() as timer:
        assert timer.gc_event in gc.callbacks
        raise ValueError("stop early")
    assert timer.gc_event not in gc.callbacks


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_metrics_leave_wu_inference_unchanged(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    p = policy("WU").to(device)
    views = [Table((), 1, 169).observation, chi_table().observation]

    def choose():
        obs = wt_batch.encode_batch(p, views)
        return infer(p, obs, [0.3, 0.5], False)

    with wt_batch.feature_backend("cpu"):
        baseline = choose()
        with latency.collect() as timer:
            timer.start("normal")
            assert baseline == choose()
            timer.batch(len(views))
            timer.finish()
    t = timer.completed["normal"]
    assert all(
        t["wall"][stage] > 0
        for stage in ("encode", "kernel", "preview", "inputs", "inference")
    )
    assert sum(t["wall"].values()) == pytest.approx(t["seconds"])
    assert set(t["towers"]) == {"observer", "actor", "critic", "preview_forward"}
    assert (
        0
        < t["towers"]["preview_forward"]
        < t["towers"]["observer"] + t["towers"]["actor"]
    )
    assert "위 추론 중 후속" in live.timing(t)
    assert "p95" in live.timing(t)


def test_active_sample_uses_report_times_and_same_lease_only(capsys):
    row = {"phase": "자기대국", "steps": 3072, "time": 7, "tables": 1024, "done": 0}
    after = dict(row, steps=13312, time=47)
    sample.compare({0: ("a", row), 1: ("b", row)}, {0: ("a", after), 1: ("c", after)})
    text = capsys.readouterr().out
    assert "256.0스텝/s" in text and "4,000.0ms" in text and "수집 2" not in text
    sample.compare({0: ("a", row)}, {0: ("a", dict(after, done=1))})
    assert "배치당" not in capsys.readouterr().out
    sample.compare({0: ("a", row)}, {0: ("a", dict(after, phase="PRISM"))})
    assert "스텝/s" not in capsys.readouterr().out


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="Linux only")
def test_cpu_sample_only_counts_matching_output_folder(tmp_path):
    cmd = [
        sys.executable,
        "-c",
        "import time; time.sleep(20)",
        "experiments.mahjong_fleet",
        "collect",
        "--out",
        "run",
    ]
    with subprocess.Popen(cmd, cwd=tmp_path) as child:
        try:
            for _ in range(20):
                matches = sample.cpu_times(tmp_path / "run")
                if matches:
                    break
                time.sleep(0.01)
            assert [k[0] for k in matches] == [str(child.pid)]
            assert not sample.cpu_times(tmp_path)
        finally:
            child.terminate()


def test_feature_events_are_components_of_wall_time():
    row = {
        "batches": 2,
        "steps": 1024,
        "seconds": 2,
        "p50_ms": 1000,
        "p95_ms": 1000,
        "wall": {"kernel": 2},
        "towers": {
            "feature_upload": 0.002,
            "shape_kernel": 0.008,
            "token_kernel": 0.006,
            "feature_download": 0.004,
        },
    }
    text = live.timing(row)
    assert "입력 전송 1.0ms" in text
    assert "샨텐·쯔모 4.0ms" in text
    assert "토큰 집계 3.0ms" in text
    assert "결과 전송 2.0ms" in text
    assert "추론 내역" not in text
    assert "512.0스텝/s" in text


def test_pending_preview_measured_once_without_synchronizing():
    class Event:
        ready = False

        def __init__(self, ms):
            self.ms = ms

        def query(self):
            return self.ready

        def elapsed_time(self, end):
            assert end.ready
            return end.ms - self.ms

    with latency.collect() as timer:
        timer.start("normal")
        timer.native["device_input_batches"] = 1
        timer.preview_spans.append(tuple(map(Event, [0, 1, 5, 7])))
        first = timer.snapshot()["preview"]
        assert first["pending"] == 1 and not first["measured"]
        Event.ready = True
        done = timer.snapshot()["preview"]
        assert done["pending"] == 0 and done["measured"] == 1
        assert done["prepare"] == pytest.approx(0.001)
        assert done["infer"] == pytest.approx(0.004)
        assert done["main_join"] == pytest.approx(0.002)
        assert done["p95_ms"] == pytest.approx(5)
        assert timer.snapshot()["preview"] == done
