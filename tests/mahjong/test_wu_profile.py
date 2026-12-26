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
    assert "tenpai" in capsys.readouterr().out
    package = tmp_path / "packed"
    package.mkdir()
    (package / "summary.json").write_text('{"step":2}')
    (package / "metrics.jsonl.gz").write_bytes(gzip.compress(text.encode()))
    profile.show(package, 0, True)
    assert len(json.loads(capsys.readouterr().out)) == 2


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
