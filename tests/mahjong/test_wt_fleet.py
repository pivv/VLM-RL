"""The same learner must work with changing collectors and interrupted runs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_fleet as fleet
from experiments import mahjong_recovery as recovery
from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.rollout_pool import Pool, lock
from experiments.run_storage import atomic, digest

from .test_natural_practice import BOUNDARIES
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def test_lost_worker_and_delayed_result_do_not_duplicate_shards(tmp_path):
    master, remote = Pool(tmp_path), Pool(tmp_path)
    meta = master.publish(lambda f: f.write(b"plan"), count=2, ttl=10)
    crashed = remote.claim(meta, now=0)
    active = master.claim(meta, now=0)
    assert active.index == 1 and active.renew()
    assert master.claim(meta, now=9) is None
    replacement = master.claim(meta, now=11)
    assert replacement.index == crashed.index == 0
    assert not crashed.renew()
    assert not crashed.finish(lambda f: f.write(b"old"))
    crashed.error("must be ignored")
    assert active.finish(lambda f: f.write(b"1"))
    assert replacement.finish(lambda f: f.write(b"0"))
    assert [p.read_bytes() for p in master.wait(meta, 1)] == [b"0", b"1"]
    assert not active.finish(lambda f: f.write(b"late"))
    assert master.claim(meta) is None
    master.close(meta)
    assert remote.current() is None


def test_bad_rules_abort_and_single_learner(tmp_path):
    with (
        lock(tmp_path / "learner.lock"),
        pytest.raises(BlockingIOError),
        lock(tmp_path / "learner.lock", wait=False),
    ):
        pytest.fail("two learners acquired the same experiment")
    pool = Pool(tmp_path / "jobs")
    meta = pool.publish(lambda f: f.write(b"plan"), count=1, ttl=1)
    pool.claim(meta).error("different settlement")
    with pytest.raises(RuntimeError, match="different settlement"):
        pool.wait(meta, 1)


def test_wu_arena_keeps_exact_grp_after_rolling_checkpoints_expire(tmp_path):
    cfg = {
        "device": "cpu",
        "wu_tables": 8192,
        "wu_packing": "0x4x8",
        "wu_matches": 18_000_000,
        "wu_eval_through": 2_000_000,
        "wu_curriculum": "spiral",
        "wu_riichi_drill": "2x",
    }
    runtime = SimpleNamespace(opts=SimpleNamespace(shards=8, until=None))
    path = tmp_path / "grp-0304.pt"
    for step in (129, 130, 131):
        path.write_bytes(f"weights-{step}".encode())
        active = {"file": path.name, "sha256": digest(path)}
        state = {
            "iteration": step,
            "config": cfg,
            "self_grp": {"active": active},
            "policy": {},
        }
        fleet.Runtime.commit(runtime, tmp_path, state, False)
    assert not (tmp_path / "recovery-0129.pt").exists()
    assert [p.read_bytes() for p in (tmp_path / "arena-grp").glob("*.pt")] == [
        b"weights-129"
    ]


def test_recovery_retains_actual_replay_grp_and_curriculum(tmp_path):
    example = policy("WT").encode(deal(READY, [33]).observation)
    ring = AuxiliaryReplay(2, 42, compact=True)
    for i in range(3):
        ring.add(Example(example, None, np.zeros((4, 3), np.int8)), risk_error=i == 2)
    grp = tmp_path / "rank.pt"
    grp.write_bytes(b"frozen")
    state = {
        "config": {
            "device": "cpu",
            "league_size": 4,
            "save_every": 8,
            "out": "previous/mount",
        },
        "rollout_shards": 2,
        "self_grp": {
            "active": {"file": grp.name, "sha256": digest(grp)},
            "games": [{"boundaries": BOUNDARIES}],
        },
        "aux_replay": ring.state_dict(),
        "shuffle_rng": torch.get_rng_state(),
        "optimizer": {"state": torch.tensor(2)},
        "yaku_history": [[1, 2]],
    }
    for i in range(3):
        recovery.commit(tmp_path, dict(state, iteration=i), league=i == 0)
    assert [x.name for x in tmp_path.glob("step-*.pt")] == ["step-0000.pt"]
    latest = tmp_path / "recovery-0002.pt"
    with pytest.raises(TimeoutError), atomic(latest) as f:
        f.write(b"halfway")
        raise TimeoutError
    assert recovery.recover(tmp_path)["iteration"] == 2
    latest.write_bytes(b"truncated")
    grp.unlink()
    opts = SimpleNamespace(shards=2, out=tmp_path)
    saved = fleet.Runtime(opts).recover(tmp_path)
    assert saved["iteration"] == 1 and saved["config"]["out"] == str(tmp_path)
    assert saved["self_grp"] == state["self_grp"] and grp.read_bytes() == b"frozen"
    assert saved["yaku_history"] == state["yaku_history"]
    assert torch.equal(saved["shuffle_rng"], state["shuffle_rng"])
    assert saved["optimizer"]["state"].item() == 2
    restored = AuxiliaryReplay.restore(saved["aux_replay"])
    assert restored.cursor == ring.cursor and restored.rows == ring.rows
    assert restored.rng.random() == ring.rng.random()
    np.testing.assert_array_equal(restored.strata, ring.strata)
    opts.shards = 1
    with pytest.raises(ValueError, match="shards"):
        fleet.Runtime(opts).recover(tmp_path)
    path = tmp_path / "metrics.jsonl"
    row = b'{"iteration":1,"seconds":6}\n'
    path.write_bytes(row + b'{"iteration":2,"seconds":9}\n{"partial":"\xeb')
    assert recovery.truncate_metrics(path, 2) == 6 and path.read_bytes() == row


def test_prism_seed_and_labels_survive_transport_and_retry():
    seed = 1279
    model = policy("WT")

    def first(model, obs, draws, forecast, *, actor_only=False):
        return [(0,) if actor_only else (0, 0.0, 0.0, None) for _ in obs]

    def collect():
        labels = {}
        paths, stats = fleet.ppo.play(
            model,
            [seed],
            game_type=169,
            start="tenpai",
            contexts={seed: BOUNDARIES[1]},
            focus_only=True,
            single_round=True,
            round_rewards=True,
            supervision=labels,
            record_grp=True,
            predict=first,
            branches_per_match=1,
            prism_selection=True,
            paired_walls=True,
            rival=model,
        )
        assert stats["branch_pairs"] == 1 and "grp" not in stats
        data = fleet.pack("version", [seed], paths, stats, labels)
        for version, seeds in [("old", [seed]), ("version", [seed + 1])]:
            with pytest.raises(ValueError, match="stale"):
                fleet.unpack(data, version, seeds, {})
        new = {}
        restored, summary = fleet.unpack(data, "version", [seed], new)
        obs = restored[0].steps[0].obs
        assert summary["branch_pairs"] == 1 and obs is not paths[0].steps[0].obs
        assert list(new) == [("branch", id(obs))]
        comparison = new["branch", id(obs)]
        assert comparison == labels["branch", id(paths[0].steps[0].obs)]
        assert comparison.wall_seeds and comparison.trial_gaps
        return comparison

    assert collect() == collect()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_multi_gpu_policy_and_all_ppo_predictions(tmp_path):
    model = policy("WT").to("cuda:0").eval()
    batch = model._inputs(
        [deal(READY, [face]).observation for face in (31, 32, 33, 24)]
    )
    opts = SimpleNamespace(learner_gpus=2, until=None, out=tmp_path)
    runtime = fleet.Runtime(opts)
    assert runtime.configure(model, {}, 0)
    flags = {
        "predictions": True,
        "public_predictions": True,
        "count_predictions": True,
        "wait_predictions": True,
        "call_predictions": True,
        "forecast_predictions": True,
        "action_values": True,
        "value_logits": True,
    }
    with torch.no_grad():
        reference = model(batch, **flags)
    output = runtime.forward(batch, **flags)
    torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-4)
    (output[0][:, 0].sum() + output[1].sum()).backward()
    assert any(p.grad is not None for p in model.critic_encoder.parameters())
    assert any(p.grad is not None for p in model.encoder.parameters())
