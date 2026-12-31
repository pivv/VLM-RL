"""Exercise the production DDP route on Gloo, including uneven seat counts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_compat as compat
from experiments import mahjong_wu_ddp as ddp
from experiments import mahjong_wu_speed as speed
from experiments.mahjong_counterfactual import Comparison
from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches, LocalParallel, batch_range
from vlm_rl.envs.mahjong.wu_rollout import Bank, Row


def test_pipeline_probe_passes_learner_devices_to_ddp(monkeypatch):
    # Simulate just the CUDA topology. Gloo alone cannot detect a missing
    # LocalParallel wrapper because all of its workers are on the CPU.
    monkeypatch.delenv("WU_LOCAL_INPUTS", raising=False)
    runtime = SimpleNamespace(forward=Mock(spec=LocalParallel, device_ids=[0, 1]))
    update = Mock()
    monkeypatch.setattr(ppo, "minibatch_update", update)
    args = SimpleNamespace(gae_lambda=0.8, opponent_aux=0.1, call_aux=0.1, q_weight=0.1)
    compat._probe_ddp_update(runtime, torch.nn.Linear(1, 1), [], args, {}, 2)
    forward = update.call_args.kwargs.get("forward")
    bank = Bank(
        torch.zeros(1, dtype=torch.int32),
        np.zeros((1, 7), dtype=np.int64),
        np.ones((1, 1), dtype=np.int64),
        [(torch.float32, torch.float32, (1,))],
    )
    steps = [SimpleNamespace(obs=Row(bank, 0))]
    plan = DeviceBatches(steps, torch.device("cpu"), labels=False, forward=forward)
    devices = [torch.device("cuda", i) for i in range(2)]
    ddp.validate_devices(devices, plan.replica_devices)
    with pytest.raises(ValueError, match=r"learners=\[\]"):
        ddp.validate_devices(devices, ())
    with pytest.raises(ValueError, match="Rollout banks="):
        ddp.validate_devices([devices[0]] * 2, plan.replica_devices)


def test_only_sparse_drills_fall_back_before_dispatch():
    plan = SimpleNamespace(
        shards=[
            SimpleNamespace(bank=SimpleNamespace(data=torch.zeros(1)), rows=range(n))
            for n in (1, 500)
        ],
        replica_devices=(),
    )

    def run(targets):
        return ddp.update(
            None,
            None,
            {"critic_mode": "vrpo"},
            plan,
            {"vector_targets": targets},
            {"n": 501, "size": 128, "microbatch": 64},
            None,
        )

    assert run(None) is None
    with pytest.raises(ddp.SparsePartition):
        run(torch.zeros(501, 4))


def test_shares_are_balanced_without_loss():
    counts = [1083000, 1089888]
    schedules = ddp.partitions(counts, 8192, 4096)
    widths = [sum(x[0] for x in turn) for turn in zip(*schedules, strict=True)]
    assert batch_range(sum(counts), 8192, 4096) == (min(widths), max(widths))
    assert batch_range(6807, 2048, 4096) == (1701, 1702)
    assert [sum(k for k, *_ in s) for s in schedules] == counts
    for left, right in zip(*schedules, strict=True):
        assert left[1:] == right[1:]
        assert left[0] + right[0] <= 4096
    assert sum(row[1] for row in schedules[0] if row[3]) == sum(counts)
    with pytest.raises(ValueError, match="at least"):
        ddp.partitions([1, 500], 128, 64)


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU DDP backend unavailable"
)
@pytest.mark.parametrize("mode", ["ppo", "vrpo"])
def test_ddp_update_keeps_uneven_branches_and_adam(monkeypatch, mode):
    monkeypatch.setenv("WU_BATCHED_GRAD_COPY", "1")
    monkeypatch.setenv("WU_DEVICE_MINIBATCH", "1")
    overrides = {}
    if mode == "vrpo":
        from experiments import mahjong_wu_args as options

        preset = options.FTT_MODEL
        overrides = {
            "architecture": {
                k: preset[k] for k in options.ORIGINAL_ARCH if k in preset
            },
            "reader_layers": preset["reader_layers"],
            "evidence": SimpleNamespace(
                input_width=preset["input_width"],
                reader_passage=True,
                reader_counts_only=True,
                canonical_suits=True,
                reader_discard_sources=True,
                rival_shape=True,
            ),
        }
    policy, args, paths, bank, _ = speed.example(1222, critic_mode=mode, **overrides)
    if mode == "vrpo":
        assert bank.frozen.shape[1] == 8 and len(bank.schema) == 22
        assert torch.isfinite(bank.frozen).all()
        before = policy.central.action.weight.detach().clone()
    config = ppo.training_config(args)
    sup = {}
    sample = []
    for n in (13, 17):
        sample.extend(speed.repeated(paths, bank, torch.device("cpu"), n, {}, sup))
    if mode == "vrpo":
        b = sample[0].steps[0].obs.bank
        b.rollin = replace(
            b,
            rows=b.rows[:6],
            layouts=b.layouts[:, :21],
            schema=b.schema[:21],
            frozen=torch.cat((b.frozen[:6, :2], torch.arange(6)[:, None]), 1).float(),
            truth=None,
            rewards=None,
            rollin=None,
        )
    # Only rank 0 has a PRISM label. Three tested actions are still one
    # decision in the global denominator and must survive the IPC handoff.
    sup["branch", id(sample[0].steps[0].obs)] = Comparison(
        0, 1, 1200, additional=(Comparison(0, 2, -1800),)
    )
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    params = [t.detach().clone() for t in policy.parameters()]

    def train(limit=8, *, freeze=False):
        return ppo.minibatch_update(
            policy,
            opt,
            sample,
            1,
            16,
            args.gae_lambda,
            supervision=sup,
            aux_weight=args.opponent_aux,
            call_weight=args.call_aux,
            branch_weight=args.branch_weight,
            q_weight=args.q_weight,
            microbatch=limit,
            freeze_predictor=freeze,
            predictor_lr=opt.param_groups[0]["lr"] / 2 if mode == "vrpo" else None,
            ron_pair_weight=0.2 if mode == "vrpo" else 0.0,
            defense_weight=1.5 if mode == "vrpo" else 1.0,
            ddp_config=config,
            progress=lambda *_a, **_kw: None,
        )

    monkeypatch.setenv("WU_JOIN_ROLLIN", "1")
    monkeypatch.setenv("WU_SKIP_TIES", "1")
    monkeypatch.setenv("WU_PERSIST_DDP", "1" if mode == "vrpo" else "0")
    monkeypatch.setenv("WU_BUCKETS", "1" if mode == "vrpo" else "0")
    with ddp.session():
        result = train()
        assert result["ppo_timing"]["batched_grad_copy"] == bool(
            ddp.wu_fast.ddp_options()
        )
        assert not result["ppo_timing"]["reused_ranks"]
        assert {float(v["step"]) for v in opt.state.values()} == {2}
        if mode == "vrpo":
            assert result["aux_rival_shanten"] > 0
            assert result["aux_rival_copies"] > 0
            assert result["predictor_metrics"]["noten_one"]["n"] > 0
            # Use the same banks as single-seat practice, without other-seat
            # targets, roll-ins, or supervised updates. Predictor Adam state
            # from normal play must also stay frozen through both epochs.
            drills = []
            labels = {}
            for n in (13, 17):
                rows = speed.repeated(paths, bank, torch.device("cpu"), n, {}, labels)
                local = rows[0].steps[0].obs.bank
                local.frozen = local.frozen[:, :3].contiguous()
                local.truth = None
                drills.extend(rows)
            labels["branch", id(drills[0].steps[0].obs)] = Comparison(0, 1, 1200)
            predictor = policy.opponents.ron[0].weight
            old = predictor.detach().clone()
            critic = policy.central.action.weight.detach().clone()
            practice = ppo.minibatch_update(
                policy,
                opt,
                drills,
                2,
                32,
                args.gae_lambda,
                supervision=labels,
                branch_weight=args.branch_weight,
                q_weight=args.q_weight,
                microbatch=8,
                ddp_config=config,
                progress=lambda *_a, **_kw: None,
            )
            timing = practice["ppo_timing"]
            assert timing["rank_pids"] == result["ppo_timing"]["rank_pids"]
            assert timing["batch_range"] == [7, 8]
            assert timing["rank_batch_range"] == [3, 5]
            assert (
                not timing["predictor_training"] and "predictor_metrics" not in practice
            )
            assert practice["ppo_prism_pairs"] == 1
            assert practice["vrpo_practice_critic_lr_factor"] == 0.1
            assert practice["vrpo_practice_own_mse"] > 0
            assert torch.equal(predictor, old)
            assert opt.state[predictor]["step"] == 2
            assert not torch.equal(policy.central.action.weight, critic)
            # Simulate an intervening change on the coordinator.
            with torch.no_grad():
                policy.central.action.weight.add_(0.1)
            opt.param_groups[0]["lr"] = 0
            expected = policy.central.action.weight.detach().clone()
            # The first update has too few live rows per microbatch to join.
            assert result["ppo_timing"].get("rollin_joint_rows", 0) == 0
            assert result["ppo_timing"]["rollin_limit_rows"] == 5
            second = train(limit=16)
            assert second["ppo_timing"]["rollin_joint_rows"] == 2
            assert second["ppo_timing"]["rollin_limit_rows"] == 3
            assert second["ppo_timing"]["rollin_ties_skipped"] == 1
            assert second["ppo_timing"]["reused_ranks"]
            assert (
                second["ppo_timing"]["rank_pids"] == result["ppo_timing"]["rank_pids"]
            )
            assert opt.state[predictor]["step"] == 4
            assert opt.state[policy.central.action.weight]["step"] == 6
            assert torch.equal(expected, policy.central.action.weight)
            # One non-tied suffix row fits in rank zero's first microbatch.
            # Check accumulation across the no_sync boundary with no suffix
            # at all on the other rank.
            b.rollin.frozen[1:5, 2] = 0
            split = train(limit=8)
            assert split["ppo_timing"]["rollin_joint_rows"] == 1
            assert split["ppo_timing"]["rollin_ties_skipped"] == 5
            assert opt.state[predictor]["step"] == 6
            assert torch.equal(expected, policy.central.action.weight)
            # A frozen fine-tuning arm still runs diagnostics, but neither the
            # weights nor Adam clocks can follow the other scheduled groups.
            opt.param_groups[0]["lr"] = args.lr
            previous = predictor.detach().clone()
            frozen = train(freeze=True)
            assert not frozen["ppo_timing"]["predictor_training"]
            assert frozen["predictor_metrics"]["noten_one"]["n"] > 0
            assert opt.state[predictor]["step"] == 6
            assert torch.equal(previous, predictor)
            assert not torch.equal(expected, policy.central.action.weight)
    assert result["ppo_steps"] == 30 and result["ppo_prism_pairs"] == 1
    if mode == "vrpo":
        assert result["vrpo_other_mse"] > 0
        assert result["aux_ron_pair"] >= 0
        assert result["prism_rollin_rows"] == 6
        assert result["rollin_nonzero_rows"] == 5
        assert result["prism_training_share"] == pytest.approx(7 / 36)
        assert result["rollin_nonzero_rate"] == pytest.approx(5 / 6)
        assert not torch.equal(before, policy.central.action.weight)
    assert result["ppo_timing"]["rank_rows"] == [13, 17]
    assert result["ppo_timing"]["backend"] == "ddp"
    assert result["branch_loss"] > 0 and result["q_gap_loss"] >= 0
    assert any(
        not torch.equal(a, b) for a, b in zip(params, policy.parameters(), strict=True)
    )
