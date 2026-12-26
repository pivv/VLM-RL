"""Scaled WU uses real recipe arguments through export and comparison."""

import argparse
import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_fleet as fleet
from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_wu_args as options
from experiments import mahjong_wu_compare as arena
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_mixed import load, policy_from_config
from experiments.run_storage import write_json
from vlm_rl.rollout import PolicyStep

from .test_grouped_responses import chi_table


def cli(*args):
    parser = argparse.ArgumentParser()
    options.options(parser)
    parser.set_defaults(device="cuda")
    return parser.parse_args(args)


def build(config):
    cmd = recipe.command(
        "public_players_forecast_critic",
        "train",
        experiment="WU",
        device="cpu",
        workers=1,
        batch_features="cpu",
    )
    return ppo.parse_args(cmd[4:] + options.flags(config))[1]


@pytest.mark.parametrize(
    "n,cap,factor", [(2, 1024, 1), (8, 256, 1), (8, 1024, 10), (2, 256, 10)]
)
def test_scaled_schedule(n, cap, factor):
    config = options.settings(
        cli("--tables-per-gpu", str(cap), "--drill-multiplier", str(factor)), n
    )
    args = build(config)
    jobs = scale.plan(n * cap, factor)
    assert len(jobs) == args.updates and jobs[0].task == "normal"
    assert args.normal_only_predictors and args.q_weight == 0.1
    cfg = ppo.training_config(args)
    assert recipe.planned_budget(cfg, args.updates, 0) == (204800, 912000 * factor)
    assert [scale.totals(jobs[:i])["matches"] for i in review.snapshots(cfg)] == [
        54400,
        102400,
        204800,
    ]
    assert sum(x.extra for x in jobs) == 80000 * factor
    assert max(x.size + x.extra for x in jobs if x.task != "normal") == n * cap // 2
    calls = 0
    for i, x in enumerate(jobs, 1):
        task, offset = ppo.scheduled_start(args, i)
        if task == "call_drill":
            assert offset == calls
            calls += x.size
    assert calls == 96000 * factor
    assert options.settings(cli(), 1, config) == config


def test_rules():
    assert options.flags(options.settings(cli(), 2)) == options.flags(
        options.settings(cli(), 8)
    )
    with pytest.raises(ValueError):
        options.settings(cli("--draw-gate-layer", "4"), 2)
    with pytest.raises(ValueError):
        options.settings(cli("--actor-width", "98"), 2)
    with pytest.raises(ValueError):
        options.settings(cli("--critic-layers", "5"), 2, options.settings(cli(), 2))
    p = argparse.ArgumentParser()
    arena.options(p)
    assert p.parse_args(["a", "b"]).pairs == 128


def test_window_bootstrap_and_gradient_batches():
    path = [PolicyStep(i, 0, 1, 0, float(i)) for i in range(5)]
    chunks = list(ppo.split_path(path, [2, 4, 5]))
    assert [x.bootstrap for x in chunks] == [2, 4, 0]
    assert [x.terminated for x in chunks] == [False, False, True]
    batches = list(ppo.batches(21, 10, 3))
    assert sum(last for _, _, _, last in batches) == 3
    assert sorted(i for batch, *_ in batches for i in batch.tolist()) == list(range(21))


def test_custom_arch_training_and_milestones(tmp_path):
    cfg = options.settings(
        cli(
            "--actor-width",
            "96",
            "--critic-width",
            "160",
            "--actor-layers",
            "3",
            "--critic-layers",
            "5",
            "--predictor-width",
            "112",
            "--predictor-layers",
            "3",
            "--draw-gate-layer",
            "2",
            "--critic-draw-gate-layer",
            "3",
            "--draw-width",
            "32",
            "--reader-width",
            "64",
        ),
        2,
    )
    args = build(cfg)
    config = ppo.training_config(args)
    policy = policy_from_config(config)
    assert policy.encoder.layers[0].self_attn.embed_dim == 96
    assert len(policy.critic_decoder.layers) == 4
    assert policy.critic_features.actions.draw_encoder.layer == 3
    assert policy.opponents.tiles.read.embed_dim == 64
    assert len(policy.public_encoder.layers) == 3
    obs = chi_table().observation
    logits, v, q = policy(policy._inputs([obs]), action_values=True)
    (logits[0, 0] + v.sum() + q[0, 0]).backward()
    assert policy.critic_decoder.alternatives.project_in.weight.grad is not None
    assert policy.actor_decoder.decoder.alternatives.project_in.weight.grad is not None
    out = tmp_path / "case"
    out.mkdir()
    schedule = [x.task for x in scale.plan()]
    write_json(out / "run.json", {"revision": "a" * 40, "schedule": schedule})
    write_json(out / "config.json", config)
    runtime = fleet.Runtime(SimpleNamespace(out=out, shards=2, until=None))
    with (out / "metrics.jsonl").open("w") as stream:
        for i, task in enumerate(schedule, 1):
            print(
                json.dumps({"iteration": i, "seconds": i, "start": task}), file=stream
            )
    for step, name in review.snapshots(config).items():
        runtime.commit(
            out,
            {"iteration": step, "config": config, "policy": policy.state_dict()},
            False,
        )
        assert (out / "models" / name).exists()
    folder = review.pack(out)
    for stage in arena.STAGES:
        source = arena.resolve(out, stage)
        model = load(arena.resolve(folder, stage))
        assert source.name == arena.STAGES[stage]
        torch.testing.assert_close(model.action_logits([obs]), logits)


def test_lr_clock_and_old_resume():
    config = options.settings(cli(), 2)
    args = build(config)
    jobs = scale.plan(args.wu_tables, args.wu_drills)
    rates = [scale.learning_rate(args, i) for i in range(1, len(jobs) + 1)]
    assert rates[0] == args.lr
    assert rates[-1] == args.final_lr
    assert all(curr <= prev for prev, curr in itertools.pairwise(rates))
    assert all(
        rates[i] == rates[i - 1] for i, x in enumerate(jobs) if x.task != "normal"
    )
    cfg = ppo.training_config(args)
    milestones = review.snapshots(cfg)
    assert [rates[i - 1] for i in milestones] == pytest.approx(
        [0.00022828125, 0.000165, 0.00003]
    )
    old = ppo.training_config(build(config | {"wu_lr": "updates"}))
    assert "wu_lr" not in old
    assert ppo.compatible_resume(old, cfg, completed=0)
    assert not ppo.compatible_resume(old, cfg, completed=1)


def test_feature_fallback_with_cuda_policy():
    cmd = recipe.command(
        "public_players_forecast_critic",
        "train",
        experiment="WU",
        device="cuda",
        workers=1,
        batch_features="cpu",
    )
    args = ppo.parse_args(cmd[4:] + options.flags(options.settings(cli(), 2)))[1]
    assert args.batch_features == "cpu" and args.device == "cuda"
    cfg = ppo.training_config(args)
    assert ppo.compatible_resume(cfg | {"batch_features": "cuda"}, cfg, completed=5)
