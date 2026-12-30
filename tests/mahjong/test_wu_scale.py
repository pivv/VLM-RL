"""Scaled WU uses real recipe arguments through export and comparison."""

import argparse
import itertools
import json
import sys
from contextlib import nullcontext
from pathlib import Path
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
    "switches",
    [
        ["--critic-mode", "vrpo", "--ppo-microbatch", "2048"],
        [
            "--critic-mode",
            "vrpo",
            "--ppo-microbatch",
            "4096",
            "--practice-minibatch",
            "8192",
        ],
        ["--critic-mode", "vrpo", "--ftt-model", "--wu-predictor-lr-factor", "0.5"],
        [
            "--critic-mode",
            "vrpo",
            "--ftt-model",
            "--wu-matches",
            "18000000",
            "--elastic-gpus",
        ],
        [
            "--critic-mode",
            "vrpo",
            "--practice-pack",
            "4",
            "--practice-tables-per-gpu",
            "1024",
            "--practice-prism-batch",
            "2048",
            "--prism-batch",
            "2048",
        ],
        ["--self-play-only", "--prism-step-share", "0.12", "--no-ron-distribution"],
        ["--no-normal-prism"],
    ],
)
def test_fleet_passes_the_preflight_recipe_to_ppo(tmp_path, monkeypatch, switches):
    config = options.settings(cli(*switches), 2)
    expected = build(config)
    received = []

    def learner(cmd, runtime):
        actual = ppo.parse_args(cmd)[1]
        assert runtime.ppo_microbatch == config["ppo_microbatch"]
        assert runtime.practice_minibatch == config["practice_minibatch"]
        for key in options.LIMITS:
            assert getattr(runtime.opts, key) == config[key]
        for key in (
            "critic_mode",
            "reader_layers",
            "reader_ffn",
            "wu_arch",
            "width",
            "oracle_forecast",
            "oracle_risk",
            "league_size",
            "prism_step_share",
            "prism_rollin",
            "no_normal_prism",
            "ron_distribution",
            "wu_tables",
            "wu_packing",
            "wu_matches",
            "wu_eval_through",
            "wu_lr",
            "wu_lr_horizon",
            "wu_curriculum",
            "wu_predictor_lr_factor",
            "wu_ron_pair_weight",
            "wu_defense_weight",
            *options.LEGACY_EVIDENCE,
            *options.EVENT_RATES,
            "aux_replay",
        ):
            assert getattr(actual, key) == getattr(expected, key)
        received.append(actual.out)

    monkeypatch.setattr(fleet, "local_workers", lambda args: nullcontext())
    monkeypatch.setattr(ppo, "main", learner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mahjong_fleet",
            "train",
            "--experiment",
            "WU",
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
            "--ppo-microbatch",
            str(config["ppo_microbatch"]),
            "--practice-minibatch",
            str(config["practice_minibatch"]),
            *(
                item
                for key in options.LIMITS
                for item in ("--" + key.replace("_", "-"), str(config[key]))
            ),
            *options.flags(config),
        ],
    )
    fleet.main()
    assert received == [tmp_path]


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


def test_width_sweep_preserves_six_layers_gate_two_and_old_runs():
    for width in (128, 160, 192, 256):
        cfg = options.settings(
            cli("--actor-width", str(width), "--critic-width", str(width)), 2
        )
        args = build(cfg)
        assert args.wu_arch == cfg["arch"] and args.reader_ffn
        assert args.wu_arch["actor_layers"] == args.wu_arch["critic_layers"] == 6
        assert (
            args.wu_arch["draw_gate_layer"]
            == args.wu_arch["critic_draw_gate_layer"]
            == 2
        )
        assert args.wu_arch["actor_width"] == args.wu_arch["critic_width"] == width
    old = dict(cfg, arch=options.ORIGINAL_ARCH)
    del old["reader_ffn"]
    old_args = build(options.settings(cli(), 2, old))
    assert not old_args.reader_ffn and old_args.wu_arch is None
    assert "wu_arch" not in ppo.training_config(old_args)
    del old["arch"]
    assert build(options.settings(cli(), 2, old)).wu_arch is None


def test_normal_ppo_is_independent_of_gpu_and_drill_count():
    cfg = options.settings(cli(), 2)
    assert cfg["normal_ppo"] == "mahjax" and cfg["ppo_microbatch"] == 256
    assert scale.optimizer_batch(cfg["normal_ppo"], "normal", 2, 2048) == (1, 8192)
    assert scale.optimizer_batch(cfg["normal_ppo"], "yaku", 2, 2048) == (2, 2048)
    legacy = {k: v for k, v in cfg.items() if k not in ("normal_ppo", "ppo_microbatch")}
    old = options.settings(cli(), 2, legacy)
    assert scale.optimizer_batch(old["normal_ppo"], "normal", 2, 2048) == (2, 2048)
    active = options.settings(
        cli("--normal-ppo", "mahjax", "--ppo-microbatch", "512"), 2, legacy
    )
    assert active == dict(cfg, ppo_microbatch=512)
    boosted = cli("--normal-ppo", "mahjax", "--ppo-microbatch", "4096")
    assert options.settings(boosted, 2, legacy) == dict(cfg, ppo_microbatch=4096)
    assert options.settings(cli(), 1, active) == active
    assert options.flags(active) == options.flags(old)
    assert len(list(ppo.batches(2172888, 8192, 512))) == 266 * 16


def test_practice_prefetch_matches_live_dispatch(tmp_path):
    from unittest.mock import Mock

    opts = SimpleNamespace(shards=8, check_features=False, lease=60)
    seeds = list(range(1222, 1222 + 128))
    receivers = {i: Mock() for i in range(opts.shards)}
    pool = Mock()
    runtime = SimpleNamespace(
        opts=opts, links=receivers, config={"wu_tables": 8192}, pool=pool
    )
    kw = {"single_round": True, "coverage": (seeds[96], 0, 1222)}
    fleet.Runtime.queue_practice(runtime, (seeds, kw, False))
    queued = [pipe.send.call_args.args[0][0] for pipe in receivers.values()]

    class Published(Exception):
        pass

    def capture(write, count, lease):
        write(tmp_path / "plan.pt")
        raise Published

    pool.publish.side_effect = capture

    def dispatch(options):
        with pytest.raises(Published):
            fleet.Runtime.collect(
                runtime,
                torch.nn.Linear(1, 1),
                seeds,
                supervision=None,
                rival=None,
                **options,
            )
        return torch.load(tmp_path / "plan.pt", weights_only=True)["groups"]

    assert queued == dispatch(kw)
    assert all(len(g) == 16 and len({s % 8 for s in g}) == 8 for g in queued)
    assert dispatch({"single_round": False}) == [seeds[i::8] for i in range(8)]


def test_collection_oom_reports_learner_memory_before_receiving_shards(monkeypatch):
    from unittest.mock import Mock

    opts = SimpleNamespace(
        shards=2, check_features=False, lease=60, timeout=5, device="cuda"
    )
    pool = Mock()
    runtime = SimpleNamespace(
        opts=opts,
        links={},
        config={"wu_tables": 2},
        pool=pool,
        device_rows=True,
        poll=None,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    mib = [12, 34000]
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: mib[i] * 2**20)

    def fail(*args, **kwargs):
        mib[0] += 5000
        raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory")

    pool.wait.side_effect = fail
    with pytest.raises(RuntimeError, match="CUDA out of memory") as caught:
        fleet.Runtime.collect(
            runtime, torch.nn.Linear(1, 1), [1, 2], supervision=None, rival=None
        )
    assert "[12, 34000]" in caught.value.__notes__[0]
    pool.close.assert_called_once_with(pool.publish.return_value)


def test_practice_batch_resume_and_ddp(monkeypatch):
    legacy = options.settings(cli("--critic-mode", "vrpo"), 8)
    assert legacy.pop("practice_minibatch") == 2048
    assert options.settings(cli(), 8, legacy)["practice_minibatch"] == 2048
    active = options.settings(cli("--practice-minibatch", "4096"), 8, legacy)
    assert active == dict(legacy, practice_minibatch=4096)
    assert options.settings(cli(), 8, active) == active
    assert options.flags(active) == options.flags(legacy)
    assert scale.optimizer_batch("mahjax", "normal", 2, 2048, 4096) == (1, 8192)
    assert scale.optimizer_batch("mahjax", "wait_drill", 2, 2048, 4096) == (2, 4096)
    monkeypatch.setenv("WU_DDP", "1")
    monkeypatch.delenv("WU_PRACTICE_DDP", raising=False)
    assert scale.use_ddp(8, "wait_drill", "vrpo")
    assert not scale.use_ddp(1, "wait_drill", "vrpo")
    assert not scale.use_ddp(8, "wait_drill", "ppo")
    monkeypatch.setenv("WU_PRACTICE_DDP", "0")
    assert not scale.use_ddp(8, "wait_drill", "vrpo")
    assert scale.use_ddp(8, "normal", "vrpo")
    monkeypatch.setenv("WU_DDP", "0")
    assert not scale.use_ddp(8, "normal", "vrpo")


def test_review_batch_uses_one_gpu_budget(monkeypatch):
    monkeypatch.delenv("WU_REVIEW_BATCH", raising=False)
    assert scale.review_batch(8192, 8) == scale.review_batch(2048, 2) == 1024
    assert scale.review_batch(8192, 1) == 1024
    assert scale.review_batch(4096, 8) == 512
    assert scale.review_batch(512, 2) == 256
    monkeypatch.setenv("WU_REVIEW_BATCH", "256")
    assert scale.review_batch(8192, 8) == 256
    monkeypatch.setenv("WU_REVIEW_BATCH", "0")
    with pytest.raises(ValueError, match="WU_REVIEW_BATCH"):
        scale.review_batch(8192, 8)


def test_rules():
    assert options.flags(options.settings(cli(), 2)) == options.flags(
        options.settings(cli(), 8)
    )
    with pytest.raises(ValueError):
        options.settings(cli("--draw-gate-layer", "6"), 2)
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
    assert policy.opponents.tiles.joint_encoder.layers[0].self_attn.embed_dim == 64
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
    assert (
        arena.resolve(out, "latest")
        == arena.resolve(folder, "latest")
        == folder / "model.pt"
    )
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


def test_reference_checkpoints():
    path = arena.resolve(Path("wh"), "curriculum")
    assert path == arena.resolve(Path("best"), "latest")
    assert sum(p.numel() for p in load(path).parameters()) == 1675652
    wt = load(arena.resolve(Path("WT"), "final"))
    assert sum(p.numel() for p in wt.parameters()) == 2208703


def test_external_compare_and_offline_verification(tmp_path, monkeypatch):
    from experiments import mahjong_arena

    parser = argparse.ArgumentParser()
    arena.options(parser)
    out = tmp_path / "compare"
    args = parser.parse_args(["wh", "epsilon", "--out", str(out)])
    calls = []

    def run(cmd, *, check, env):
        assert check and env["PYTHON_BIN"]
        calls.append(cmd)

    monkeypatch.setattr(arena.subprocess, "run", run)
    monkeypatch.setattr(arena, "ROOT", tmp_path)
    monkeypatch.setattr(mahjong_arena, "main", lambda cmd: calls.append(cmd))
    out.mkdir()
    row = {
        "rank_rates": [0.25] * 4,
        "avg_rank": 2.5,
        "agari_rate": 0.2,
        "deal_in_rate": 0.1,
    }
    write_json(out / "all_seats.json", {"ppo": row, "epsilon": row})
    write_json(out / "paired.json", {"rank_gap": 0.0, "pairs": 127})
    arena.compare(args)
    assert calls[0] == ["bash", "scripts/mahjong_opponents.sh", "epsilon"]
    cmd = calls[1][2:]
    assert (
        cmd[0] == "epsilon"
        and "--previous" not in cmd
        and cmd[cmd.index("--games") + 1] == "128"
    )
    report = review.read(out / "comparison.json")
    assert report["B"]["path"] == "epsilon"
    assert (
        report["pairs"] == 127
        and report["excluded_pairs"] == 1
        and report["requested_pairs"] == 128
    )
    assert cmd.pop() == "--skip-failed-pairs"
    write_json(out / "paired.json", {"rank_gap": 0.0, "pairs": 128})
    calls.clear()
    args.verify_only = True
    arena.compare(args)
    assert calls == [cmd + ["--verify-only"]]


def test_suite_resolves_candidate_once(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    arena.options(parser)
    args = parser.parse_args(
        [
            "wu-01",
            "all",
            "--out",
            str(tmp_path),
            "--stage",
            "latest",
            "--arena-jobs",
            "1",
        ]
    )
    refs = []
    snapshots = []

    def select(path, stage):
        snapshots.append((path.name, stage))
        return tmp_path / "model.pt"

    monkeypatch.setattr(arena, "resolve", select)
    monkeypatch.setattr(
        arena, "match", lambda args, a, b, out: refs.append((a, b.name, out))
    )
    arena.compare(args)
    assert snapshots == [("wu-01", "latest")]
    assert refs == [(tmp_path / "model.pt", b, tmp_path / b) for b in arena.SUITE]


@pytest.mark.parametrize("opponent", arena.EXTERNAL)
def test_arena_missing_files_never_download_offline(tmp_path, opponent):
    import os
    import shutil
    import subprocess
    import sys

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    setup = scripts / "mahjong_opponents.sh"
    shutil.copyfile(arena.ROOT / "scripts" / setup.name, setup)
    players = tmp_path / "runs/refs/players"
    players.mkdir(parents=True)
    (players / ".wu-ready").touch()
    curl = scripts / "curl"
    curl.write_text("#!/bin/sh\ntouch network_attempt\nexit 1\n")
    curl.chmod(0o755)
    env = dict(
        os.environ, PYTHON_BIN=sys.executable, PATH=f"{scripts}:{os.environ['PATH']}"
    )
    env.pop("WU_ARENA_OFFLINE", None)
    process = subprocess.run(
        ["bash", str(setup), opponent],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode != 0
    assert "prepare-arena" in process.stderr
    assert not (tmp_path / "network_attempt").exists()


def test_pack_remaining_drills_only_and_restore_after_another_restart():
    from experiments.mahjong_wu_evaluation import plan_for_run

    base = options.settings(cli("--critic-mode", "vrpo", "--wu-lr", "matches"), 2)
    jobs = scale.plan()
    base["schedule"] = [j.task for j in jobs]
    packed = options.settings(
        cli(
            "--practice-pack",
            "4",
            "--practice-tables-per-gpu",
            "1024",
            "--practice-prism-batch",
            "2048",
        ),
        2,
        base,
        completed=35,
    )
    assert packed["wu_packing"] == "35x4"
    assert packed["prism_batch"] == 1024
    previous = ppo.training_config(build(base))
    args = build(packed)
    cfg = ppo.training_config(args)
    assert ppo.compatible_resume(previous, cfg, completed=35)
    assert not ppo.compatible_resume(previous, cfg, completed=36)
    assert not ppo.compatible_resume(previous, dict(cfg, lr=0.1), completed=35)
    changed = scale.from_config(cfg)
    assert changed[:35] == jobs[:35]
    assert len(changed) < len(jobs)
    assert scale.totals(changed) == scale.totals(jobs)
    assert changed[35].size + changed[35].extra == 3840
    assert [j for j in changed if j.task == "normal"] == [
        j for j in jobs if j.task == "normal"
    ]
    assert recipe.planned_budget(cfg, len(changed), 0) == (204800, 912000)
    assert [s.matches for s in plan_for_run(base)] == [
        s.matches for s in plan_for_run(packed)
    ]
    assert list(review.snapshots(cfg))[-1] == len(changed)
    assert options.settings(cli(), 2, packed, completed=39) == packed
    revised = options.settings(cli("--practice-pack", "2"), 2, packed, completed=39)
    assert revised["wu_packing"] == "35x4,39x2"
    assert ppo.compatible_resume(cfg, ppo.training_config(build(revised)), completed=39)
    offsets = {}
    high = 0
    for j in changed:
        assert j.offset == offsets.get(j.task, 0)
        offsets[j.task] = j.offset + j.size
        assert (j.clock - 1) * 2048 >= high
        high = (j.clock - 1) * 2048 + j.size + j.extra
    normal = [i for i, j in enumerate(changed, 1) if j.task == "normal"]
    assert normal[1] == args.tempo_from
    assert normal[4] == args.defense_prism_from
    assert scale.learning_rate(args, normal[1]) == scale.learning_rate(build(base), 51)
