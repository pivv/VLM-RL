"""Match-clock optimization, mixed drills and fixed evaluation points."""

import ast
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_curriculum as drills
from experiments import mahjong_fleet as fleet
from experiments import mahjong_mixed as mixed
from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_wu as wu
from experiments import mahjong_wu_args as options
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_evaluation as arena
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_yaku_starts import ADVANCED, YakuStart
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import vrpo

from .test_wu_scale import build, cli


def setup(*args):
    return options.settings(
        cli("--critic-mode", "vrpo", "--practice-pack", "4", *args), 2
    )


def test_ftt_server_preset_and_staged_resume():
    plan = subprocess.check_output(
        ["bash", "scripts/mahjong_wu.sh", "ftt", "plan"],
        text=True,
        env=dict(os.environ, PYTHON_BIN=sys.executable),
    )
    cfg = ast.literal_eval(plan.splitlines()[0])
    assert cfg["input_width"] == 192
    assert "입력 192  Transformer 192  FFN 384" in plan
    assert "+30/+15/0/-45천점" in plan
    model = mixed.policy_from_config(ppo.training_config(build(cfg)))
    assert len(model.encoder.layers) + len(model.actor_decoder.decoder.layers) == 6
    assert len(model.critic_encoder.layers) + len(model.critic_decoder.layers) == 4
    assert model.actions.draw_encoder.layer == 2
    assert model.critic_features.actions.draw_encoder.layer == 1
    assert model.encoder.layers[0].self_attn.embed_dim == 192
    assert model.critic_encoder.layers[0].self_attn.embed_dim == 192
    assert model.public_encoder.layers[0].self_attn.embed_dim == 192
    assert len(model.public_encoder.layers) == 1
    reader = model.opponents.tiles
    assert reader.joint_hand and len(reader.joint_encoder.layers) == 3
    assert reader.passage is not None and reader.passage.in_features == 12
    assert model.actor_passage.in_features == 36
    assert reader.face_key is not None and reader.hand_ron is None
    assert cfg["wu_riichi_drill"] == "2x"
    assert cfg["wu_defense_weight"] == 1.5
    assert cfg["wu_ron_pair_weight"] == 0.2
    assert cfg["wu_predictor_lr_factor"] == 0.5
    assert cfg["shards"] == 8 and cfg["tables_per_gpu"] == 1024
    assert cfg["ppo_microbatch"] == 8192
    assert cfg["canonical_suits"] and model.canonical_suits
    assert plan.count("mahjax 64반장") == 72  # 70 regular checks plus two early ones
    assert "저장 후 정지" not in plan
    assert cfg["wu_matches"] == 18_000_000
    assert "22회  일반 9,600반장  wh 64반장" in plan
    assert "129회  일반 204,800반장  wh 64반장" in plan
    for step, matches, games in (
        (155, 409_600, 64),
        (233, 1_024_000, 256),
        (364, 2_048_000, 256),
        (389, 2_252_800, 64),
        (414, 2_457_600, 64),
        (439, 2_662_400, 64),
        (464, 2_867_200, 64),
        (489, 3_072_000, 256),
        (514, 3_276_800, 64),
        (739, 5_120_000, 256),
        (1364, 10_240_000, 256),
        (2239, 17_408_000, 256),
        (2289, 17_817_600, 64),
    ):
        opponents = ", ".join(
            f"{name} {games}반장"
            for name in ("previous", "mahjax", "epsilon", "miai-c")
        )
        assert f"{step}회  일반 {matches:,}반장  {opponents}" in plan
    assert "상대당 기본 20,000반장" in plan
    assert cfg["wu_eval_through"] == 2_000_000
    jobs = scale.from_config(vars(build(cfg)))
    defense_at = scale.plan_fields(jobs)["defense_prism_from"]
    assert defense_at == 45
    assert jobs[defense_at - 1].task == "normal"
    assert jobs[defense_at - 1].offset == 19200
    assert scale.stop_at(jobs, 102400) == (116, 102400)
    assert jobs[116].offset == 102400 and jobs[116].task == "normal"
    assert scale.stop_at(jobs, 204800) == (129, 204800)
    assert scale.stop_at(jobs, 2_000_000) == (357, 2_000_000)
    assert jobs[357].offset == 2_000_000
    assert len(jobs) == 2312
    assert scale.totals(jobs) == {"matches": 18_000_000, "practice_rounds": 960_000}
    assert "리치 판단 96,000국 (연습의 10.0%)" in plan
    assert [j.size for j in jobs if j.task == "riichi_drill"] == [9_600] * 5
    assert scale.stop_at(jobs, 18000000) == (len(jobs), 18000000)
    with pytest.raises(ValueError, match="exceeds"):
        scale.stop_at(jobs, 18000001)
    assert [
        (s.step, s.matches)
        for s in arena.plan_for_run(cfg)
        if s.step <= 129 and "mahjax" in dict(s.pairs)
    ] == [(110, 54400), (116, 102400), (129, 204800)]


def test_ftt_rank_reward_resume_preserves_weights_and_archived_utility(tmp_path):
    flags = options.flags(setup("--ftt-model"))
    cmd = (
        recipe.command(
            "public_players_forecast_critic",
            "train",
            experiment="WU",
            device="cpu",
            workers=1,
            batch_features="cpu",
        )[4:]
        + flags
        + ["--out", str(tmp_path)]
    )
    config = ppo.training_config(ppo.parse_args(cmd)[1])
    from experiments import mahjong_grp as grp

    assert config["rank_only"] and config["grp_branches"]
    assert config["self_grp"] == grp.WU_SELF_GRP
    assert config["self_grp"]["inputs"] == "global"
    gaps = dict(config, self_grp=grp.WU_GAPS_GRP)
    assert ppo.compatible_resume(gaps, config, completed=256)
    assert not ppo.compatible_resume(config, gaps, completed=256)
    assert not ppo.compatible_resume(
        dict(gaps, self_grp=dict(grp.WU_GAPS_GRP, lr=0.01)), config, completed=256
    )
    legacy = dict(config, self_grp=grp.SELF_GRP)
    assert ppo.compatible_resume(legacy, config, completed=256)
    assert not ppo.compatible_resume(config, legacy, completed=256)
    changed = dict(config, self_grp=dict(grp.WU_SELF_GRP, lr=0.01))
    assert not ppo.compatible_resume(config, changed, completed=256)
    assert config["rank_utility"] == [30000, 15000, 0, -45000]
    old = dict(config, rank_utility=recipe.S_UTILITY)
    assert ppo.compatible_resume(old, config, completed=256)
    assert not ppo.compatible_resume(config, old, completed=256)
    assert not ppo.compatible_resume(old, dict(config, rank_utility=[3, 2, 1, 0]))
    assert not ppo.compatible_resume(
        dict(old, decision_tokens=False), dict(config, decision_tokens=False)
    )
    write_json(tmp_path / "config.json", old)
    model = mixed.policy_from_config(old)
    optimizer = torch.optim.Adam(model.parameters())
    param = model.placement_head.readout.weight
    param.grad = torch.ones_like(param)
    optimizer.step()
    path = tmp_path / "recovery-0256.pt"
    torch.save(
        {
            "iteration": 256,
            "config": old,
            "policy": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "shuffle_rng": torch.get_rng_state(),
            "self_grp": {},
            "yaku_history": [],
        },
        path,
    )
    resumed = []

    def configure(policy, cfg, begin):
        resumed.append(begin)
        assert cfg == config and tuple(cfg["rank_utility"]) == policy.rank_utility
        torch.testing.assert_close(
            policy.placement_head.utility, torch.tensor([0.6, 0.3, 0.0, -0.9])
        )
        torch.testing.assert_close(policy.placement_head.readout.weight, param)
        return False

    runtime = SimpleNamespace(
        recover=lambda _: torch.load(path, weights_only=True), configure=configure
    )
    ppo.main(cmd + ["--resume"], runtime=runtime)
    assert resumed == [257]
    assert (
        review.read(tmp_path / "config.json")["rank_utility"] == config["rank_utility"]
    )
    archived = mixed.load(path)
    assert archived.rank_utility == tuple(recipe.S_UTILITY)
    torch.testing.assert_close(
        archived.placement_head.utility, torch.tensor([0.7, 0.1, -0.3, -0.8])
    )


def test_ftt_input_width_is_fixed_by_the_first_save():
    current = setup("--ftt-model")
    assert build(current).width == 192
    assert build(options.settings(cli("--ftt-model"), 2, current)).width == 192
    previous = dict(current)
    del previous["input_width"]
    legacy = options.settings(cli("--ftt-model"), 2, previous, completed=1)
    assert build(legacy).width == 128
    assert legacy["arch"] == current["arch"]
    with pytest.raises(ValueError, match="new --out"):
        options.settings(cli("--ftt-model", "--input-width", "192"), 2, previous)
    with pytest.raises(ValueError, match="new --out"):
        options.settings(cli("--input-width", "128"), 2, current)
    with pytest.raises(ValueError, match="input-width"):
        setup("--ftt-model", "--input-width", "191")


def test_arena_load_drops_collection_perturbations(tmp_path):
    from vlm_rl.envs.mahjong import event_forecast

    cfg = ppo.training_config(build(setup("--ftt-model")))
    policy = mixed.policy_from_config(cfg)
    event_forecast.configure(policy, (0.01, 0.05, 0.02, 1222))
    path = tmp_path / "snapshot.pt"
    torch.save({"config": cfg, "policy": policy.state_dict()}, path)
    arena_policy = mixed.load(path)
    assert not arena_policy.training and arena_policy.event_training is None
    assert event_forecast.scales(arena_policy, None, None) == (None,) * 4


def test_ftt_change_device_count_from_checkpoint(tmp_path, monkeypatch):
    args = cli(
        "--elastic-gpus",
        "--practice-pack",
        "4",
        "--critic-mode",
        "vrpo",
        "--wu-matches",
        "18000000",
    )
    cfg = options.settings(args, 8)
    prev = build(cfg)
    original = old = scale.from_config(vars(prev))
    for completed, count in [(1, 2), (2, 8), (7, 2), (10, 8), (111, 2)]:
        previous = ppo.training_config(prev)
        saved = dict(cfg, schedule=[job.task for job in old])
        cfg = options.settings(args, count, saved, completed=completed)
        current = build(cfg)
        jobs = scale.from_config(vars(current))
        assert jobs[:completed] == old[:completed]
        assert ppo.compatible_resume(
            previous, ppo.training_config(current), completed=completed
        )
        assert cfg["shards"] == count
        assert cfg["ppo_microbatch"] == 1024 * count
        assert scale.totals(jobs) == scale.totals(original)
        assert scale.stop_at(jobs, 204800)[1] == 204800
        assert (
            max(j.size for j in jobs[completed:] if j.task == "normal") == 1024 * count
        )
        assert (
            max(
                (j.size + j.extra for j in jobs[completed:] if j.task != "normal"),
                default=0,
            )
            <= 2048 * count
        )
        high = 0
        for i, job in enumerate(jobs, 1):
            first = ppo.collection_seed(current, job, i)
            assert first >= high
            high = first + job.size + job.extra
        record = {
            "config": previous,
            "iteration": completed,
            "rollout_shards": saved["shards"],
        }
        monkeypatch.setattr(
            fleet.recovery, "recover", lambda out, record=record: record
        )
        runtime = fleet.Runtime(
            SimpleNamespace(
                out=tmp_path,
                shards=count,
                workers=count,
                learner_gpus=count,
                wu_packing=cfg["wu_packing"],
            )
        )
        assert runtime.recover(tmp_path)["iteration"] == completed
        prev, old = current, jobs


def test_ftt_launcher_switches_all_ranks_from_committed_step(tmp_path, monkeypatch):
    out = tmp_path / "wu-elastic"
    monkeypatch.setenv("WU_BF16", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"GPU {i}")
    monkeypatch.setattr(wu, "gpu_indices", lambda cuda, n: list(range(n)))
    stops = []

    def watch(args, info):
        cmd = wu.fleet_command(args, info)
        for flag in ("--workers", "--learner-gpus", "--shards"):
            assert int(cmd[cmd.index(flag) + 1]) == args.gpus
        assert int(cmd[cmd.index("--ppo-microbatch") + 1]) == args.gpus * 1024
        stops.append(args.until)
        write_json(out / f"commit-{args.until:04}.json", {"step": args.until})
        return args.until

    monkeypatch.setattr(wu, "watch", watch)
    for count, target in ((8, 102400), (2, 204800)):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "wu",
                "train",
                "--out",
                str(out),
                "--skip-checks",
                "--elastic-gpus",
                "--practice-pack",
                "4",
                "--critic-mode",
                "vrpo",
                "--wu-matches",
                "18000000",
                "--gpus",
                str(count),
                "--until-matches",
                str(target),
            ],
        )
        wu.main()
    assert stops == [111, 161]
    assert review.read(out / "run.json")["wu_packing"] == "0x4x8,111x4x2"


def test_ftt_resume_keeps_first_arena_cutover_across_restarts(tmp_path, monkeypatch):
    out = tmp_path / "wu-long"
    monkeypatch.setenv("WU_BF16", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"GPU {i}")
    monkeypatch.setattr(wu, "gpu_indices", lambda cuda, n: list(range(n)))
    argv = [
        "wu",
        "train",
        "--out",
        str(out),
        "--skip-checks",
        "--gpus",
        "8",
        "--elastic-gpus",
        "--practice-pack",
        "4",
        "--critic-mode",
        "vrpo",
        "--wu-matches",
        "18000000",
        "--ftt-model",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(wu, "watch", lambda args, info: 0)
    wu.main()
    path = out / "run.json"
    old = review.read(path)
    assert old.pop("arena_legacy_through") == 0
    assert old.pop("wu_arena_align_from") == 2_048_000
    old["schedule"] = [j.task for j in scale.from_config(vars(build(old)))]
    write_json(path, old)
    for step in (399, 490):
        write_json(out / f"commit-{step:04}.json", {"step": step})
        wu.main()
        run = review.read(path)
        assert run["arena_legacy_through"] == 399
        assert run["sessions"][-1]["trio_interval"] == 40_960
        assert run["wu_arena_align_from"] == 2_457_600
        assert run["schedule"][:399] == old["schedule"][:399]
        assert len(run["schedule"]) == len(old["schedule"]) + 1
        assert [s.step for s in arena.plan_for_run(run, out) if 350 < s.step < 500] == [
            357,
            389,
            414,
            439,
            464,
            489,
        ]


def test_pause_target_is_session_only(tmp_path, monkeypatch):
    out = tmp_path / "wu-ftt"
    configs = []

    def watch(args, info):
        cmd = wu.fleet_command(args, info)
        assert int(cmd[cmd.index("--until") + 1]) == args.until
        assert info["sessions"][-1]["until"] == args.until
        assert info["goals"]["matches"] == 18_000_000
        assert len(display.session_schedule(info)) == args.until
        assert info["pause_matches"] == args.until_matches
        cfg = ppo.training_config(build(info))
        configs.append(cfg)
        assert (
            scale.totals(scale.from_config(cfg)[: args.until])["matches"]
            == args.until_matches
        )
        write_json(out / f"commit-{args.until:04}.json", {"step": args.until})
        return args.until

    monkeypatch.setattr(wu, "watch", watch)
    argv = ["wu", "train", "--out", str(out), "--device", "cpu", "--skip-checks"]
    initial = [
        "--profile",
        "large",
        "--critic-mode",
        "vrpo",
        "--wu-matches",
        "18000000",
        "--practice-pack",
        "4",
    ]
    for target, flags in (("102400", initial), ("204800", [])):
        monkeypatch.setattr(sys, "argv", [*argv, *flags, "--until-matches", target])
        wu.main()
    assert len(configs) == 2 and configs[0] == configs[1]
    assert len(review.read(out / "run.json")["sessions"]) == 2


def test_arena_chain_pauses_after_last_interim_scan(tmp_path, monkeypatch):
    out = tmp_path / "wu-ftt"
    cfg = setup("--wu-matches", "18000000")
    jobs = scale.from_config(vars(build(cfg)))
    stages = arena.plan_for_run(cfg)

    def train(cmd, check):
        assert check and cmd[2] == "train" and "--until-matches" in cmd
        write_json(
            out / "run.json",
            cfg | {"schedule": [j.task for j in jobs], "sessions": [{"until": 313}]},
        )
        (out / "models").mkdir()
        for s in stages:
            if s.step <= 313:
                (out / "models" / s.model).touch()
        write_json(out / "commit-0313.json", {"step": 313})
        (out / "complete").touch()

    matches = []

    def evaluate(out, stage, name, opponent, pairs, *rest):
        matches.append((stage.step, name, pairs))

    monkeypatch.setattr(subprocess, "run", train)
    monkeypatch.setattr(arena, "evaluate", evaluate)
    monkeypatch.setattr(arena, "refresh", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["wu", "train-arena", "--out", str(out), "--until-matches", "102400"],
    )
    wu.main()
    assert matches == [
        (s.step, name, n) for s in stages if s.step <= 313 for name, n in s.pairs
    ]


def test_short_and_full_ftt_use_the_same_schedule():
    short = build(setup())
    full = build(setup("--wu-matches", "18000000"))
    assert short.wu_lr == full.wu_lr == "ftt"
    assert short.wu_lr_horizon == full.wu_lr_horizon == 18_000_000
    assert short.lr == full.lr == 0.0002
    assert short.wu_curriculum == full.wu_curriculum == "spiral"
    jobs = scale.from_config(ppo.training_config(short))
    extended = scale.from_config(ppo.training_config(full))
    assert extended[: len(jobs)] == jobs
    assert scale.totals(extended) == {"matches": 18_000_000, "practice_rounds": 912000}
    assert extended[-1].size == 128
    for i, job in enumerate(jobs, 1):
        rates = scale.ftt_update(short, i)
        assert rates == scale.ftt_update(full, i)
        assert rates.actor == rates.critic == scale.learning_rate(short, i) == 2e-4
        assert rates.clip == 0.2
        if job.task != "normal":
            assert rates == scale.ftt_update(short, i - 1)
    assert rates.entropy == pytest.approx(0.03 - 0.025 * 204800 / 18_000_000)
    assert scale.ftt_rates(4_500_000, full.wu_lr_horizon).actor == 2e-4
    mid = scale.ftt_rates(9_000_000, full.wu_lr_horizon)
    assert (
        mid.actor == 1e-4
        and mid.critic == pytest.approx(2e-4 / 2**0.5)
        and mid.clip == 0.1
    )
    assert scale.ftt_update(full, full.updates) == scale.Rates(5e-5, 1e-4, 0.05, 0.005)
    marks = arena.plan_for_run(setup("--wu-matches", "18000000"))
    assert marks[-1].step == len(extended)
    assert marks[-1].matches == 18_000_000 and len(marks) < 40
    assert all(
        arena.checkpoint_name(2048, 1, s.step, **scale.plan_options(vars(full)))
        == s.model
        for s in marks
    )


def test_mixed_riichi_drill_is_opt_in_for_legacy_ftt_checkpoints():
    old = setup("--ftt-model", "--wu-riichi-drill", "wide")
    old.pop("wu_riichi_drill")
    resumed = options.settings(cli("--ftt-model"), 2, old, completed=3)
    assert resumed["wu_riichi_drill"] == "wide"
    cfg = ppo.training_config(build(resumed))
    assert "wu_riichi_drill" not in cfg
    mixed_cfg = options.settings(
        cli("--ftt-model", "--wu-riichi-drill", "mixed"), 2, old, completed=3
    )
    updated = ppo.training_config(build(mixed_cfg))
    assert updated == dict(cfg, wu_riichi_drill="mixed")
    assert ppo.compatible_resume(cfg, updated, completed=3)
    assert options.settings(cli(), 2, mixed_cfg, completed=4) == mixed_cfg
    with pytest.raises(ValueError, match="wu_riichi_drill"):
        options.settings(cli("--wu-riichi-drill", "wide"), 2, mixed_cfg, completed=4)


def test_resume_never_changes_an_existing_recipe():
    cfg = setup("--wu-lr-horizon", "6000000", "--wu-matches", "307200")
    assert options.settings(cli(), 2, cfg, completed=9) == cfg
    assert build(cfg).wu_lr_horizon == 6_000_000
    for flag, value in (
        ("--wu-lr", "updates"),
        ("--wu-lr-horizon", "5000000"),
        ("--wu-matches", "204800"),
        ("--wu-curriculum", "phased"),
    ):
        with pytest.raises(ValueError, match="new WU"):
            options.settings(cli(flag, value), 2, cfg, completed=9)
    old = {k: v for k, v in cfg.items() if k not in scale.SCHEDULE_KEYS}
    for mode in ("updates", "matches"):
        run = old | ({"wu_lr": mode} if mode == "matches" else {})
        args = build(options.settings(cli(), 2, run, completed=395))
        assert args.wu_lr == mode and args.wu_curriculum == "phased"
        assert args.lr == 0.0003 and args.final_lr == 0.00003
        assert "wu_curriculum" not in ppo.training_config(args)
    with pytest.raises(ValueError, match="horizon"):
        setup("--wu-lr-horizon", "0")


def test_spiral_keeps_exercise_coverage_offsets_and_arena():
    cfg = setup()
    jobs = scale.from_config(vars(build(cfg)))
    assert jobs[0].task == "normal" and jobs[1].task == "yaku"

    def budget(rows):
        counts = Counter()
        for j in rows:
            if j.task != "normal":
                counts[j.task] += j.size
                counts["catalogue"] += j.extra
        return counts

    original = budget(scale.plan())
    assert original["catalogue"] == 80000
    assert budget(jobs) == original
    offsets = Counter()
    for j in jobs:
        assert j.offset == offsets[j.task]
        offsets[j.task] += j.size
    for phase in range(5):
        assert budget(j for j in jobs if j.phase == phase) == {
            k: v // 5 for k, v in original.items()
        }
    assert all(j.task == "normal" for j in jobs if j.phase >= 5)
    marks = arena.plan_for_run(cfg)
    assert [m.matches for m in marks] == [m.matches for m in arena.stages(2048, 1)]
    for stages in (marks, arena.stages(2048, 1, packing="68x4")):
        assert [m.matches for m in stages if dict(m.pairs).get("mahjax") == 32] == [
            54400,
            102400,
        ]
    assert [
        m.step
        for m in arena.stages(2048, 1, packing="68x4")
        if "mahjax" in dict(m.pairs)
    ] == [351, 375]


def test_advanced_practice_reaches_scheduled_hand_and_prefetch_reproduces_it():
    args = build(setup())
    jobs = scale.from_config(vars(args))
    i = next(i for i, j in enumerate(jobs, 1) if j.phase == 4 and j.task == "one_away")
    seeds, kw, league = ppo.next_practice(args, i, [{"boundaries": []}])
    assert kw["shape_pass"] == 5 and not league
    group = seeds[:16]
    opts = fleet.practice_options(kw, group)
    policy = SimpleNamespace(rank_utility=(), decision_tokens=True)
    tables, *_, counts = ppo.play(policy, group, prepare_only=True, **opts)
    expected = Counter()
    for (seed, _), table in tables.items():
        actual = drills.shanten([int(t) // 4 for t in table.observation.hand[:-1]])
        assert actual == 1 + drills.practice_gap(seed, 5)
        expected[actual] += 1
    assert set(expected) == {1, 2, 3}
    assert all(counts[f"practice_start.shanten_{n}"] == c for n, c in expected.items())
    assert all(drills.practice_gap(seed, 1) == 0 for seed in group)


@pytest.mark.parametrize("gap", [1, 2])
def test_yakuman_routes_survive_harder_closed_starts(gap):
    seen = set()
    for pos in range(len(ADVANCED)):
        wall = list(range(136))
        scenario = YakuStart(learners=[1], advanced=True, sample=(pos, 1222), gap=gap)
        scenario(wall, np.random.RandomState(pos))
        assert sorted(wall) == list(range(136))
        original = list(range(136))
        plain = YakuStart(learners=[1], advanced=True, sample=(pos, 1222))
        plain(original, np.random.RandomState(pos))
        if scenario.shape in ("kokushi_13", "suuankou_tanki", "chuuren_9"):
            faces = [t // 4 for t in wall[14:27]]
            missing = Counter(t // 4 for t in original[14:27]) - Counter(faces)
            assert sum(missing.values()) == drills.shanten(faces) == gap
            seen.add(scenario.shape)
        elif scenario.shape.startswith(("pon_", "chi_")):
            assert wall == original and plain.focus == scenario.focus
    assert len(seen) == 3


def test_critic_adam_step_preserves_single_checkpoint_group():
    model = torch.nn.ModuleDict(
        {
            name: torch.nn.Linear(1, 1, bias=False)
            for name in ("actor", "predictor", "central", "critic_encoder")
        }
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)
    for practice in (False, True):
        before = [p.detach().clone() for p in model.parameters()]
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        vrpo.scheduled_step(model, opt, critic_lr=1e-4, practice=practice)()
        rate = 1e-5 if practice else 1e-4
        assert [
            (a - b).item() for a, b in zip(before, model.parameters())
        ] == pytest.approx([5e-5, 5e-5, rate, rate], abs=5e-8)
        state = opt.state_dict()
        assert (
            len(state["param_groups"]) == 1 and state["param_groups"][0]["lr"] == 5e-5
        )
        opt.load_state_dict(state)


def test_ftt_predictor_switches_do_not_change_saved_runs():
    old = setup(
        "--actor-width", "192", "--critic-layers", "4", "--critic-draw-gate-layer", "1"
    )
    prior = ppo.training_config(build(old))
    for field in (
        "wu_predictor_lr_factor",
        "wu_ron_pair_weight",
        "wu_defense_weight",
        "hand_ron",
        "reader_counts_only",
        "canonical_suits",
    ):
        old.pop(field)
        assert field not in prior
    resumed = options.settings(cli("--ftt-model"), 2, old, completed=124)
    assert ppo.training_config(build(resumed)) == prior
    assert resumed["arch"]["critic_width"] == resumed["arch"]["predictor_width"] == 128
    assert resumed["arch"]["predictor_layers"] == resumed["reader_layers"] == 2
    assert not resumed["reader_passage"] and resumed["wu_ron_pair_weight"] == 0
    new = setup("--ftt-model", "--wu-predictor-lr-factor", "0.5", "--hand-ron")
    args = build(options.settings(cli("--ftt-model"), 2, new))
    assert args.hand_ron and args.wu_ron_pair_weight == 0.2
    assert args.wu_predictor_lr_factor * args.lr == 1e-4
    for key, value in (
        ("--wu-predictor-lr-factor", "-1"),
        ("--wu-ron-pair-weight", "nan"),
        ("--reader-layers", "1"),
    ):
        with pytest.raises(ValueError):
            setup("--ftt-model", "--hand-ron", key, value)
    with pytest.raises(ValueError, match="new WU"):
        options.settings(cli("--wu-ron-pair-weight", "0"), 2, new)


@pytest.mark.parametrize("width", (128, 192))
def test_separate_predictor_lr_only_changes_supervised_modules(width):
    cfg = setup("--ftt-model", "--hand-ron", "--input-width", str(width))
    model = mixed.policy_from_config(ppo.training_config(build(cfg)))
    head = model.opponents
    tracked = (
        model.encoder.layers[0].linear1.weight,
        model.critic_encoder.layers[0].linear1.weight,
        model.public_in.weight
        if width == 128
        else model.public_inputs.token_input.mlp[1].weight,
        head.tiles.hand_ron[-1].weight,
        head.ron[0].weight,
        head.calls.predict[0].weight,
        head.calls.project.weight,
        model.actor_passage.weight,
        model.player_forecast.project.weight,
        model.player_forecast.discard.weight,
    )
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    before = [p.detach().clone() for p in tracked]
    for p in tracked:
        p.grad = torch.ones_like(p)
    vrpo.scheduled_step(model, opt, critic_lr=1.5e-4, predictor_lr=1e-4)()
    rates = [(a - p).mean().item() * 1e4 for a, p in zip(before, tracked, strict=True)]
    assert rates == pytest.approx([2, 1.5, 1, 1, 1, 1, 2, 2, 2, 1], abs=0.001)
    assert len(opt.state_dict()["param_groups"]) == 1


def test_same_hand_ron_ranking_and_display(capsys):
    from experiments.mahjong_wu_diagnostics import Predictions

    n = 4
    state = torch.zeros(n, 89)
    state[:, 5] = 1
    tokens = torch.zeros(n, 14, 12, dtype=torch.long)
    tokens[:, :3, 1] = torch.tensor([3, 1, 2])
    choices = torch.zeros(n, 3, 4, dtype=torch.long)
    choices[..., 0] = 1
    choices[..., 2] = torch.tensor([1, 2, 3])
    linked = torch.full((n, 1204), -1, dtype=torch.int16)
    y = linked[:, :820].view(n, 4, 205)
    from vlm_rl.envs.mahjong import opponents

    y[:, 0, 0] = 1
    y[:, 0, opponents.SAFE] = 0
    y[:, 0, 35:38] = torch.tensor([1, 0, -1])
    y[2, 0, opponents.SAFE.start] = 1
    y[3, 0, 35] = 0
    z = torch.zeros(n, 3, 139)
    z[:, 0, 1] = 1
    z[:, 0, 35] = 1
    z[1, 0, 35] = 0
    meters = Predictions()
    meters.add(
        (z, torch.zeros(n, 4, 35), torch.zeros(n, 4, 34, 5)),
        linked,
        None,
        (state, tokens, choices),
        torch.zeros(n, dtype=torch.long),
    )
    report = meters.report()
    assert report["no_safe_riichi"] == pytest.approx(
        {
            "n": 2,
            "decisions": 3,
            "wait_auc": 0,
            "ron_auc": 0.75,
            "wait_min": 2 / 3,
            "ron_min": 0.5 / 3,
        }
    )
    display.show_predictor(
        [{"iteration": 1, "start": "normal", "predictor_metrics": report}]
    )
    assert "대기 0.000  론 0.750" in capsys.readouterr().out


def test_periodic_ftt_evaluations_survive_smaller_node_and_legacy_resume():
    args = cli(
        "--elastic-gpus",
        "--practice-pack",
        "4",
        "--critic-mode",
        "vrpo",
        "--wu-matches",
        "18000000",
        "--ftt-model",
    )
    cfg = options.settings(args, 8)
    first = build(cfg)
    saved = ppo.training_config(first)
    jobs = scale.from_config(saved)
    cfg["schedule"] = [j.task for j in jobs]
    smaller = options.settings(args, 2, cfg, completed=150)
    current = build(smaller)
    after = ppo.training_config(current)
    later = scale.from_config(after)
    assert later[:150] == jobs[:150]
    assert ppo.compatible_resume(saved, after, completed=150)
    assert scale.totals(later) == scale.totals(jobs)
    end, pause = scale.stop_at(later, 2000000)
    assert pause == later[end].offset == 2000000
    assert scale.ftt_update(current, end + 1).actor == 2e-4
    high = 0
    for i, job in enumerate(later, 1):
        start = ppo.collection_seed(current, job, i)
        assert start >= high
        high = start + job.size + job.extra
    for run in (cfg, smaller):
        stages = [m for m in arena.plan_for_run(run) if 204800 <= m.matches <= 2000000]
        assert [m.matches for m in stages] == [i * 204800 for i in range(1, 10)]
        for m in stages:
            assert dict(m.pairs)["mahjax"] == (128 if m.matches == 1024000 else 32)
            assert (
                arena.checkpoint_name(
                    scale.schedule_tables(run), 1, m.step, **scale.plan_options(run)
                )
                == m.model
            )
    legacy = dict(cfg, wu_predictor_lr_factor=1)
    legacy.pop("wu_eval_through")
    legacy.pop("wu_arena_align_from")
    legacy.pop("wu_riichi_drill")
    legacy.pop("schedule")
    resumed = options.settings(args, 8, legacy, completed=124)
    assert resumed["wu_predictor_lr_factor"] == 1
    assert resumed["wu_eval_through"] is None
    assert len(scale.from_config(vars(build(resumed)))) == 2297


@pytest.mark.parametrize("completed,target", [(399, 2_457_600), (414, 2_662_400)])
def test_align_only_future_arenas_preserving_all_wall_seeds(completed, target):
    args = cli(
        "--elastic-gpus",
        "--practice-pack",
        "4",
        "--critic-mode",
        "vrpo",
        "--wu-matches",
        "18000000",
        "--ftt-model",
        "--tables-per-gpu",
        "1024",
    )
    previous = options.settings(args, 8)
    previous.pop("wu_arena_align_from")
    first = build(previous)
    original = ppo.training_config(first)
    prior = scale.from_config(original)
    previous["schedule"] = [j.task for j in prior]
    for n in (8, 3):
        run = options.settings(args, n, previous, completed=completed)
        assert run["wu_arena_align_from"] == target
        current = build(run)
        cfg = ppo.training_config(current)
        jobs = scale.from_config(cfg)
        assert ppo.compatible_resume(original, cfg, completed=completed)
        assert prior[:completed] == jobs[:completed]
        assert scale.totals(jobs) == scale.totals(prior)
        at, actual = scale.stop_at(jobs, target)
        assert actual == target
        if n == 8:
            assert jobs[at - 1].size == 4096
            assert all(j.size == 8192 for j in jobs[at:-1])
            assert jobs[-1].size == 2176
            assert not ppo.compatible_resume(original, cfg, completed=at)
        start = ppo.collection_seed(first, prior[completed], completed + 1)
        end = ppo.collection_seed(first, prior[-1], len(prior)) + prior[-1].size
        for i, job in enumerate(jobs[completed:], completed + 1):
            assert ppo.collection_seed(current, job, i) == start
            start += job.size
        assert start == end
