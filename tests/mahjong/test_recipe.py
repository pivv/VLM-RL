import json
from collections import Counter

import pytest

from experiments import mahjong_recipe as recipe
from experiments.mahjong_curriculum import stage
from experiments.mahjong_ppo import parse_args, training_config


def config(name, action="train"):
    cmd = recipe.command(name, action)
    assert cmd[3] == "experiments.mahjong_ppo"
    _, args = parse_args(cmd[4:])
    return training_config(args)


def test_architecture_is_the_only_treatment_within_each_family():
    configs = {}
    for name in recipe.ARCHITECTURES:
        cfg = config(name)
        assert cfg.pop("out") == str(recipe.directory(name))
        assert cfg.pop("architecture", "shared") == name
        assert cfg["seed"] == 1222 and cfg["batch"] == 8 and cfg["updates"] == 128
        assert cfg["long"] and cfg["curriculum"] and not cfg["shuffle_opening"]
        assert cfg["round_rewards"] and cfg["gae_lambda"] == 0.95
        assert cfg["minibatch"] == 256 and cfg["epochs"] == 2
        assert cfg["aux_replay"] == 32768 and cfg["replay_steps"] == 32
        assert cfg["replay_batch"] == 128 and cfg["save_every"] == 8
        configs[name] = cfg
    assert len(set(map(recipe.directory, configs))) == len(configs)
    assert configs["public_players"] == configs["opponent_attention"]
    assert configs["public_players"] == configs["public_players_riichi"]
    # The original shared checkpoints omit the two disabled constructor flags.
    assert (
        configs["shared"] | {"opponent_history": False, "strategy_slots": 0}
        == configs["split"]
    )
    extra = set(configs["public_players"]) - configs["shared"].keys()
    assert extra == {
        "opponent_history",
        "opponent_points",
        "strategy_slots",
        "gate_balance",
        "action_tokens",
        "yaku_features",
    }
    assert configs["shared"].items() <= configs["public_players"].items()
    assert Counter(stage(i, 128) for i in range(1, 129)) == {
        "tenpai": 48,
        "one_away": 48,
        "normal": 32,
    }


@pytest.mark.parametrize("name", recipe.ARCHITECTURES)
def test_resume_and_evaluation_keep_recipe(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    out = recipe.directory(name)
    out.mkdir(parents=True)
    cfg = config(name)
    (out / "config.json").write_text(json.dumps(cfg))
    assert config(name, "resume") == cfg
    evaluation = recipe.command(name, "evaluate")
    assert evaluation[3] == "experiments.mahjong_vs_sl"
    assert str(out / "step-0128.pt") in evaluation
    assert evaluation[evaluation.index("--pairs") + 1] == "50"
    assert int(evaluation[evaluation.index("--start") + 1]) >= cfg["seed"] + 1024


def test_progress_groups_by_stage_weights_by_seats_and_skips_partial_line(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(config("public_players")))
    (tmp_path / "step-0008.pt").touch()
    (tmp_path / "step-0016.tmp").touch()
    data = [
        {"kind": "benchmark"},
        {
            "kind": "self_play",
            "iteration": 8,
            "seconds": 1,
            "matches": 8,
            "start": "tenpai",
            "wins": 4,
            "seat_rounds": 40,
        },
        {
            "kind": "self_play",
            "iteration": 9,
            "seconds": 2,
            "matches": 8,
            "start": "tenpai",
            "wins": 0,
            "seat_rounds": 80,
        },
        {
            "kind": "self_play",
            "iteration": 49,
            "seconds": 3,
            "matches": 8,
            "start": "one_away",
            "wins": 6,
            "seat_rounds": 40,
        },
    ]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, data)) + "\n{")
    report = recipe.progress(tmp_path)
    assert report["update"] == 49 and report["saved_update"] == 8
    assert report["matches"] == 24 and report["target"] == 1024
    assert report["stages"]["tenpai"]["win_rate"] == pytest.approx(4 / 120)
    assert report["stages"]["one_away"]["take_ron"] is None


def test_v2_uses_its_own_directory_and_keeps_the_optimizer_and_model(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    name = "public_players_forecast_critic"
    v1 = config(name)
    path = recipe.directory(name, "v2")
    path.mkdir(parents=True)
    cmd = recipe.command(name, "train", "v2")
    v2 = training_config(parse_args(cmd[4:])[1])
    assert v2 == v1 | {"out": str(path), "curriculum_version": "v2"}
    (path / "config.json").write_text(json.dumps(v2))
    resume = recipe.command(name, "resume", "v2")
    assert training_config(parse_args(resume[4:])[1]) == v2
    assert str(path / "step-0128.pt") in recipe.command(name, "evaluate", "v2")


def test_gpu_run_is_separate_but_keeps_all_training_settings():
    name = "public_players_forecast_critic"
    cpu = recipe.command(name, "train", "v2")
    gpu = recipe.command(name, "train", "v2", "cuda")
    cfg = training_config(parse_args(cpu[4:])[1])
    path = recipe.directory(name, "v2", "cuda")
    assert path != recipe.directory(name, "v2")
    assert training_config(parse_args(gpu[4:])[1]) == cfg | {
        "out": str(path),
        "device": "cuda",
    }
    assert str(path / "step-0128.pt") in recipe.command(name, "evaluate", "v2", "cuda")


def test_width_comparison_isolated_from_default_run():
    name = "public_players_forecast_critic"
    original = config(name)
    larger = recipe.command(name, "train", width=96)
    cfg = training_config(parse_args(larger[4:])[1])
    assert cfg == original | {"width": 96, "out": str(recipe.directory(name, width=96))}
    assert cfg["out"] != original["out"]


def test_extension_preserves_existing_curriculum_and_optimizer(tmp_path, monkeypatch):
    from experiments.mahjong_curriculum import training_stage
    from experiments.mahjong_ppo import compatible_resume, schedule

    monkeypatch.chdir(tmp_path)
    name = "public_players_forecast_critic"
    cmd = recipe.command(name, "train", experiment="L")
    original = training_config(parse_args(cmd[4:])[1])
    path = recipe.directory(name, "v3", "cpu", 96, "L")
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(original))
    assert recipe.run_plan(path) == (128, 0)
    (path / "extension.json").write_text('{"updates": 1280, "practice_updates": 384}')
    assert recipe.run_plan(path) == (1280, 384)
    cmd = recipe.command(
        name, "extend", experiment="L", updates=1280, practice_updates=384
    )
    args = parse_args(cmd[4:])[1]
    assert args.resume
    larger = training_config(args)
    assert compatible_resume(original, larger)
    assert not compatible_resume(original, larger | {"schedule_updates": 127})
    assert not compatible_resume(original, larger | {"lr": 0.1})
    assert not compatible_resume(
        larger, larger | {"updates": 1408, "practice_updates": 16}
    )
    for i in range(1, 129):
        assert training_stage(i, 128, "v3", 384) == stage(i, 128, version="v3")
    extra = Counter(training_stage(i, 128, "v3", 384) for i in range(129, 513))
    assert extra == {
        "normal": 288,
        "defense": 24,
        "yaku": 24,
        "one_away": 24,
        "mixed": 24,
    }
    assert training_stage(516, 128, "v3", 384) == "normal"
    assert schedule(0.0003, 0.00003, 1280, 128) == pytest.approx(0.00003)
