import hashlib
import json
import sys

import pytest
import torch

from experiments import mahjong_lmn as runner
from experiments import mahjong_lq as lq
from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe


def test_plan_defers_queued_mnqr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.OUT.mkdir(parents=True)
    assert not recipe.deferred("M", runner.GRP)
    runner.save(runner.OUT / "plan.json", lq.plan())
    assert recipe.deferred("M", runner.GRP) and recipe.deferred("N", runner.GRP)
    assert recipe.deferred("Q", runner.GRP)
    assert recipe.deferred("R", runner.GRP)
    assert not recipe.deferred("S", runner.GRP)
    assert not recipe.deferred("L", None)
    assert not recipe.deferred("N", runner.OUT / "other.pt")
    assert list(lq.plan()["paths"]) == ["L", "W"]
    assert list(lq.plan("S")["paths"]) == ["L", "S"]


def test_q_allows_only_new_rank_parameters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.OUT.mkdir(parents=True)
    runner.GRP.write_bytes(b"frozen")
    for name in "LQ":
        runner.folder(name).mkdir()
        cmd = recipe.command(
            runner.ARCH,
            "train",
            experiment=name,
            grp_checkpoint=runner.GRP if name == "Q" else None,
        )
        cfg = ppo.training_config(ppo.parse_args(cmd[4:])[1])
        sample = {"config": cfg, "policy": {"common": torch.ones(1)}}
        if name == "Q":
            cfg["grp_sha256"] = hashlib.sha256(runner.GRP.read_bytes()).hexdigest()
            for prefix in (
                "actor_decoder.forecast.ranks.",
                "actor_decoder.forecast.rank_project.",
                "critic_forecast.rank_project.",
            ):
                sample["policy"][prefix + "weight"] = torch.zeros(1)
        torch.save(sample, runner.checkpoint(name, 0))
    runner.verify("Q")
    sample["policy"]["common"].zero_()
    torch.save(sample, runner.checkpoint("Q", 0))
    with pytest.raises(ValueError, match="initial weights"):
        runner.verify("Q")


def test_compare_only_matched_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = []

    def record(module, *args, log):
        commands.append((module, args))
        out = args[args.index("--out") + 1]
        if module == "mahjong_duel":
            out.mkdir(parents=True)
            (out / "summary.json").write_text(json.dumps({"done": True}))

    monkeypatch.setattr(runner, "run", record)
    for step in lq.STEPS:
        assert lq.compare(step)["done"]
        module, args = commands[-1]
        assert module == "mahjong_duel"
        assert args[:2] == (runner.checkpoint("W", step), runner.checkpoint("L", step))
        assert args[args.index("--pairs") + 1] == (50 if step == runner.FINAL else 10)


@pytest.mark.parametrize("name", ["M", "N", "Q", "R"])
def test_switched_plan_rejects_old_launch_before_making_a_run(
    name, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    runner.OUT.mkdir(parents=True)
    runner.save(runner.OUT / "plan.json", lq.plan())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mahjong_recipe",
            runner.ARCH,
            "train",
            "--experiment",
            name,
            "--workers",
            "2",
            "--grp-checkpoint",
            str(runner.GRP),
        ],
    )
    with pytest.raises(SystemExit, match="deferred"):
        recipe.main()
    assert not runner.folder(name).exists()
