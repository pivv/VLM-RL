import json
import sys

import pytest
import torch

from experiments import mahjong_recipe
from experiments.mahjong_learning import (
    against_initial,
    first_hands,
    fixed,
    main,
    opening,
    opening_discard,
    probe_cases,
)
from vlm_rl.envs.mahjong.policy import MahjongPolicy


def test_held_out_probe_is_replayable_and_does_not_change_policy():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seeds = range(81, 85)
        cases = list(probe_cases(seeds))
        assert cases == list(probe_cases(seeds))
        assert {
            "defense",
            "tenpai",
            "normal",
            "one_away",
            "chi",
            "pon",
            "tenpai_from_hand",
        } <= {name for name, _, _ in cases}
        for name, ob, labels in cases:
            assert any(labels) and not all(labels)
            if name == "tenpai_from_hand":
                assert all(
                    c.tiles != (ob.hand[-1],)
                    for ok, c in zip(labels, ob.choices, strict=True)
                    if ok
                )
        for seed in seeds:
            a, _ = opening_discard(opening(seed, "tenpai"))
            b, _ = opening_discard(opening(seed, "tenpai", shuffle=True))
            assert sorted(a.hand) == sorted(b.hand)
        model = MahjongPolicy(16, 1)
        before = {name: x.clone() for name, x in model.state_dict().items()}
        data = fixed(model, cases)
        for row in data.values():
            assert 0 <= row["prob"] <= 1
            assert 0 <= row["selected"] <= row["count"] <= len(seeds)
        summary = first_hands(model, range(89, 91), "normal")
        assert summary["hands"] == 2 and summary["seat_hands"] == 8
        assert 0 <= summary["ready_after_discard"] <= 8
        assert 0 <= summary["winning_hands"] <= 2
        assert 0 <= summary["min_shanten"] <= summary["discards"]
        for sample in (True, False):
            result = against_initial(model, model, range(91, 93), sample=sample)
            assert result["policy"] == result["initial"]
            assert result["gap"] == 0
            assert result["bootstrap_95"] == [0, 0]
            assert result["seat_hands_each"] == 8
        for name, x in model.state_dict().items():
            assert torch.equal(before[name], x)
    finally:
        torch.set_num_threads(previous)


def test_probe_is_offline_and_refuses_seed_overlap(tmp_path, monkeypatch, capsys):
    model = "public_players_forecast_critic"
    cmd = mahjong_recipe.command(model, "probe", experiment="J", device="cuda", step=8)
    assert cmd[3] == "experiments.mahjong_learning"
    assert cmd[4].endswith("cuda-J/step-0000.pt")
    assert cmd[5].endswith("cuda-J/step-0008.pt")
    assert "--device" not in cmd
    (tmp_path / "config.json").write_text(
        json.dumps({"seed": 4, "updates": 4, "batch": 2})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            str(tmp_path / "step-0008.pt"),
            "--start",
            "1",
            "--seeds",
            "1",
            "--hands",
            "2",
            "--pairs",
            "1",
            "--out",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert "overlap" in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()
