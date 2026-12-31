"""Frozen WU actor probes and same-discard counterfactual estimates."""

import json
import sys

import pytest
import torch
from torch.nn import functional as F

from experiments import mahjong_wu_rank_audit as rank
from experiments import mahjong_wu_sensitivity as check
from experiments.mahjong_riichi_drills import wait_table
from experiments.mahjong_wu_riichi import threat
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import wt_batch

from .test_wu_ftt import build, mixed, ppo, setup


def test_private_probes_preserve_other_arms_and_reached_opponents():
    raw = torch.linspace(-3, -1, 3 * 4 * 23).view(1, 3, 4, 23)
    reached = torch.tensor([[True, False, False]])
    for arm, key in enumerate(("hold_hit", "hit")):
        changed = check.change_personal(raw, reached, key, 2)
        assert torch.equal(changed[:, :, 1 - arm], raw[:, :, 1 - arm])
        torch.testing.assert_close(
            changed[:, :, arm, 0].sigmoid(), 2 * raw[:, :, arm, 0].sigmoid()
        )
        assert torch.equal(changed[..., 1:], raw[..., 1:])
    swap = check.change_personal(raw, reached, "swap", None)
    assert torch.equal(swap[:, :, :2], raw[:, :, :2].flip(2))
    assert torch.equal(swap[:, :, 2:], raw[:, :, 2:])
    fold = check.change_personal(raw, reached, "fold", 2)
    assert torch.equal(raw[:, 0], fold[:, 0])
    a, b = (v[:, 1:, 1, 3:8].softmax(-1) for v in (raw, fold))
    torch.testing.assert_close(b[..., 2], a[..., 2] * 2)
    torch.testing.assert_close(b[..., 0] / b[..., 3], a[..., 0] / a[..., 3])
    income = check.change_personal(raw, reached, "income", 0.5)
    torch.testing.assert_close(
        F.softplus(income[:, :, 1, 12].mean(1)),
        F.softplus(raw[:, :, 1, 12].mean(1)) * 0.5,
    )
    draw = check.change_personal(raw, reached, "draw", 2)
    torch.testing.assert_close(
        draw[:, :, 1, 11].mean(1).sigmoid(), raw[:, :, 1, 11].mean(1).sigmoid() * 2
    )


@torch.inference_mode()
def test_frozen_actor_probes_reach_both_sides_and_restore_model(capsys):
    model = mixed.policy_from_config(
        ppo.training_config(build(setup("--ftt-model")))
    ).eval()
    # Exercise the learned seat forecast path even on a fresh model.
    model.actor_routes.weight.normal_(std=0.02)
    samples = []
    for case in (2, 4, 6):
        t, _, pair = wait_table(74950 + case, 169, 74950, case)
        samples.append(
            (t, {"seed": case, "threat": threat(t.observation), "recorded": pair[1]})
        )
    assert {info["threat"] for _, info in samples} == {"closed", "reach"}
    data = check.evaluate(samples, model, (0, 1, 0), 2, 3, 1222)
    assert len(data["rows"]) == 3
    for row in data["rows"]:
        assert row["attempts"] == [2, 2]
        assert all(0 <= p <= 1 for p in row["p"])
        assert (
            len(row["input_max_delta"]) + 1 == len(row["p"]) == len(data["probes"]) + 3
        )
        assert all(v > 0 for v in row["input_max_delta"][:4])
    brief = check.evaluate(samples, model, (0, 1, 0), 2, 3, 1222, brief=True)
    assert len(brief["probes"]) == 4
    for a, b in zip(data["rows"], brief["rows"], strict=True):
        assert b["p"] == a["p"][:5] + a["p"][-2:]
    check.display(json.loads(json.dumps(data)))
    log = capsys.readouterr().out
    assert "상대 리치  선언 여부 재현" in log
    assert "현재 교란" in log and "선언 후 방총" in log and "예측기 입력 제거" in log
    assert model.event_training is None and not model.event_seed.item()
    with wt_batch.feature_backend("cpu"):
        x = tuple(
            model._inputs(
                wt_batch.encode_batch(model, [t.observation for t, _ in samples])
            )
        )
        from types import SimpleNamespace

        state = SimpleNamespace()
        check.forward(model, x, capture=state)
        for key, factor in (("no_pair", None), ("hit", 2), ("swap", None)):
            cached = check.forward(model, x, key, factor, cached=state.opponents)
            fresh = check.forward(model, x, key, factor)
            torch.testing.assert_close(cached, fresh, rtol=0, atol=0)
        # Perturbation before the removal should no longer reach the policy,
        # including the indirect path via the placement estimator.
        for mask, keys in (
            ("no_pair", ("hit", "income", "swap")),
            ("no_reader", ("ready", "ron", "hit", "draw")),
        ):
            baseline, _ = check.forward(model, x, mask)
            for key in keys:
                with check.intervene(model, x, key, 2):
                    changed, _ = check.forward(model, x, mask)
                torch.testing.assert_close(changed, baseline, rtol=0, atol=1e-6)
        with (
            pytest.raises(RuntimeError),
            check.perturb(model, (1, 0, 0), 123),
            check.remove_forecasts(model, "no_reader"),
        ):
            raise RuntimeError("abort")
        assert model.event_training is None and not model.event_seed.item()
        assert not any(
            m._forward_pre_hooks or m._forward_hooks for m in model.modules()
        )
        with check.remove_forecasts(model, "no_reader"):
            observed = {}

            def save(module, args):
                observed["input"] = args[0]

            with model.actor_decoder.forecast.project.register_forward_pre_hook(save):
                model(x, actor_only=True)
            fields = observed["input"]
            assert not fields[..., calc.QUOTE_END : calc.EXPOSURE.stop].any()
            assert fields[..., calc.QUOTE_END - 1].any()


def test_paired_actor_report_replay_uses_only_matched_gates(
    tmp_path, capsys, monkeypatch
):
    root = {
        "seed": 4,
        "opponent": "mahjax",
        "side": "ppo",
        "move": 7,
        "deal": 1,
        "seat": 0,
        "recorded": 3,
        "threat": "reach",
    }
    data = {
        "rates": [0.01, 0.05, 0.02],
        "trials": 2,
        "probes": [["no_pair", None]],
        "rows": [
            dict(
                root,
                p=[0.9, 0.4, 0.9, 0.7],
                declare=[True, False, True, True],
                recorded_reach=True,
                input_max_delta=[1, 0, 0.1],
                attempts=[0, 2],
            )
        ],
    }
    hit = {"delta": -5000, "direct": False, "later": True}
    avoided = {"delta": 1000, "direct": False, "later": False}
    direct = {"delta": -4000, "direct": True, "later": False}
    actor = {"step": 116, "model": "same", "actor_check": data}
    trial = dict(root, trials=[[hit, avoided], [direct, direct]])
    pairs = {
        "step": 116,
        "model": "same",
        "riichi": [trial, dict(trial, side="mahjax")],
    }
    for name, report in (("a", actor), ("b", pairs)):
        (tmp_path / name).write_text(json.dumps(report))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank-audit",
            "--from-report",
            str(tmp_path / "a"),
            "--paired-riichi",
            str(tmp_path / "b"),
        ],
    )
    rank.main()
    log = capsys.readouterr().out
    assert "공통 1기회  2패산  양쪽 통과 1패산" in log
    assert "+3000.00점" in log and "-100.000%p" in log and "+1500.00점" in log
    assert "+300.00점" in log and "-10.000%p" in log
    with pytest.raises(ValueError, match="가중치"):
        check.compare_branches(actor, dict(pairs, model="different"))
    with pytest.raises(ValueError, match="공통"):
        check.compare_branches(actor, dict(pairs, riichi=[dict(trial, move=123)]))
