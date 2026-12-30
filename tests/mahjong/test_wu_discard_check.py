"""Ablation on actual legal discards, separately from the riichi probability."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_discard_check as check
from experiments import mahjong_wu_rank_audit as rank
from experiments.mahjong_riichi_drills import wait_table
from experiments.mahjong_wu_riichi import threat
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wt_batch
from vlm_rl.envs.mahjong.env import Choice

from .test_wu_ftt import build, mixed, ppo, setup


def test_labels_merge_duplicate_copies_but_preserve_red_and_double_ron(monkeypatch):
    hand = (16, 17, 18, 32)
    view = SimpleNamespace(
        choices=tuple(Choice("discard", (t,)) for t in hand)
        + (Choice("riichi", (17,)),),
        game_type=169,
        hand=hand,
        seat=2,
        seats=[SimpleNamespace(reached=s in (0, 3), melds=()) for s in range(4)],
    )
    truth = np.full((3, 63), -1)
    truth[:, 0] = [1, 1, 0]
    truth[:2, 35:37] = 1
    truth[:2, 38] = 0
    truth[:2, 49:51] = [[80, 39], [52, 20]]
    monkeypatch.setattr(check.opponents, "discard_targets", lambda *a, **k: truth)
    safe = np.zeros((4, 34))
    safe[0, 8] = 1
    monkeypatch.setattr(check, "face_safety", lambda v: safe)
    out = check.label(None, view)
    assert out["winners"] == [[3, 0], [3, 0], [3, 0], [], [3, 0]]
    assert out["cost"] == [13200, 5900, 5900, 0, 5900]
    assert out["tiles"] == [39, 5, 5, 9, 5]
    assert out["mixed"] and out["no_safe"] and out["offer"]
    safe[3, 8] = 1
    assert not check.label(None, view)["no_safe"]
    truth[0, 36] = -1
    with pytest.raises(ValueError, match="론 판정"):
        check.label(None, view)


def test_paired_exposure_counts_changes_separately_from_gate_and_repeats(capsys):
    def row(seed, a, b):
        order = [a, b, a, b]
        return {
            "seed": seed,
            "move": 7,
            "side": "ppo",
            "opponent": "epsilon",
            "threat": "reach",
            "mixed": True,
            "no_safe": True,
            "offer": True,
            "picked": order,
            "recorded": a,
            "tiles": [1, 2, 2, 1],
            "winners": [[], [2, 3], [2, 3], []],
            "cost": [0, 8000, 8000, 0],
            "declare": [False, False, True, True],
            "shanten": [int(i == 0) for i in order],
            "mass": [0.1, 0.3, 0.1, 0.3],
        }

    rows = [row(8, 0, 1), row(8, 0, 2), row(9, 1, 0), row(9, 2, 1)]
    cols = ["normal", "no_reader", "noise", "noise"]
    stats = check.contrast(rows, cols)
    entry = stats["no_reader"]
    assert (entry["changed"], entry["changed_same_gate"], entry["gate_only"]) == (
        3,
        2,
        1,
    )
    assert (entry["hits"], entry["clean_avoids"], entry["probe_avoids"]) == (3, 2, 1)
    assert (entry["clean_avoids_at_cost"], entry["probe_avoids_at_cost"]) == (2, 1)
    assert entry["points"] == 6000 and entry["mass"] == pytest.approx(0.3)
    assert entry["delta"] == 25 and entry["ci"] == [-50, 100]
    assert stats["noise"]["n"] == 8 and stats["noise"]["delta"] == 12.5
    assert stats["noise"]["ci"] == [-25, 50]
    check.display({"rows": rows, "columns": cols, "group": "all", "archived": False})
    log = capsys.readouterr().out
    assert "정상만 회피  epsilon" in log and "제거만 회피  epsilon" in log
    assert "정상 1m 1샨텐 0점 → 제거 2m 0샨텐 8,000점" in log
    assert "정상 2m 0샨텐 8,000점 → 제거 1m 1샨텐 0점" in log


def test_exposure_mass_counts_both_hold_and_declaration_and_ignores_padding():
    t, _, pair = wait_table(74952, 169, 74950, 2)
    view = t.observation
    dangerous = view.choices[pair[1]].tiles
    flags = [c.tiles == dangerous for c in view.choices]
    assert {c.kind for c in view.choices if c.tiles == dangerous} == {
        "discard",
        "riichi",
    }
    info = {"winners": [[1, 3] if flag else [] for flag in flags]}
    logits = torch.zeros(2, len(flags) + 1)
    logits[:, -1] = 20
    logits[1, pair[1]] = np.log(2)
    scored = check.result(view, info, list(pair), logits)
    assert scored["mass"] == pytest.approx(
        [sum(flags) / len(flags), (sum(flags) + 1) / (len(flags) + 1)]
    )


@torch.inference_mode()
def test_each_probe_recomputes_riichi_proposals_just_like_full_reencoding():
    model = mixed.policy_from_config(
        ppo.training_config(build(setup("--ftt-model")))
    ).eval()
    views = [
        wait_table(74950 + case, 169, 74950, case)[0].observation for case in (2, 4)
    ]
    views.append(Table((), 1222, 169).observation)
    rates = (0, 1, 0)
    with wt_batch.feature_backend("cpu"):
        scores, modes = check.predict(model, views, rates, 1, 123)
        assert scores.shape[1] == 5
        for j, key in enumerate(["normal", *check.probes.REMOVALS, "noise"]):
            if key == "normal":
                continue
            with (
                check.probes.perturb(model, rates, 123)
                if key == "noise"
                else check.probes.remove_forecasts(model, key)
            ):
                x = tuple(model._inputs(wt_batch.encode_batch(model, views)))
                fresh = model(x, actor_only=True)[0]
            torch.testing.assert_close(scores[:, j], fresh, rtol=0, atol=1e-6)
        for i, (v, mode) in enumerate(zip(views, modes, strict=True)):
            for k, c in enumerate(v.choices):
                if c.kind == "riichi" and torch.isfinite(scores[i, 0, k]):
                    assert mode[k] == 4
        assert model.event_training is None


def test_actor_json_replay_needs_no_model_and_rejects_mismatched_sources(
    tmp_path, monkeypatch, capsys
):
    t, _, pair = wait_table(74952, 169, 74950, 2)
    winner = pair[1]
    flip = next(
        i for i, c in enumerate(t.choices) if c.tiles != t.choices[winner].tiles
    )
    picked = [winner, flip, winner, flip, winner]
    row = {
        "seed": 123,
        "opponent": "mahjax",
        "side": "ppo",
        "move": 0,
        "seat": t.turn,
        "deal": 0,
        "recorded": winner,
        "threat": threat(t.observation),
        "picked": picked,
        "declare": [t.choices[i].kind == "riichi" for i in picked],
    }
    actor = {
        "step": 116,
        "model": "abc",
        "actor_check": {
            "rows": [row],
            "probes": [["no_reader", None], ["swap", None], ["hit", 2]],
            "rates": [0.01, 0.05, 0.02],
            "seed": 123,
            "trials": 1,
        },
    }
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(actor))
    folder = tmp_path / "arena-progress/0116/mahjax"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps({"opponent": "mahjax", "checkpoint": "abc"})
    )
    (folder / "comparison.json").write_text(json.dumps({"A": {"sha256": "abc"}}))
    (folder / "paired.json").write_text(
        json.dumps({"pairs": 1, "seeds": [{"seed": 123, "focal": t.turn}]})
    )
    game = {"seed": 123, "focal": t.turn, "scores": t.scores(), "ranks": [1, 2, 3, 4]}
    move = {"index": winner, "forced": False, "deal": 0}
    (folder / "123-ppo.json").write_text(json.dumps({"match": game, "moves": [move]}))

    def replay(_table, _seed, _parity, moves, *args, inspect_move):
        inspect_move(t, moves[0])
        return game

    monkeypatch.setattr(check, "play_match", replay)
    monkeypatch.setattr(
        rank.audit, "_load_model", lambda *_: pytest.fail("unexpected model load")
    )
    args = ["rank-audit", "--from-report", str(old), "--discard-check"]
    monkeypatch.setattr(sys, "argv", args + ["--report", str(new)])
    rank.main()
    data = json.loads(new.read_text())["discard_check"]
    assert data["rows"][0]["picked"] == [winner, flip, winner, winner]
    assert data["columns"] == ["normal", "no_reader", "swap", "noise"]
    assert data["archived"]
    monkeypatch.setattr(sys, "argv", ["rank-audit", "--from-report", str(new)])
    rank.main()
    assert capsys.readouterr().out.count("타패 1/1") == 2
    for target, key, value in (
        (actor, "model", "other"),
        (row, "seat", 99),
        (row, "picked", []),
    ):
        original = target[key]
        target[key] = value
        old.write_text(json.dumps(actor))
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit):
            rank.main()
        target[key] = original
