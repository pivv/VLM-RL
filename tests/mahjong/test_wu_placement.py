"""The final-placement audit uses the actual WU action and final seat rank."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import mahjong_grp as grp
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_placement as forecast
from experiments import mahjong_wu_rank_audit as rank
from experiments import mahjong_wu_review as review
from vlm_rl.envs.mahjong import placement


def test_score_probabilities_and_resample_seed_pairs():
    p = np.array([[0.2, 0.1, 0.1, 0.6], [0.4, 0.3, 0.2, 0.1]])
    m = forecast.metrics(p, np.array([3, 1]))
    assert m["top1"] == 0.5
    assert m["nll"] == pytest.approx(-np.log(0.6 * 0.3) / 2)
    assert m["brier4"] == pytest.approx((0.4**2 + 0.1**2) / 2)
    assert m["auc4"] == 1
    assert forecast.metrics(p, np.array([3, 3]))["auc4"] is None
    assert forecast.paired_interval([1, 1], [-1.0, 1.0]) is None
    assert forecast.paired_interval([1, 1, 2, 2], [-1.0, 1.0, 0.0, 0.0]) == [0.0, 0.0]


def test_masked_copies_use_first_equivalent_preserving_red_drawn_and_declaration():
    view = SimpleNamespace(
        drawn=True,
        hand=[16, 17, 18, 19],
        choices=[
            SimpleNamespace(kind=k, tiles=[i])
            for k in ("discard", "riichi")
            for i in range(16, 20)
        ],
    )
    assert [forecast.representative(view, i) for i in range(8)] == [
        0,
        1,
        1,
        3,
        4,
        5,
        5,
        7,
    ]


def test_rank_report_from_archive_matches_actual_move_excludes_exact_and_repeats(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "arena-progress" / "0176" / "mahjax"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps({"checkpoint": "hash", "opponent": "mahjax"})
    )
    (folder / "comparison.json").write_text(
        json.dumps({"A": {"sha256": "hash"}, "pairs": 1})
    )
    (folder / "paired.json").write_text(
        json.dumps({"pairs": 1, "seeds": [{"seed": 123, "focal": 0}]})
    )
    scores = [26000, 25000, 27000, 22000]
    for side, seat in (("ppo", 0), ("mahjax", 1)):
        stem = f"123-{side}"
        game = folder / (stem + ".json")
        match = {
            "seed": 123,
            "focal": 0,
            "ranks": [4, 2, 1, 3],
            "rounds": [
                {"round": 5, "honba": 0, "scores": scores},
                {"round": 6, "honba": 0, "scores": scores},
                {"round": 6, "honba": 1, "scores": scores},
            ],
        }
        choices = [["discard", 12], ["riichi", 12]]
        win = [["pass"], ["ron", 4]]
        moves = [
            {
                "seat": seat,
                "index": 1,
                "deal": 1,
                "forced": False,
                "action": choices[1],
            },
            {
                "seat": seat,
                "index": 0,
                "deal": 2,
                "forced": False,
                "action": choices[0],
            },
            {"seat": seat, "index": 1, "deal": 2, "forced": False, "action": win[1]},
            {"seat": seat, "index": 0, "deal": 2, "forced": True, "action": choices[0]},
            {
                "seat": 1 - seat,
                "index": 0,
                "deal": 2,
                "forced": False,
                "action": choices[0],
            },
        ]
        game.write_text(json.dumps({"match": match, "moves": moves}))
        meta = {
            "version": audit.VERSION,
            "model": "hash",
            "game_sha256": review.digest(game),
            "opponent": "mahjax",
            "side": side,
            "bot": "mahjax",
            "seed": 123,
            "focal": 0,
            "oracle": False,
        }
        positions = [
            {"wu": True, "move": i, "choices": cs}
            for i, cs in enumerate([choices, choices, win])
        ]
        positions.append({"wu": False, "move": 4, "choices": choices})
        features = np.zeros((4, 2, placement.FEATURES))
        features[:, 0, 9:13] = [0.1, 0.7, 0.1, 0.1]
        features[:, 1, 9:13] = [0.1, 0.1, 0.1, 0.7]
        features[2, 1, placement.EXACT] = 1
        audit.pack(
            tmp_path / "audit-0176" / "mahjax" / (stem + ".npz"),
            meta=audit.encoded(meta),
            positions=audit.encoded(positions),
            greedy=np.array([1, 0, 1, 1]),
            **{"forecast.placement_features": features},
        )
    monkeypatch.setattr(
        rank, "evaluator", lambda *_: (grp.GlobalReward().eval(), "grp-test.pt")
    )
    report = tmp_path / "check.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank-audit",
            "--out",
            str(tmp_path),
            "--forecast",
            "--step",
            "176",
            "--opponents",
            "mahjax",
            "--grp",
            "--report",
            str(report),
        ],
    )
    rank.main()
    info = json.loads(report.read_text())["forecast"]["mahjax"]
    assert info["matched"] == 4 and info["cached_games"] == 2
    groups = info["groups"]
    assert groups["전체"]["n"] == 4 and groups["전체"]["top1"] == 0.5
    assert groups["리치 선언"]["predicted"][3] == pytest.approx(0.7)
    assert groups["같은 패 보류"]["predicted"][3] == pytest.approx(0.1)
    assert groups["남3국 3위"]["n"] == 1
    assert groups["남3국 3위"]["actual"][1] == 1
    assert "GRP" in groups["전체"]["baseline"]
    monkeypatch.setattr(sys, "argv", ["rank-audit", "--from-report", str(report)])
    rank.main()
    assert "같은 패 보류" in capsys.readouterr().out
    game.write_text(game.read_text() + " ")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank-audit",
            "--out",
            str(tmp_path),
            "--forecast",
            "--step",
            "176",
            "--opponents",
            "mahjax",
        ],
    )
    with pytest.raises(SystemExit):
        rank.main()
    assert "다른 분석 기록" in capsys.readouterr().err
