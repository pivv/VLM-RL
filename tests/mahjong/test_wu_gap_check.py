"""Checkpoint comparison must keep the labelled trial and relative seats fixed."""

import json
import sys

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_gap_check as check
from experiments import mahjong_wu_rank_audit as rank
from experiments.mahjong_riichi_drills import wait_table
from vlm_rl.envs.mahjong import wt_batch

from .test_wu_ftt import build, mixed, ppo, setup


def _trial(reach=2, hold=1):
    empty = {
        "direct": False,
        "later_to": [],
        "ron_from": [],
        "won": False,
        "rival_draw": False,
    }
    return [dict(empty, action=reach), dict(empty, action=hold)]


def _row(seed):
    return {
        "seed": seed,
        "threat": "reach",
        "actions": [{"index": 2}, {"index": 1}],
        "trials": [_trial()],
    }


def test_per_rival_gap_distinguishes_the_winner_and_skips_immediate_deal_ins():
    rows = [_row(7), _row(8)]
    for row in rows:
        a, b = row["trials"][0]
        a["later_to"] = [0, 1]
        b["later_to"] = [1, 2]
        row["trials"].append([a, dict(b, direct=True)])
    p = np.zeros((2, 2, 8))
    better = p.copy()
    better[:, 0, 0] = 1
    better[:, 1, 2] = 1
    result = check.score(rows, {129: better, 116: p})
    assert result["steps"] == [116, 129]
    assert result["walls"] == result["seeds"] == result["sites"] == 2
    scored = {r["label"]: r for r in result["results"]}
    hit = scored["이후 방총"]
    assert hit["predictions"] == [0, 0]
    assert hit["gains"][0] == pytest.approx(2e4 / 3)
    assert hit["intervals"][0] == pytest.approx([2e4 / 3] * 2)
    assert hit["vs_zero"] == pytest.approx([0, 2e4 / 3])
    assert scored["방총 자리평균"]["gains"] == [0]
    assert "리치 없음 방총" not in scored
    rows[0]["trials"][0].reverse()
    with pytest.raises(ValueError, match="순서"):
        check.score(rows, {116: p, 129: better})


def test_seeds_cluster_all_walls_and_both_opponents():
    rows = [_row(1), _row(1), _row(2)]
    rows[1]["threat"] = "open"
    rows[0]["trials"].append(_trial())
    rows[-1]["trials"][0][0]["won"] = True
    rows[-1]["trials"][0][1]["rival_draw"] = True
    p = np.zeros((3, 2, 8))
    q = p.copy()
    q[:, 0, 6] = 1
    result = check.score(rows, {116: p, 129: q})
    scored = {r["label"]: r for r in result["results"]}
    assert scored["내 쯔모"]["actual"] == 25
    assert scored["상대 쯔모 평균"]["actual"] == pytest.approx(-25 / 3)
    assert scored["내 쯔모"]["gains"] == [-5000]
    assert scored["내 쯔모"]["intervals"] == [[-10000, 10000]]
    assert scored["리치 없음 방총"]["intervals"] == [None]
    for row in rows:
        for trial in row["trials"]:
            trial[0]["direct"] = True
    with pytest.raises(ValueError, match="통과"):
        check.score(rows, {116: p, 129: q})


def test_history_limits_evidence_to_the_requested_step(tmp_path, monkeypatch):
    (tmp_path / "run.json").write_text("{}")
    (tmp_path / "commit-0132.json").write_text('{"step":132}')
    stage = check.arena.Stage(129, 204800, "arena-0129.pt", ())
    monkeypatch.setattr(check.arena, "plan_for_run", lambda *_: [stage])
    (tmp_path / "models").mkdir()
    path = tmp_path / "models" / stage.model
    path.touch()
    with (tmp_path / "metrics.jsonl").open("w") as stream:
        for step in range(1, 134):
            row = {"iteration": step, "start": "normal"}
            if step > 129:
                row.update(prism_response_weight=0.1, aux_prism_response_gap=0.0)
            print(json.dumps(row), file=stream)
    _, old = check._history(tmp_path, 116, 129)
    assert old["first"] is None and old["last"]["weight"] is None
    chosen, current = check._history(tmp_path, 116, 132, pinned=True)
    assert chosen == {129: path}
    assert current["first"] == 130
    assert current["active"] == current["measured"] == 3
    assert current["last"]["step"] == 132


def test_compare_cli_reuses_saved_trials_finds_pre_change_and_verifies_order(
    tmp_path, monkeypatch, capsys
):
    t, _, _ = wait_table(74952, 169, 74950, 2)
    d = next(i for i, c in enumerate(t.choices) if c.kind == "riichi")
    h = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles == t.choices[d].tiles
    )
    row = dict(
        _row(100),
        recorded=h,
        tile=t.choices[h].tiles[0],
        actions=[{"index": d}, {"index": h}],
        trials=[_trial(d, h)],
        opponent="epsilon",
    )
    config = ppo.training_config(build(setup("--ftt-model")))
    model = mixed.policy_from_config(config).eval()
    with wt_batch.feature_backend("cpu"):
        rank.visibility([(t, row)], model)
    report = {"step": 116, "model": "a", "riichi": [row]}
    source, output = tmp_path / "old.json", tmp_path / "new.json"
    source.write_text(json.dumps(report))
    (tmp_path / "commit-0129.json").write_text('{"step":129}')
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "tables_per_gpu": 1024,
                "shards": 8,
                "wu_matches": 18000000,
                "wu_eval_through": 2000000,
                "wu_packing": "0x4x8",
                "wu_curriculum": "spiral",
                "wu_riichi_drill": "2x",
            }
        )
    )
    (tmp_path / "models").mkdir()
    for i in (119, 126, 129):
        (tmp_path / f"models/arena-{i:04}.pt").touch()
    with (tmp_path / "metrics.jsonl").open("w") as f:
        for i in range(1, 130):
            data = {"iteration": i, "start": "normal"}
            if i >= 127:
                data.update(
                    prism_response_weight=0.1,
                    aux_prism_response_gap=0.01,
                    prism_response_trials=12,
                )
            print(json.dumps(data), file=f)
    monkeypatch.setattr(
        check.audit, "_games", lambda args: [(None, None, {"model": "a"})]
    )
    monkeypatch.setattr(
        check, "decisions", lambda *args: [(t.observation, None, args[-1][0])]
    )
    monkeypatch.setattr(check.audit, "_load_model", lambda *args: model)
    monkeypatch.setattr(
        rank, "evaluate", lambda *a, **k: pytest.fail("unexpected continuation")
    )
    args = ["rank-audit", "--from-report", str(source), "--compare-step", "129"]
    monkeypatch.setattr(sys, "argv", args + ["--report", str(output)])
    rank.main()
    data = json.loads(output.read_text())["gap_check"]
    assert data["steps"] == [116, 126, 129]
    assert data["history"] == {
        "first": 127,
        "measured": 3,
        "active": 3,
        "trials": 36,
        "last": {
            "step": 129,
            "revision": None,
            "weight": 0.1,
            "trials": 12,
            "gap": 0.01,
        },
    }
    for r in data["results"]:
        np.testing.assert_allclose(r["predictions"], r["predictions"][0], atol=0.00001)
    monkeypatch.setattr(sys, "argv", ["rank-audit", "--from-report", str(output)])
    rank.main()
    assert capsys.readouterr().out.count("PRISM 보조 시작 127회") == 2
    # The latest committed policy need not be an arena milestone. A metric
    # appended by the next update must not affect the comparison.
    path = tmp_path / "recovery-0130.pt"
    torch.save({"config": config, "policy": model.state_dict(), "iteration": 130}, path)
    marker = {"step": 130, "file": path.name, "sha256": check.review.digest(path)}
    pointer = tmp_path / "commit-0130.json"
    pointer.write_text(json.dumps(marker))
    with (tmp_path / "metrics.jsonl").open("a") as f:
        print(
            json.dumps(
                {
                    "iteration": 130,
                    "start": "normal",
                    "learner_session": {
                        "revision": "123456789",
                        "prism_response_weight": 0.1,
                    },
                    "aux_prism_response_gap": 0.002,
                    "aux_rival_shanten": 0.25,
                    "prism_response_trials": 20,
                }
            ),
            file=f,
        )
        print('{"iteration":131,"start":"normal","prism_response_weight":0}', file=f)
    output = tmp_path / "latest.json"
    monkeypatch.setattr(sys, "argv", args[:-1] + ["latest", "--report", str(output)])
    rank.main()
    result = json.loads(output.read_text())["gap_check"]
    assert result["steps"] == [116, 126, 130]
    assert result["hashes"]["130"] == marker["sha256"]
    assert result["history"]["measured"] == 4
    assert result["history"]["trials"] == 56
    assert result["history"]["rival_shape_start"] == 130
    log = capsys.readouterr().out
    assert "학습 코드 12345678  보조 ×0.1  수집 20분기  차이 손실 0.002000" in log
    assert "상대 샨텐·장수 보조 시작 130회" in log
    assert not (tmp_path / "review").exists()
    pointer.write_text(json.dumps(dict(marker, sha256="wrong")))
    with pytest.raises(ValueError, match="SHA-256"):
        check._committed_policy(tmp_path)
    monkeypatch.setattr(sys, "argv", args)
    row["tile"] = -1
    source.write_text(json.dumps(report))
    with pytest.raises(SystemExit):
        rank.main()
    with pytest.raises(ValueError, match="저장"):
        check._history(tmp_path, 116, 155)
