"""Frozen GRP comparisons must share matches and leave the trainer untouched."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_grp as grp
from experiments import mahjong_recovery as recovery
from experiments import mahjong_wu_backfill as backfill
from experiments import mahjong_wu_grp_eval as evaluation
from experiments import mahjong_wu_monitor as monitor
from experiments import mahjong_wu_placement as placement
from experiments.run_storage import digest, write_json


def test_equal_match_weights_and_joint_seed_intervals():
    class Keep:
        inputs = "rank"

        def __call__(self, x):
            order = (-x[:, 3:]).argsort(stable=True).argsort()
            return SimpleNamespace(ranks=torch.nn.functional.one_hot(order, 4).float())

    first = [8, 0, 0, 25000, 25000, 25000, 25000]
    a = [8, 7, 0, 40000, 30000, 20000, 10000]
    b = [8, 8, 1, 22000, 29000, 26000, 23000]
    rows = [
        (11, "mahjax", [1, 2, 3, 4], [first, a, a, a]),
        (11, "epsilon", [4, 2, 3, 1], [first, a]),
        (12, "mahjax", [4, 1, 2, 3], [first, b]),
        (13, "mahjax", [4, 1, 2, 3], [first]),
    ]
    r = evaluation.evaluate(rows, {"기준": Keep(), "현역": Keep()}, "cpu")
    assert r["matches"] == 3 and r["seeds"] == 2 and r["excluded"] == 1
    assert r["boards"] == 5
    assert r["slices"]["서장"]["boards"] == 1
    assert r["slices"]["남3·4국"]["boards"] == 4
    own = r["scores"]["현역"]
    assert own["rmse"] == pytest.approx(np.sqrt(2 * 75000**2 / 4 / 3))
    assert own["brier4"] == pytest.approx(0.5 / 3)
    assert own["top1"] == pytest.approx(5 / 6)
    assert own["probe"]["rate"] == 0
    assert r["comparisons"]["기준→현역"] == {"gain": 0, "ci": [0, 0]}
    one = evaluation.evaluate(rows[:2], {"현역": Keep()}, "cpu")
    assert one["comparisons"]["진행도→현역"]["ci"] is None


def test_bootstrap_chunks_match_original():
    seeds = np.arange(1300) % 701
    differences = np.sin(seeds + np.arange(len(seeds)))
    draws = np.random.default_rng(1222).integers(701, size=(2000, 701))
    ratios = np.bincount(seeds, weights=differences)[draws].sum(1) / np.bincount(seeds)[
        draws
    ].sum(1)
    assert (
        placement.paired_interval(seeds, differences)
        == np.quantile(ratios, [0.025, 0.975]).tolist()
    )


def _run(out):
    write_json(out / "run.json", {"schedule": ["normal"], "device": "cpu"})
    sources = []
    for i, inputs in enumerate(("rank", "gaps", "global"), 1):
        path = out / f"grp-{i}.pt"
        model = grp.GlobalReward(inputs)
        torch.save({"model": model.state_dict(), "inputs": inputs}, path)
        sources.append({"file": path.name, "sha256": digest(path), "inputs": inputs})
    with (out / "metrics.jsonl").open("w") as f:
        for i, s in enumerate(sources, 1):
            print(json.dumps({"iteration": i, "placement_source": s}), file=f)
        print('{"iteration":4,"placement_source":"progress"}', file=f)
    games = [
        {
            "seed": seed,
            "length": 8,
            "ranks": [2, 1, 3, 4],
            "boundaries": [[4, 1, 21000, 41000, 24000, 14000]],
        }
        for seed in range(66)
    ]
    state = {
        "seen": 1066,
        "last_fit": 1064,
        "games": games,
        "active": sources[-1],
        "learner": {"inputs": "global", "model": model.state_dict()},
    }
    recovery.commit(
        out, {"config": {"device": "cpu"}, "self_grp": state, "iteration": 3}, False
    )
    return sources


def test_backfill_current_old_candidate_and_monitor(tmp_path, capsys):
    sources = _run(tmp_path)
    command = ["--out", str(tmp_path), "--grp-eval"]
    before = {p: digest(p) for p in tmp_path.iterdir() if p.is_file()}
    backfill.main(command)
    assert before == {p: digest(p) for p in before}
    result = json.loads((tmp_path / "grp-eval.json").read_bytes())
    assert result["step"] == 3
    assert result["models"]["기준"]["sha256"] == sources[1]["sha256"]
    assert result["models"]["현역"]["sha256"] == sources[2]["sha256"]
    fresh = result["samples"]["자기대국"]
    assert fresh["matches"] == fresh["boards"] == 2
    assert fresh["comparisons"]["현역→후보"]["gain"] == 0
    assert "아레나" not in result["samples"]
    capsys.readouterr()
    monitor.main(["arena", "--section", "grp", "--out", str(tmp_path)])
    report = capsys.readouterr().out
    assert "기준 gaps@2" in report and "후보 global@3" in report
    assert "global 보상 적용 중" in report
    assert "자기대국 기준→현역" in report and "단조 위반" in report
    backfill.main([*command, "--baseline-step", "1"])
    assert "기준 rank@1" in capsys.readouterr().out
    assert len(list((tmp_path / "grp-eval").glob("*.json"))) == 2
    with pytest.raises(SystemExit):
        backfill.main([*command, "--baseline-step", "3"])
    (tmp_path / "grp-1.pt").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        backfill.main([*command, "--baseline-step", "1"])
    assert "불일치" in capsys.readouterr().err


def test_arena_only_selected_steps_and_no_terminal_board(tmp_path):
    args = SimpleNamespace(last=None, opponent=None, step=None)
    name = "previous"
    games = [
        {"step": i, "opponent": name, "pairs": 1, "forecast_key": str(i)}
        for i in (5, 4, 3, 2, 1)
    ]
    sources = {(g["step"], name): {} for g in games}

    def jobs(args, game, source):
        path = tmp_path / "game.json"
        write_json(
            path,
            {
                "match": {
                    "seed": 8,
                    "focal": 0,
                    "ranks": [1, 2, 3, 4],
                    "rounds": [
                        {
                            "round": 0,
                            "honba": 0,
                            "scores": [40000, 30000, 20000, 10000],
                        },
                        {"round": 1, "honba": 0, "scores": [100000, 0, 0, 0]},
                    ],
                }
            },
        )
        return (
            None,
            [(path, None, {"seed": 8, "focal": 0, "side": "ppo"}, None)],
            None,
            None,
        )

    selected, rows = evaluation._arena(args, games, sources, jobs, 4)
    assert [x["step"] for x in selected] == [4, 3, 2]
    assert rows[0][3][-1] == (8, 1, 0, 40000, 30000, 20000, 10000)
    args.step = 1
    assert len(evaluation._arena(args, games, sources, jobs, 4)[1]) == 1
