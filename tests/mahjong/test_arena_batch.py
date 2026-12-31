"""Native arena uses the same wall, player-relative events and greedy action rules."""

import argparse
import json
from pathlib import Path
from threading import Barrier

import pytest
import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_arena_batch as batch
from experiments import mahjong_wu_compare as compare
from experiments.mahjong_external import ArenaTable
from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_turn, wu_wall

from .test_t_inputs import policy


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_independent_native_policies_and_private_events(device):
    with torch.inference_mode(), wt_batch.feature_backend(device):
        lanes = [batch.EventLane(1222 + i, 169) for i in range(4)]
        reference = [ArenaTable((), 1222 + i, 169) for i in range(4)]
        wu_wall.deal(lanes)
        walls = wu_wall.WallPool()
        walls.reset(lanes)
        wu_table.Engine(lanes, walls).deal(lanes)
        for family in ("WU", "WT", "WH"):
            model = policy(family).to(device)
            actions = batch.decisions(model, lanes)
            for a, t in zip(actions, reference, strict=True):
                logits = model.action_logits([t.observation])[0]
                assert a == batch.choose_greedy(t.choices, logits, model)
        calls = 0
        for _ in range(60):
            steps = []
            for t, r in zip(lanes, reference, strict=True):
                if t.phase != "play":
                    continue
                assert t.turn == r.turn
                assert list(t.private_events(t.turn)) == list(r.private_events(r.turn))
                assert t.choices == r.choices
                a = next(
                    (i for i, c in enumerate(r.choices) if c.kind in ("chi", "pon")), 0
                )
                calls += r.choices[a].kind in ("chi", "pon")
                r.play(a)
                steps.append((t, a))
            wu_turn.play_batch(steps)
        assert calls


def test_paired_match_is_replayable_with_external_seats():
    records = {}

    def publish(job, data):
        i, _ = job
        observed = data.pop("behavior")
        assert len(observed) == 4 and observed[0]["hands"] == len(
            data["match"]["rounds"]
        )
        row = json.loads(json.dumps(data, default=int))
        records[job] = arena.simulate((), 1222 + i, i % 4, row, None)["match"]

    stats = batch.play(
        [(0, "one"), (0, "two")],
        "one",
        "two",
        {},
        {"one": lambda t: 0, "two": lambda t: 0},
        start=1222,
        device="cpu",
        tables=2,
        workers=2,
        publish=publish,
        events=True,
    )
    assert stats["games"] == 2 and stats["counts"]["hands"] >= 16
    assert stats["steps_s"] > 0 and stats["estimated_256_seconds"] > 0
    assert arena.pair_row(records[0, "one"], records[0, "two"])["seed"] == 1222


@pytest.mark.parametrize("suite", ["all", "core"])
def test_concurrent_opponents_use_separate_gpu_slots(monkeypatch, suite, tmp_path):
    model = tmp_path / "model.pt"
    model.touch()
    parser = argparse.ArgumentParser()
    compare.options(parser)
    args = parser.parse_args([str(model), suite, "--arena-gpus", "2"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    barrier = Barrier(2, timeout=10)
    completed = []

    def match(local, a, b, out):
        assert a == model and local.arena_tables == 256
        completed.append((local.gpu_index, b.name))
        barrier.wait()

    monkeypatch.setattr(compare, "match", match)
    compare.compare(args)
    assert {b for _, b in completed} == set(compare.SUITES[suite])
    assert {slot for slot, _ in completed} == {0, 1}


@pytest.mark.parametrize("players", [("web", "mahjax"), ("mahjax", "web")])
def test_web_uses_cpu_workers(monkeypatch, players, capsys):
    assert compare.adapter(Path("web")) == "web"
    parser = argparse.ArgumentParser()
    compare.options(parser)
    with pytest.raises(ValueError, match="CPU"):
        compare.compare(parser.parse_args([*players, "--arena-gpus", "1"]))
    calls = []
    monkeypatch.setattr(compare, "match", lambda args, *_: calls.append(args))
    compare.compare(
        parser.parse_args(
            [*players, "--workers", "8", "--pairs", "2", "--arena-tables", "64"]
        )
    )
    assert len(calls) == 1
    assert calls[0].gpu_index is None
    assert calls[0].arena_tables == 0 and calls[0].workers == 8
    assert "최대 4탁" in capsys.readouterr().out


def test_behavior_keeps_natural_and_counted_yakuman_separate():
    from .test_riichi_kan import deal

    t = deal([0, 1, 2, 4, 5, 6, 11, 12, 13, 21, 22, 23, 28], [28])
    t.play(1)
    w = t.result["wins"][0]
    assert w["han"] is None
    wins = [
        w,
        dict(w, han=13, yakuman=0, yaku=[(1, 1), (52, 12)]),
        dict(w, yakuman=2, hand_points=96000, yaku=[(37, 13), (47, 13)]),
    ]
    stats = batch.Behavior().finish(
        {"rounds": [{"wins": [win], "actions": []} for win in wins]}
    )[w["seat"]]
    assert stats["wins"] == 3 and stats["win_points"] == 192000
    assert stats["win_han"] == 13 and stats["wins_with_han"] == 1
    assert stats["wins_yakuman"] == 2 and stats["yakuman_units"] == 3
    assert stats["yaku.37"] == 2
    json.dumps(stats, allow_nan=False)


def test_failed_verification_excludes_whole_seed_and_resumes(tmp_path, monkeypatch):
    model = tmp_path / "dummy.pt"
    model.write_bytes(b"test")
    monkeypatch.setattr(arena, "load", lambda _: torch.nn.Identity())
    monkeypatch.setattr(batch, "decisions", lambda p, tables: [0] * len(tables))
    verify = batch.verify

    def reject(seed, *args):
        if seed == 1222:
            raise TypeError("bad han")
        return verify(seed, *args)

    monkeypatch.setattr(batch, "verify", reject)
    out = tmp_path / "arena"
    cmd = [
        "past",
        "--checkpoint",
        str(model),
        "--previous",
        str(model),
        "--games",
        "2",
        "--start",
        "1222",
        "--arena-tables",
        "4",
        "--out",
        str(out),
    ]

    def read(name):
        return json.loads((out / f"{name}.json").read_text())

    arena.main(cmd + ["--skip-failed-pairs"])
    assert read("paired")["pairs"] == 1 and read("paired")["excluded_pairs"] == 1
    assert "bad han" in read("excluded")["1222"]["ppo"]
    for p in ("ppo", "past"):
        assert read("summary")[p]["games"] == 1
        assert read("all_seats")[p]["seats"] == 4
        assert read("behavior")[p]["hands"] == read("all_seats")[p]["hands"]
    monkeypatch.setattr(batch, "verify", verify)
    arena.main(cmd + ["--skip-failed-pairs"])
    assert read("paired")["pairs"] == 2 and read("excluded") == {}
    (out / "1222-past.json").write_text("broken")
    arena.main(cmd + ["--skip-failed-pairs"])
    assert read("paired")["pairs"] == 1 and read("paired")["seeds"][0]["seed"] == 1223
    for p in ("ppo", "past"):
        assert read("behavior")[p]["hands"] == read("all_seats")[p]["hands"]
    with pytest.raises(json.JSONDecodeError):
        arena.main(cmd + ["--verify-only"])


def test_rival_forecast_metrics_identical_on_replay(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import numpy as np

    from experiments import mahjong_mixed as mixed
    from experiments import mahjong_wu_backfill as backfill
    from experiments import mahjong_wu_evaluation as ev
    from experiments import mahjong_wu_scores as scores
    from experiments.mahjong_wu_scores import Scores
    from experiments.run_storage import write_json

    out = tmp_path
    tmp_path = out / "arena-progress" / "0001" / "previous"
    tmp_path.mkdir(parents=True)
    path = tmp_path / "weights.pt"
    path.write_bytes(b"test")
    model = torch.nn.Identity()
    model.decision_tokens = True
    model.opponents = True
    monkeypatch.setenv("WU_ARENA_SCORES", "1")
    monkeypatch.setattr(arena, "load", lambda _: model)

    def choose(p, tables, record=None):
        if record is not None:
            for t in tables:
                if t.choices[0].kind == "discard":
                    record[t] = Scores(
                        torch.zeros(len(t.choices)),
                        torch.full((3, 49), 0.5).numpy(),
                        torch.zeros(14).numpy(),
                        torch.full((3, 2, 3), 0.25).numpy(),
                    )
        return [0] * len(tables)

    monkeypatch.setattr(batch, "decisions", choose)
    cmd = [
        "past",
        "--checkpoint",
        str(path),
        "--previous",
        str(path),
        "--games",
        "1",
        "--start",
        "1222",
        "--arena-tables",
        "2",
        "--out",
        str(tmp_path),
    ]
    arena.main(cmd)

    def read():
        return json.loads((tmp_path / "behavior.json").read_text())

    observed = read()
    assert observed["ppo"]["forecast.tenpai.n"] > 0
    assert observed["ppo"]["forecast.ron.n"] > 0
    assert observed["ppo"]["forecast.response_hold_later_hit.n"] > 0
    assert not any(k.startswith("bin.") for k in observed["ppo"])
    assert "forecast.ron.n" not in observed["past"]
    assert "forecast.response_hold_later_hit.n" not in observed["past"]
    arena.main(cmd + ["--verify-only"])
    assert read() == observed

    # An old result has no choice breakdown and no saved hold/reach heads.
    expected = observed["ppo"]
    legacy = {
        k: v for k, v in expected.items() if not k.startswith(("riichi.", "forecast."))
    }
    write_json(tmp_path / "behavior.json", observed | {"ppo": legacy})
    sides = json.loads((tmp_path / "all_seats.json").read_text())
    refs = {"path": str(path), "sha256": ev.review.digest(path)}
    write_json(
        tmp_path / "comparison.json",
        {"pairs": 1, "A": sides["ppo"] | refs, "B": sides["past"] | refs},
    )
    write_json(out / "run.json", {"schedule": ["normal"]})
    write_json(out / "commit-0001.json", {"step": 1})
    ev.record(out, tmp_path, SimpleNamespace(step=1, matches=8192), "previous")
    journal = (out / "arena.jsonl").read_bytes()
    for record in (tmp_path / "decisions").glob("*.npz"):
        with np.load(record, allow_pickle=False) as saved:
            contents = {k: saved[k] for k in saved.files if k != "personal"}
        scores.audit.pack(record, **contents)

    args = ["--out", str(out), "--light"]
    summary = out / "arena-forecast/0001/previous/summary.json"
    backfill.main(args)
    partial = ev.review.read(summary)
    assert partial["pending"] > 0 and partial["inferred"] == 0
    assert partial["stats"]["forecast.tenpai.n"] == expected["forecast.tenpai.n"]
    assert "forecast.response_hold_later_hit.n" not in partial["stats"]
    model.action_outcomes = True
    monkeypatch.setattr(mixed, "load", lambda _: model)
    monkeypatch.setattr(wt_batch, "encode_batch", lambda m, vs: vs)
    calls = []

    def infer(m, xs, views):
        calls.extend(views)
        return None, [
            Scores(
                torch.zeros(len(v.choices)),
                np.full((3, 49), 0.5),
                np.zeros(14),
                np.full((3, 2, 3), 0.25),
            )
            for v in views
        ]

    monkeypatch.setattr(scores, "score_batch", infer)
    backfill.main(args + ["--device", "cpu"])
    full = ev.review.read(summary)
    assert full["pending"] == 0 and full["inferred"] == len(calls) == partial["pending"]
    for k, v in expected.items():
        if k.startswith(("forecast.", "riichi.")):
            assert full["stats"][k] == pytest.approx(v), k
    calls.clear()
    backfill.main(args + ["--device", "cpu", "--refresh"])
    assert not calls
    assert ev.review.read(summary)["stats"] == full["stats"]
    # No base scores on one side. Reevaluate legal ron on the original board.
    (tmp_path / "decisions/1222-ppo.npz").unlink()
    (summary.parent / "decisions/1222-ppo.npz").unlink()
    backfill.main(args + ["--device", "cpu", "--refresh"])
    assert 0 < len(calls) < full["inferred"]
    assert ev.review.read(summary)["stats"] == full["stats"]
    monkeypatch.setattr(backfill, "_pairs", lambda *a: pytest.fail("unexpected replay"))
    backfill.main(args + ["--device", "cpu"])
    assert (out / "arena.jsonl").read_bytes() == journal
    ev.show_results(out, predictor=True)
    assert "previous@1*" in capsys.readouterr().out
    write_json(summary, full | {"source": "another model or matchup"})
    ev.show_results(out, predictor=True)
    assert "previous@1*" not in capsys.readouterr().out
