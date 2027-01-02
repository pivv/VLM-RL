"""The paper bundle is built from committed numerical evidence only."""

import gzip
import json
from itertools import combinations
from pathlib import Path

import pytest

from experiments import mahjong_wu_paper as paper
from experiments.run_storage import write_json


def make_run(root, name, steps, *, parent=None, zipped=False):
    out = root / ("wu-ftt-192-" + name)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "goals": {"matches": 120},
        "public_interaction": name != "placement",
        "schedule": [{}] * 20,
    }
    if parent:
        meta["fork"] = parent
    write_json(out / "run.json", meta)
    write_json(
        out / f"commit-{steps:04}.json",
        {"step": steps, "sha256": name, "file": f"recovery-{steps:04}.pt"},
    )
    rows = []
    for i in range(1, steps + 1):
        auc = {6: 0.4, 7: 0.4, 8: 0.5, 9: 0.8, 10: 0.8}.get(i, 0.7)
        row = {
            "iteration": i,
            "start": "normal",
            "matches": 10,
            "rounds": 100,
            "seat_rounds": 40,
            "wins": 8,
            "dealt_in": 4,
            "learner_session": {"gpus": ["H100"], "revision": "ab32"},
            "update_seconds": 360,
            "predictor_metrics": {
                "wait_ready": {
                    "auc": auc,
                    "mean_p": 0.03,
                    "histogram": [[1, 2], [3, 4]],
                }
            },
            "prism_effect_version": 1,
            "branch_kind.vrpo_policy_gap": 1,
            "effect.vrpo_policy_gap.repeated": 1,
            "effect.vrpo_policy_gap.actor": 1,
            "effect.vrpo_policy_gap.gain": 1,
            "branch_kind.discard": 2,
            "effect.discard.repeated": 2,
            "effect.discard.actor": 2,
            "effect.discard.gain": 1,
            "prism_kind.discard.steps": 2000,
            "effect.vrpo_policy_gap.adopt": 1,
            "effect.vrpo_policy_gap.both": 1,
            "prism_kind.vrpo_policy_gap.steps": 1000,
        }
        if i > 10:
            row.update({"riichi.ankan.offers": 10, "riichi.ankan.taken": 6})
        if i > 11:
            row.update(
                {
                    "kan.hands": 100,
                    "kan.multi.hands": 4,
                    "kan.multi.eligible": 3,
                    "kan.multi.covered": 2,
                    "riichi.ankan.matches": 10,
                    "branch_kind.riichi_ankan": 2,
                    "riichi.ankan.gap": -110,
                    "riichi.ankan.better.kan": 1,
                    "riichi.ankan.better.pass": 1,
                }
            )
        rows.append(row)
    raw = b"".join(paper.encode(r) + b"\n" for r in rows) + b'{"iteration":'
    if zipped:
        (out / "metrics.jsonl.gz").write_bytes(gzip.compress(raw))
    else:
        (out / "metrics.jsonl").write_bytes(raw)
    return out


def record(name="prob", step=12):
    return {
        "type": "arena",
        "step": step,
        "matches": 120,
        "opponent": "epsilon",
        "config": {
            "game_type": 169,
            "opponent": "epsilon",
            "rules": "tenhou",
            "start": 1234,
        },
        "result": {"pairs": 2, "A": {"sha256": name}, "B": {"sha256": None}},
        "paired": {
            "seeds": [
                {"seed": 1234 + i, "focal": i, "ranks": [1 if name == "prob" else 2, 3]}
                for i in (0, 1)
            ]
        },
    }


def arena(out, name):
    game = record(name)
    line = paper.encode(game) + b"\n"
    (out / "arena.jsonl").write_bytes(line + b'{"type":')
    dest = out / "arena-forecast" / "0012" / "epsilon"
    dest.mkdir(parents=True)
    common = {"opponent": "epsilon", "step": 12, "source": paper.sha(line)}
    write_json(
        dest / "analysis.json",
        {
            **common,
            "version": paper.analysis.VERSION,
            "sections": {"rank": "text"},
            "public": {"inputs": {"both": {"전체": {"n": 100, "changed": 5}}}},
        },
    )
    write_json(
        dest / "draw-gate.json",
        {
            **common,
            "version": paper.analysis.DRAW_VERSION,
            "source": common["source"] if name == "prob" else "obsolete",
            "draw": {
                "전체": {
                    "n": 100,
                    "changed": 4,
                    "reproduced": 99,
                    "tv": 3,
                    "masked_changed": 2,
                    "masked_tv": 1,
                },
                "리치 기회": {"n": 10, "reach": 7, "masked_reach": 8, "off": 6},
            },
        },
    )
    write_json(
        dest / "summary.json",
        {**common, "version": 1, "stats": {"forecast.ready": 0.5}},
    )
    return game


def test_capture_defaults_ancestors_and_common_seeds(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = Path("runs")
    private = {
        "source": "/previous/machine/wu-ftt-192-placement",
        "step": 5,
        "sha256": "private",
    }
    parent = {
        "source": "runs/wu-ftt-192-interaction",
        "step": 10,
        "sha256": "shared",
        "parent": private,
    }
    make_run(root, "placement", 5, zipped=True)
    make_run(root, "interaction", 10, parent=private)
    for name in ("prob", "latent"):
        out = make_run(root, name, 12, parent=parent)
        arena(out, name)
    hybrid = make_run(
        root,
        "hybrid",
        12,
        parent={
            "source": "runs/wu-ftt-192-prob",
            "step": 11,
            "sha256": "prob",
            "parent": parent,
        },
    )
    arena(hybrid, "hybrid")
    (hybrid / "grp-eval").mkdir()
    write_json(
        hybrid / "grp-eval" / "0012-v1.json",
        {
            "step": 12,
            "samples": {
                "아레나": {"matches": 100, "scores": {"현역": {"rmse": 22111}}}
            },
        },
    )
    for variant in paper.PAIR_VARIANTS:
        cfg = {
            "step": 12,
            "opponent": "self",
            "sha256": "frozen",
            "device": "cuda",
            "variant": variant,
            "start": 99,
        }
        target = hybrid / "pair-audit" / "0012-frozen" / "self"
        target.mkdir(parents=True, exist_ok=True)
        write_json(
            target / f"99-cuda-no-{variant}.json",
            {
                "config": cfg,
                "summary": {
                    "pairs": 1,
                    "rank": {"delta": 1, "ci": None},
                    "actions": {
                        "changed": 5,
                        "decisions": 40,
                        "on_declare": 4,
                        "off_declare": 3,
                        "offers": 10,
                    },
                    "last": {"delta": -1},
                    "unexpected": 0,
                },
                "rows": [{"seed": 99, "seat": 0}],
            },
        )
    trio = root / "wu-trio"
    trio.mkdir()
    write_json(
        trio / "summary.json",
        {
            "results": [
                {
                    "a": a,
                    "b": b,
                    "pairs": 10,
                    "A": {"avg_rank": 2.4},
                    "B": {"avg_rank": 2.6},
                    "matches": 120,
                }
                for a, b in combinations(paper.NAMES, 2)
            ]
        },
    )
    paper.main([])
    log = capsys.readouterr()
    dest = root / "wu-paper"
    summary, manifest = paper.load_report(dest, "latest")
    assert summary == log.out and "저장 " in log.err
    assert "22,111" in summary and "-55점" in summary and "5.00%" in summary
    stats = manifest["stats"]
    assert len(stats["runs"]) == 5 and len(stats["transitions"]) == 1
    assert stats["transitions"][0]["matches"] == 50
    assert stats["contrast"]["delta"] == -0.5 and stats["contrast"]["ci"] == [
        -0.5,
        -0.5,
    ]
    assert stats["contrast"]["final"]
    assert stats["contrast"]["models"][0]["rates"] == [0.5, 0.25, 0, 0.25]
    assert stats["trio"][0]["games"] == 60
    assert set(stats["masks"]["groups"]) == set(paper.PAIR_VARIANTS)
    prob = stats["runs"]["wu-ftt-192-prob"]
    assert "재현 99/100" in summary and "가림 2.00%/1.00%" in summary
    assert "전망 둘 다 1쌍" in summary
    assert "변경 5/40 (12.50%)  선언 -10.00%p(10)  4위 -1.00%p" in summary
    assert prob["draw"]["draw"]["전체"]["masked_changed"] == 2
    assert prob["own"]["matches"] == 20 and prob["gpu_hours"] == pytest.approx(0.2)
    assert prob["rounds_recorded"] == 1200 and prob["rounds_missing_updates"] == 0
    eff = prob["recent"]["efficiency"]
    assert eff["slots"]["Q대조"]["net_per_million"] == 1000
    assert eff["slots"]["기본"]["gain_rate"] == 0.5
    assert eff["slots"]["Q대조"]["gain_per_million"] == 1000
    # The ankan slot was introduced at 12, so 11 is a different protocol.
    assert eff["start"] == 12 and eff["paired_updates"] == 1
    assert eff["q_minus_base_gain_median"] == 500
    assert "Q대조/기본  대안율 100.0%/50.0%  대안/백만 1,000.0/500.0" in summary
    assert (
        prob["ankan_start"]["prior"] == 11
        and prob["ankan"][0]["label"] == "전용 기록 전"
    )
    assert stats["runs"][hybrid.name]["recent"]["kan_updates"] == 1
    files = manifest["files"]
    assert (
        files["wu-ftt-192-placement/train/0001"] == files[f"{hybrid.name}/train/0001"]
    )
    audit = f"{hybrid.name}/arena/0012/epsilon"
    assert (
        audit + "/audit" in files
        and audit + "/forecast" in files
        and audit + "/draw" not in files
    )
    row = json.loads(
        gzip.decompress(
            (
                dest / "data" / (files[f"{hybrid.name}/train/0001"] + ".json.gz")
            ).read_bytes()
        )
    )
    assert row["predictor_metrics"]["wait_ready"] == {"mean_p": 0.03, "auc": 0.7}


def test_repeat_show_verify_and_corrupt_old_report(tmp_path, capsys):
    root = tmp_path / "archive"
    out = make_run(tmp_path, "prob", 11)
    args = ["--out", str(out), "--save", str(root)]
    paper.main(args)
    first = capsys.readouterr().out
    key = paper.review.read(root / "latest.json")["id"]
    paper.main(args)
    assert (
        capsys.readouterr().out == first
        and len(list((root / "reports").glob("*.txt"))) == 1
    )
    make_run(tmp_path, "prob", 12)
    paper.main(args)
    assert capsys.readouterr().out != first
    paper.main(args + ["--show", key])
    assert capsys.readouterr().out == first
    paper.main(args + ["--verify"])
    assert "요약 2건" in capsys.readouterr().out
    path = root / "reports" / f"{key}.txt"
    path.write_bytes(b"edited")
    with pytest.raises(SystemExit, match="무결성"):
        paper.main(args + ["--verify"])


def test_absent_parent_and_broken_unrelated_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    parent = {"source": "wu-ftt-192-placement", "step": 5, "sha256": "old"}
    out = make_run(Path("runs"), "interaction", 12, parent=parent)
    bad = make_run(Path("runs"), "broken", 2)
    (bad / "metrics.jsonl").write_bytes(b"")
    ckpt = "recovery-0011.pt"
    (out / ckpt).write_bytes(b"test")
    write_json(
        out / "commit-0011.json",
        {"step": 11, "file": ckpt, "sha256": paper.sha(b"test")},
    )
    paper.main([])
    s = capsys.readouterr().out
    assert (
        "broken 수집 제외" in s
        and "원본 미확인" in s
        and "기준 도달" in s
        and "복구 파일 있음" in s
    )
    _, m = paper.load_report(paper.DEFAULT_SAVE, "latest")
    assert not any("broken" in k for k in m["files"])
    digest = m["files"][f"{out.name}/train/0001"]
    path = paper.DEFAULT_SAVE / "data" / f"{digest}.json.gz"
    path.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(SystemExit, match="수치 무결성"):
        paper.main(["--verify"])


def test_invalid_or_partial_pairs():
    a, b = record(), record("latent")
    b["paired"]["seeds"].pop()
    b["result"]["pairs"] = 1
    b["result"]["excluded_pairs"] = 1
    stat = paper.contrast(a, b)
    assert stat["common"] == 1 and stat["ci"] is None
    assert stat["models"][1]["requested"] == 2
    b["paired"]["seeds"][0]["focal"] = 1
    with pytest.raises(ValueError, match="좌석"):
        paper.contrast(a, b)
    b = record()
    b["paired"]["seeds"][1] = b["paired"]["seeds"][0]
    with pytest.raises(ValueError, match="중복"):
        paper.contrast(a, b)
    assert (
        "공통 부모"
        in paper.comparisons(
            {"prob": {"fork": {"sha256": "aaa"}}, "latent": {"fork": {"sha256": "bbb"}}}
        )["waiting"]
    )
    b = record()
    b["result"]["B"]["sha256"] = "different"
    with pytest.raises(ValueError, match="해시"):
        paper.contrast(a, b)
    b = record()
    b["config"]["game_type"] = 171
    with pytest.raises(ValueError, match="규칙"):
        paper.contrast(a, b)


def test_q_discovery_counts_points_and_only_pairs_complete_updates():
    first = {
        "iteration": 1,
        "prism_effect_version": 1,
        "branch_kind.vrpo_policy_gap": 3,
        "effect.vrpo_policy_gap.repeated": 3,
        "effect.vrpo_policy_gap.actor": 2,
        "effect.vrpo_policy_gap.gain": 1,
        "prism_kind.vrpo_policy_gap.steps": 2000,
        "branch_kind.discard": 1,
        "effect.discard.repeated": 1,
        "effect.discard.actor": 1,
        "prism_kind.discard.steps": 500,
    }
    second = dict(first, iteration=2)
    second.pop("prism_kind.discard.steps")
    second["effect.vrpo_policy_gap.actor"] = 1
    second["prism_kind.vrpo_policy_gap.steps"] = 6000
    data = paper.efficiencies([first, second])
    assert data["slots"]["Q대조"]["gain_rate"] == pytest.approx(2 / 3)
    assert data["slots"]["Q대조"]["gain_per_million"] == 250
    assert data["slots"]["기본"]["gain_per_million"] is None
    assert data["paired_updates"] == 1
    assert data["q_minus_base_gain_median"] == 500
    second["effect.vrpo_policy_gap.repeated"] = 1
    data = paper.efficiencies([second])
    assert data["slots"]["Q대조"]["gain_rate"] is None
    assert data["paired_updates"] == 0
    assert data["q_minus_base_gain_median"] is None


def test_curriculum_excludes_inherited_unknown_and_normal():
    rows = [
        {"iteration": i, "start": task, "normal_total": 10, **kwargs}
        for i, (task, kwargs) in enumerate(
            [
                ("yaku", {"practice_rounds": 100}),
                ("normal", {"predictor_update": 1, "rounds": 103}),
                (
                    "riichi_drill",
                    {"practice_rounds": 60, "rounds": 60, "predictor_update": 0},
                ),
                ("yaku", {"practice_rounds": 32}),
                ("yaku", {"metrics_incomplete": True}),
            ],
            1,
        )
    ]
    c = paper.curriculum(rows, 1)
    assert c["rounds"] == 92 and c["updates"] == 3 and c["missing_rounds"] == 1
    assert c["early_total_rounds"] == 195 and c["early_missing"] == 1
    assert c["predictor_updates"] == 0 and c["recorded"] == 1
    assert c["tasks"] == {"riichi_drill": 60, "yaku": 32}
    assert paper.curriculum(rows, 5) is None


def test_ankan_both_lineups_and_only_binary_post_riichi():
    from collections import Counter
    from types import SimpleNamespace as Obj

    table = Obj(
        choices=[Obj(kind="pass"), Obj(kind="ankan")],
        observation=Obj(seats=[Obj(reached=True), Obj(reached=False)]),
    )
    move = {"forced": False, "index": 1, "seat": 0}
    counts = Counter()
    paper.record_ankan(table, move, counts, 0, True)
    paper.record_ankan(table, dict(move, index=0), counts, 0, False)
    paper.record_ankan(table, move, counts, 1, False)
    paper.record_ankan(table, dict(move, seat=1), counts, 1, True)
    paper.record_ankan(table, dict(move, forced=True), counts, 0, True)
    table.choices[0].kind = "discard"
    paper.record_ankan(table, move, counts, 0, True)
    assert dict(counts) == {
        "wu_offers": 2,
        "wu_taken": 2,
        "rival_offers": 1,
        "rival_taken": 0,
    }


def test_ankan_replay_and_cache_from_validated_pair(tmp_path, capsys, monkeypatch):
    from experiments import mahjong_arena as engine

    out = make_run(tmp_path, "prob", 12)
    dest = tmp_path / "paper"
    game = record()
    replay = engine.simulate((), 1234, 0, None, lambda *args: (0, []))
    game["config"]["checkpoint"] = "prob"
    game["result"]["pairs"] = 1
    game["paired"]["seeds"] = [engine.pair_row(replay["match"], replay["match"])]
    (out / "arena.jsonl").write_bytes(paper.encode(game) + b"\n")
    folder = out / "arena-progress" / "0012" / "epsilon"
    folder.mkdir(parents=True)
    for key in ("config", "paired"):
        write_json(folder / (key + ".json"), game[key])
    for side in ("ppo", "epsilon"):
        write_json(folder / f"1234-{side}.json", replay)
    args = ["--out", str(out), "--save", str(dest)]
    paper.main([*args, "--ankan"])
    summary = capsys.readouterr().out
    assert "안깡/기회 WU·상대" in summary and "제외" not in summary
    _, m = paper.load_report(dest, "latest")
    assert out.name + "/arena/0012/epsilon/ankan" in m["files"]
    monkeypatch.setattr(
        engine, "simulate", lambda *a, **k: pytest.fail("unnecessary replay")
    )
    paper.main(args)
    assert capsys.readouterr().out == summary


@pytest.mark.parametrize("gpus", [2, 8])
def test_control_preserves_normal_jobs_and_seeds(gpus):
    from .test_wu_scale import build, cli, options, scale

    def jobs(arm):
        cfg = options.settings(
            cli(
                "--elastic-gpus",
                "--tables-per-gpu",
                "1024",
                "--critic-mode",
                "vrpo",
                "--ftt-model",
                "--wu-lr",
                "ftt",
                "--wu-curriculum",
                arm,
                "--public-interaction",
                "--wu-matches",
                "18000000",
                "--practice-pack",
                "4",
            ),
            gpus,
        )
        p = build(cfg)
        return scale.plan(p.wu_tables, p.wu_drills, **scale.plan_options(vars(p)))

    mixed, direct = jobs("spiral"), jobs("none")
    assert direct == tuple(j for j in mixed if j.task == "normal")
    assert sum(j.size for j in direct) == 18_000_000
    assert sum(j.size + j.extra for j in mixed if j.task != "normal") == 960_000


def test_hand_stop_uses_only_committed_main_rounds(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from experiments import mahjong_fleet as fleet

    opts = SimpleNamespace(
        out=tmp_path, shards=1, learner_gpus=1, until=None, until_rounds=15
    )
    runtime = fleet.Runtime(opts)
    assert runtime.configure(None, {}, 0)
    assert runtime.rounds_seen == 0
    log = tmp_path / "metrics.jsonl"
    rows = [
        {"iteration": 1, "rounds": 7, "practice_rounds": 7},
        {"iteration": 2, "rounds": 9, "branch_steps": 100},
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert runtime.configure(None, {}, 2)
    assert runtime.rounds_seen == 7
    calls = []
    monkeypatch.setattr(
        fleet.recovery, "commit", lambda *a, **k: calls.append(a[1]["iteration"])
    )
    assert not runtime.commit(tmp_path, {"iteration": 1, "config": {}}, False)
    runtime.rounds_seen += 9
    assert runtime.commit(tmp_path, {"iteration": 2, "config": {}}, False)
    assert calls == [1, 2]
    assert not runtime.configure(None, {}, 3)
    log.write_text(json.dumps({"iteration": 1, "metrics_incomplete": True}) + "\n")
    with pytest.raises(ValueError, match="complete settlement"):
        runtime.configure(None, {}, 2)


def test_repeat_step_preserves_state_and_requires_recovery(tmp_path):
    import torch

    from experiments import mahjong_wu_fork as branch

    source = make_run(tmp_path, "prob", 2)
    (source / "fleet").touch()
    pointer = source / "commit-0001.json"
    target = tmp_path / "replicate"
    with pytest.raises(ValueError, match="복구 저장본 없음"):
        branch.fork(source, target, repeat_step=1)
    checkpoint = source / "recovery-0001.pt"
    cfg = {"public_interaction": True, "actor_placement": True, "public_latent": False}
    saved = {
        "iteration": 1,
        "config": cfg,
        "policy": {"foo": 11},
        "optimizer": {"state": {"x": 3}},
    }
    torch.save(saved, checkpoint)
    write_json(
        pointer,
        {"step": 1, "file": checkpoint.name, "sha256": paper.review.digest(checkpoint)},
    )
    branch.fork(source, target, repeat_step=1)
    dst = torch.load(target / checkpoint.name, weights_only=True)
    assert dst == dict(saved, config=dict(cfg, out=str(target)))
    assert paper.review.read(target / "run.json")["fork"][
        "sha256"
    ] == paper.review.digest(checkpoint)
    assert len((target / "metrics.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("opponent", ["epsilon", "web"])
def test_study_pins_common_stages_and_archives_matched_seed_results(
    tmp_path, monkeypatch, opponent
):
    from types import SimpleNamespace

    from experiments import mahjong_wu_study as study

    monkeypatch.chdir(tmp_path)
    parent = {"step": 1, "sha256": "origin"}
    runs = {k: make_run(tmp_path, k, 12, parent=parent) for k in study.NAMES}
    monkeypatch.setattr(
        study, "snapshots", lambda *a: {120: SimpleNamespace(step=12, model="arena.pt")}
    )
    for k, out in runs.items():
        (out / "models").mkdir()
        (out / "models/arena.pt").write_bytes(k.encode())
    plan = study.pin(runs, None)
    plan.update(start=1234, hybrid=str(runs["hybrid"]))
    plan[opponent] = {"test": "test"}
    folder = study.ROOT / "small"
    folder.mkdir(parents=True)
    write_json(folder / "plan.json", plan)
    for name in study.NAMES:
        data = record(name)
        data["config"]["opponent"] = opponent
        path = folder / name
        path.mkdir()
        data["config"]["checkpoint"] = data["result"]["A"]["sha256"] = plan["models"][
            name
        ]["sha256"]
        data["result"].update(
            requested_pairs=2, rank_gap=-1 if name == "prob" else -0.5
        )
        for key, value in {
            "config": data["config"],
            "comparison": data["result"],
            "paired": data["paired"],
            "behavior": {},
            "excluded": {},
        }.items():
            write_json(path / (key + ".json"), value)
        verified = study.result(plan, folder, name, 2)
        write_json(folder / (name + ".json"), {"pairs": 2, "data": verified})
    mask = plan["models"]["hybrid"]
    report = runs["hybrid"] / "pair-audit" / ("0012-" + mask["sha256"][:10]) / "self"
    report.mkdir(parents=True)
    summary = {"pairs": 2, "rank": {"delta": 0.1, "ci": [-0.2, 0.4]}, "unexpected": 0}
    write_json(
        report / "1001234-cuda-no-latent.json", {"config": mask, "summary": summary}
    )
    assert study.result(plan, folder, "no-latent", 2) == summary
    write_json(folder / "no-latent.json", {"data": summary, "pairs": 2})
    warnings = []
    records = paper.studies(study.ROOT, paper.Archive(tmp_path / "out"), warnings)
    assert not warnings
    assert records[0]["opponent"] == opponent
    assert records[0]["contrast"]["delta"] == -0.5
    assert records[0]["masks"]["latent"] == summary
    with pytest.raises(ValueError, match="대결 기록 불일치"):
        study.result(plan, folder, "prob", 4)
    assert "pair-audit" in study.command(plan, folder, "no-latent", 1024, 8)
    cmd = study.command(plan, folder, "prob", 1024, 8)
    assert opponent in cmd
    assert cmd[cmd.index("--arena-gpus") + 1] == ("0" if opponent == "web" else "1")
    with pytest.raises(ValueError, match="공통 정규"):
        study.pin(runs, 42)


def test_fixed_study_uses_one_budget_and_only_missing_replays(
    tmp_path, monkeypatch, capsys
):
    import sys
    from types import SimpleNamespace

    from experiments import mahjong_wu_evaluation as evaluation
    from experiments import mahjong_wu_study as study

    monkeypatch.chdir(tmp_path)
    parent = {"step": 1, "source": "runs/wu-ftt-192-interaction", "sha256": "parent"}
    make_run(Path("runs"), "interaction", 1)
    stages = [
        SimpleNamespace(
            step=i, matches=10 * i, pairs=(("epsilon", 2),), model=f"{i}.pt"
        )
        for i in (12, 13)
    ]
    monkeypatch.setattr(evaluation, "plan_for_run", lambda *a: stages)
    monkeypatch.setattr(study, "epsilon_files", lambda: {"weights": "test"})
    for name in study.NAMES:
        out = make_run(Path("runs"), name, 13, parent=parent)
        (out / "models").mkdir()
        for stage in stages:
            (out / "models" / stage.model).write_bytes(f"{name}-{stage.step}".encode())
        checkpoint = study.digest(out / "models/12.pt")
        game = record(checkpoint)
        line = paper.encode(game) + b"\n"
        if name != "hybrid":
            more = record(study.digest(out / "models/13.pt"), step=13)
            extra = paper.encode(dict(more, matches=130)) + b"\n"
        else:
            extra = b""
        (out / "arena.jsonl").write_bytes(line + extra)
        dest = out / "arena-forecast" / "0012" / "epsilon"
        dest.mkdir(parents=True)
        score = {"n": 15, "positive": 3, "wu": {"auc": 0.75, "brier": 0.11}}
        audit = {"forecast_scores": {"rival_other": {"tenpai": score}}}
        phases = {"before": 2.5, "action": 2.4, "after": 2.3}
        bounds = {k: {"n": 10, "brier4": v / 20} for k, v in phases.items()}
        bounds.update(orders=phases, post_rank_top1=0.52)
        write_json(
            dest / "analysis.json",
            {
                "version": paper.analysis.VERSION,
                "step": 12,
                "opponent": "epsilon",
                "source": paper.sha(line),
                "model": checkpoint,
                "pairs": 2,
                "public": {"response": {}},
                "placement": {"boundaries": bounds},
                "audit": audit if name != "latent" else {},
                "missing": [],
            },
        )
    cli = ["study", "--only", "now", "--pairs", "4"]
    folder = study.ROOT / "fixed"
    monkeypatch.setattr(sys, "argv", [*cli, "--plan"])
    study.main()
    preview = capsys.readouterr().out
    assert not (folder / "plan.json").exists()
    assert "120반장" in preview and preview.count(" duel ") == 3
    assert "pair-audit" not in preview and preview.count("arena-backfill") == 1
    assert "--start 1720000000" in preview and "--step 12" in preview
    assert "--refresh" in preview and "wu-ftt-192-latent" in preview

    calls = []

    def run(cmd, **kwargs):
        if cmd[2] == "paper":
            paper.main(cmd[3:])
            return
        calls.append(cmd[2])
        if cmd[2] == "arena-backfill":
            path = (
                Path(cmd[cmd.index("--out") + 1])
                / "arena-forecast/0012/epsilon/analysis.json"
            )
            write_json(path, dict(paper.review.read(path), audit=audit))
            return
        assert cmd[2] == "duel" and kwargs["env"]["CUDA_VISIBLE_DEVICES"] in ("0", "1")
        target = Path(cmd[cmd.index("--out") + 1])
        target.mkdir()
        item = record(target.name)
        item["config"].update(checkpoint=study.digest(Path(cmd[3])), start=1720000000)
        item["result"]["A"]["sha256"] = item["config"]["checkpoint"]
        for i, pair in enumerate(item["paired"]["seeds"]):
            pair["seed"] = 1720000000 + i
        item["result"].update(
            requested_pairs=4,
            excluded_pairs=2,
            rank_gap=-1 if target.name == "prob" else -0.5,
        )
        for k, v in {
            "config": item["config"],
            "comparison": item["result"],
            "paired": item["paired"],
            "behavior": {},
            "excluded": {"1720000002": {}, "1720000003": {}},
        }.items():
            write_json(target / f"{k}.json", v)

    monkeypatch.setattr(study.subprocess, "run", run)
    monkeypatch.setattr(study, "gpu_devices", lambda n: ["0", "1"])
    monkeypatch.setattr(sys, "argv", cli)
    study.main()
    output = capsys.readouterr().out
    brief, manifest = paper.load_report(paper.DEFAULT_SAVE, "latest")
    assert brief in output and "검증 완료" in output and "prob−latent -0.500" in brief
    assert "2/4  2.000" in brief and "0.750/0.1100" in brief
    assert "24조합 NLL 2.500/2.400/2.300" in brief
    assert "2~12회" in brief and "13회" not in brief
    assert len(manifest["stats"]["runs"]) == 4
    assert calls.count("duel") == 3 and calls.count("arena-backfill") == 1
    study.main()
    assert len(calls) == 4
    monkeypatch.setattr(sys, "argv", [*cli, "--pairs", "8"])
    with pytest.raises(ValueError, match="태그"):
        study.main()
    excluded = folder / "hybrid/excluded.json"
    write_json(excluded, {"1720000001": {}, "1720000003": {}})
    with pytest.raises(ValueError, match="제외 시드"):
        study.result(study.review.read(folder / "plan.json"), folder, "hybrid", 4)
    (study.DEFAULT_RUNS[0] / "models/12.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="저장본 불일치"):
        study.main()


def test_web_study_cpu_only_and_separate_from_gpu_trials(tmp_path, monkeypatch):
    import sys

    from experiments import mahjong_wu_study as study

    manifests = study.web_files()
    assert len(manifests) == 3
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "web_files", lambda: manifests)
    monkeypatch.setattr(study, "pin", lambda *a: {"models": {}, "matches": 120})
    calls = []
    monkeypatch.setattr(study, "run_jobs", lambda *args: calls.append(args))
    monkeypatch.setattr(study.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["study", "--only", "web"])
    study.main()
    args, plan, folder, jobs, devices = calls[0]
    assert plan["web"] == manifests and "epsilon" not in plan
    assert folder == study.ROOT / "web" and args.pairs == 32
    assert jobs == list(study.NAMES) and devices == [""]
    monkeypatch.setattr(sys, "argv", ["study", "--only", "masks", "--tag", "web"])
    with pytest.raises(ValueError, match="--tag"):
        study.main()


@pytest.mark.parametrize(
    ("mode", "options", "variants"),
    [
        ("lookahead", [], paper.LOOKAHEAD),
        ("masks", [], paper.VARIANTS),
        ("masks", ["--with-lookahead"], paper.PAIR_VARIANTS),
    ],
)
def test_study_selects_independent_mask_sets(
    tmp_path, monkeypatch, capsys, mode, options, variants
):
    import sys

    from experiments import mahjong_wu_study as study

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        study,
        "pin",
        lambda *a: {
            "models": {"hybrid": {"step": 12, "sha256": "abc"}},
            "matches": 120,
        },
    )
    monkeypatch.setattr(sys, "argv", ["study", "--plan", "--only", mode, *options])
    study.main()
    lines = capsys.readouterr().out.splitlines()[1:]
    assert [line.split("--remove ")[1].split()[0] for line in lines] == list(variants)
    assert not (study.ROOT / "main" / "plan.json").exists()


def test_joint_removals_are_paired_on_same_seed_prefix():
    def sample(i, rank):
        return {
            "seed": 100 + i,
            "seat": i % 4,
            "on": {"rank": 1},
            "off": {"rank": rank},
        }

    rows = {
        "prob": [sample(0, 2), sample(1, 1), sample(2, 3)],
        "latent": [sample(0, 1), sample(1, 1)],
        "both": [sample(0, 4), sample(1, 3)],
    }
    result = paper.mask_contrasts(rows)
    assert result["common"] == 2
    assert result["normal_mismatch"] == 0
    assert result["prob_minus_latent"]["delta"] == 0.5
    assert result["interaction"] == {"delta": 2.0, "ci": [2.0, 2.0]}
    alt = paper.mask_contrasts(
        dict(zip(paper.LOOKAHEAD, rows.values(), strict=True)), paper.LOOKAHEAD
    )
    assert alt["hand_minus_draw"] == result["prob_minus_latent"]
    assert alt["interaction"] == result["interaction"]
    rows["latent"][1]["seat"] = 0
    with pytest.raises(ValueError, match="시드"):
        paper.mask_contrasts(rows)


def test_early_duel_requires_matched_budgets_and_current_model_hashes(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "early"
    path.mkdir()
    runs = {}
    data = record()
    data["config"]["opponent"] = "past"
    data["result"]["rank_gap"] = -1
    for arm, side, key in (("spiral", "A", "checkpoint"), ("none", "B", "previous")):
        name = "wu-ftt-192-early-" + arm
        runs[name] = {
            "hand_limit": 100,
            "rounds_recorded": 102,
            "rounds_missing_updates": 0,
            "step": 12,
        }
        model = Path("runs") / name / "review" / (name + "-0012") / "model.pt"
        model.parent.mkdir(parents=True)
        model.write_text(name)
        data["result"][side]["sha256"] = data["config"][key] = paper.review.digest(
            model
        )
    for name, obj in {
        "config": data["config"],
        "comparison": data["result"],
        "paired": data["paired"],
        "excluded": {},
        "behavior": {},
    }.items():
        write_json(path / (name + ".json"), obj)
    arc = paper.Archive(tmp_path / "archive")
    warnings = []
    assert paper.early_duel(path, runs, arc, warnings)["gap"] == -1
    assert not warnings
    runs["wu-ftt-192-early-none"]["hand_limit"] = 80
    assert paper.early_duel(path, runs, arc, warnings) is None
    assert warnings


def test_ankan_timing_uses_post_optimizer_choices_and_contiguous_updates():
    rows = [
        dict(
            iteration=i,
            matches=8,
            update_seconds=60,
            **{"riichi.ankan.offers": n, "riichi.ankan.taken": k},
        )
        for i, (k, n) in enumerate(
            [(10, 10)] * 4
            + [(10, 20), (1, 10), (8, 10), (3, 5), (5, 10), (7, 10), (5, 10)],
            1,
        )
    ]
    for row in rows[5:]:
        row["riichi.ankan.matches"] = 8
    start = {"first": 6}
    result = paper.ankan_change(rows, start)
    assert result["activation"]["rate"] == 0.1
    assert result["before"]["rate"] == pytest.approx(50 / 60)
    assert result["windows"]["1"]["rate"] == 0.8
    assert result["windows"]["5"]["delta_pp"] == pytest.approx(
        100 * (28 / 45 - 50 / 60)
    )
    assert result["sustained"]["start"] == 8
    through = result["sustained"]["through"]
    assert (
        through["end"],
        through["updates"],
        through["matches"],
        through["seconds"],
    ) == (10, 4, 32, 240)
    assert "10" not in result["windows"]
    for patch in (
        {"metrics_incomplete": True},
        {"riichi.ankan.offers": 0},
        {"learner_session": {"prism_keep": {"riichi_ankan": 0.5}}},
    ):
        cut = rows.copy()
        cut[7] = dict(cut[7], **patch)
        state = paper.ankan_change(cut, start)
        assert state["observed"] == 1 and "sustained" not in state
    assert "before" not in paper.ankan_change(rows[1:], start)


def test_paper_history_rebuilds_saved_cut_with_no_live_files(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    folder = Path("runs")
    name = "wu-ftt-192-interaction"
    parent = {"source": "runs/wu-ftt-192-placement", "step": 5, "sha256": "abc"}
    out = make_run(folder, "interaction", 18, parent=parent)
    log = out / "metrics.jsonl"
    rows = paper.review.committed(log, 18)
    for i, r in enumerate(rows, 1):
        r.update(vrpo_own_mse=0.013, vrpo_other_mse=0.023, q_policy_v_mse=0.3)
        r["learner_session"].update(prism_layout="classic" if i <= 7 else "q2")
        r["predictor_metrics"]["tenpai"] = {"auc": 0.9}
        if i >= 6:
            r.update(
                {"riichi.ankan.offers": 10, "riichi.ankan.taken": 10 if i <= 12 else 5}
            )
    log.write_bytes(b"".join(paper.encode(r) + b"\n" for r in rows))
    old = make_run(folder, "old", 3, zipped=True)
    old.rename(folder / "wu-vrpo-6x128")
    trio = folder / "wu-trio"
    trio.mkdir()
    write_json(
        trio / "summary.json",
        {
            "results": [
                {
                    "a": a,
                    "b": b,
                    "pairs": 10,
                    "matches": 120,
                    "A": {"avg_rank": 2.4},
                    "B": {"avg_rank": 2.6},
                    "gap_histogram": [0, 0, 5, 0, 5, 0, 0],
                }
                for a, b in combinations(paper.NAMES, 2)
            ]
        },
    )
    paper.main(["--last", "1"])
    dest = paper.DEFAULT_SAVE
    key = paper.review.read(dest / "latest.json")["id"]
    short = capsys.readouterr().out
    _, index = paper.load_report(dest, key)
    assert "wu-vrpo-6x128" in index["stats"]["runs"]
    history = index["stats"]["runs"][name]["q_history"]
    assert [(p["first"], p["last"]) for p in history] == [(6, 7), (8, 11), (12, 18)]
    assert history[0]["metrics"]["q_policy_v_mse"]["median"] == 0.3
    assert history[0]["q_points"] == 2 and history[0]["paired_updates"] == 2
    assert index["stats"]["pilot"]["pilot_pairs"] == 10
    assert index["stats"]["pilot"]["pairs"] == 1024
    assert len(index["stats"]["inherited"]) == 1
    # Re-create a legacy manifest without the derived fields.
    arc = paper.Archive(dest)
    arc.refs = index["files"]
    st = index["stats"]
    for run in st["runs"].values():
        for field in ("ankan_change", "q_history", "recovery"):
            run.pop(field)
    arc.publish(["legacy"], st)
    legacy = paper.review.read(dest / "latest.json")["id"]
    out.rename(tmp_path / "gone")
    paper.main(["--history", legacy])
    full = capsys.readouterr().out
    assert "interaction@12" in full and "13~15회  +3갱신 30반장" in full
    assert "vrpo classic" in full and "vrpo q2" in full
    assert "placement(상속)" in full and "1,024쌍 예상" in full
    assert "대기 0.7000 → 0.4000  기준 도달 @10  5갱신 50반장" in full
    assert "텐파이 0.9000 → 0.9000  초기 하락 미관측" in full
    assert "론 - → -  표본 부족" in full
    assert paper.load_report(dest, "latest")[0] == full
    assert paper.load_report(dest, key)[0] == short
    paper.main(["--verify"])
    assert "검증 완료" in capsys.readouterr().out


def test_precision_is_in_paired_rank_gap_units():
    data = record()
    assert paper.duel_precision(data) is None
    data["paired"]["seeds"][1]["ranks"] = [3, 1]
    result = paper.duel_precision(data)
    assert result["sd"] == pytest.approx(2**0.5)
    assert result["half_width"] == pytest.approx(1.959964)
    assert result["mde80"] == pytest.approx(2.801585)
    assert result["required"] == {"0.05": 6280, "0.1": 1570}
    assert paper.precision([0, 0, 0, 1, 0, 0, 0], 1024) is None


def test_live_history_keeps_critic_distinct_from_q_layout(tmp_path, capsys):
    out = make_run(tmp_path, "prob", 12)
    meta = paper.review.read(out / "run.json")
    write_json(out / "run.json", dict(meta, critic_mode="vrpo"))
    paper.main(["--out", str(out), "--save", str(tmp_path / "stats"), "--history"])
    report = capsys.readouterr().out
    assert "prob@12" in report and "직전 5갱신 부족" in report
    assert "vrpo -  Q/반장 0.10" in report
    assert "Q−Actor 직접 비교 미기록" in report


def test_q_disagreement_uses_per_kind_not_overlapping_totals():
    raw = {
        "iteration": 4,
        "event_rates": {"event_mask": 0.01},
        "normal_matches_seen": 128,
        "decision_q.roots": 800,
        "decision_q.measured": 300,
        "decision_q.margin_sum": 400,
        "decision_q.discard.roots": 20,
        "decision_q.discard.disagree": 12,
        "decision_q.discard.measured": 4,
        "decision_q.discard.margin_sum": -20,
        "decision_q.vrpo_policy_gap.roots": 10,
        "decision_q.vrpo_policy_gap.measured": 4,
        "decision_q.vrpo_policy_gap.margin_sum": 30,
        "decision_q.vrpo_policy_gap.q_better": 3,
        "decision_q.vrpo_other_up.roots": 7,
        "decision_q.vrpo_other_up.measured": 1,
        "decision_q.vrpo_other_up.margin_sum": 20,
        "decision_q.vrpo_other_up.actor_better": 1,
    }
    row = paper.compact(raw)
    assert row == raw
    data = paper.q_history([row], "vrpo")[0]["decision_q"]
    assert data["기본"]["roots"] == 20 and data["기본"]["margin"] == -5
    assert data["Q대조"]["roots"] == 17 and data["Q대조"]["measured"] == 5
    assert data["Q대조"]["margin"] == 10
