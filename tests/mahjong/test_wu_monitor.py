"""WU terminal views must be usable on a reporting node with no ML runtime."""

import json
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_grp
from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_backfill as backfill
from experiments import mahjong_wu_monitor as monitor
from experiments import mahjong_wu_rank_audit as rank
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import oracle_forecast as oracle


@pytest.mark.parametrize("cols,lines", [(84, 24), (47, 7), (14, 4)])
def test_terminal_paging_fits_and_keeps_last_line(cols, lines):
    content = "항목 | AUC\n" + "\n".join(f"항목{i} | {i:03}" for i in range(122))
    pages = monitor.pages(content + "\n마지막 줄", cols, lines)
    assert len(pages) > 1
    assert all(0 < len(page) <= lines - 2 for page in pages)
    assert all(monitor.display.cells(s) < cols for page in pages for s in page)
    assert pages[-1][-1] == "마지막 줄"
    assert [
        s for page in pages for s in page if s.startswith("항목") and s != "항목 | AUC"
    ] == content.splitlines()[1:]


def test_monitor_no_model_committed_only(tmp_path):
    m = {"n": 40, "positive": 6, "mean_p": 0.16, "auc": 0.87, "brier": 0.04}
    data = {
        "iteration": 1,
        "start": "normal",
        "matches": 4,
        "rounds": 48,
        "west_sample": 4,
        "west_matches": 1,
        "west_hands": 2,
        "placement_source": "progress",
        "predictor_metrics": {
            "tenpai": m,
            "river_near_1": m,
            "river_near_2": m,
            "meld_tanyao": m,
            "rival_yakuhai": m,
            "rival_sanshoku_doujun": m,
            "rival_sanshoku_doukou": dict(m, positive=0, auc=None),
            "new_metric": m,
            "response_reach_later_hit": m,
        },
        "final_rank_nll": 0.9,
        "hand_rank_nll": 0.2,
        "vrpo_own_mse": 0.027,
        "grp_validation": {
            "iteration": 1,
            "normal_matches": 4,
            "train_matches": 3,
            "held_matches": 1,
            "held_boards": 12,
            "progress_rmse": 5000,
            "previous_rmse": 4000,
            "candidate_rmse": 3900,
            "accepted": True,
        },
    }
    write_json(tmp_path / "run.json", {"schedule": ["normal"]})
    write_json(tmp_path / "commit-0001.json", {"step": 1})
    (tmp_path / "metrics.jsonl").write_text(json.dumps(data) + '\n{"iteration":2,')
    command = [
        sys.executable,
        "-S",
        "-m",
        "experiments.mahjong_wu_monitor",
        "train",
        "--out",
        str(tmp_path),
        "--section",
        "rank",
        "grp",
        "q",
        "predictor",
        "river",
        "meld",
        "yaku",
        "response",
        "--detail",
    ]
    text = subprocess.check_output(command, text=True)
    for term in (
        "반장 최종 NLL",
        "국 정산 NLL",
        "3,900.0",
        "서입",
        "1/4반장",
        "0.027",
        "new_metric",
        "두 칸 대기",
        "부로 탕야오",
        "역패",
        "선언 이후 방총",
    ):
        assert term in text
    assert "[train / actor]" not in text
    assert text.count("옆패 대기") == text.count("부로 탕야오") == 1
    base = command[: command.index("--section")]
    summary = subprocess.check_output(base + ["--section", "yaku"], text=True)
    assert all(
        k in summary for k in ("옆패 대기", "두 칸 대기", "부로 탕야오", "삼색동순")
    )
    assert "0/40" in next(s for s in summary.splitlines() if "삼색동각" in s)
    short = subprocess.check_output(base + ["--section", "river", "meld"], text=True)
    assert "옆패 대기" in short and "부로 탕야오" in short and "삼색동순" not in short
    text = subprocess.check_output(
        [
            "bash",
            "scripts/mahjong_wu.sh",
            "watch",
            "train",
            "--interval",
            "2",
            "--out",
            str(tmp_path),
            "--section",
            "predictor",
        ],
        env=dict(os.environ, PYTHON_BIN=sys.executable),
        text=True,
        timeout=10,
    )
    assert "텐파이" in text and "new_metric" not in text and "\033" not in text


def test_settings_track_restarts_before_and_after_normal_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    args = SimpleNamespace(view="train", out=tmp_path, detail=False)
    cache = {}
    launch = {
        "start": "2026-12-31 12:00:00 UTC",
        "start_unix": 200,
        "revision": "abcdef012345",
        "gpus": ["H100"] * 8,
        "ppo_microbatch": 8192,
        "normal_ppo": "mahjax",
        "ddp": True,
        "prism_batch": 2048,
        "prism_actions": "seven",
        "rank_prism": True,
        "rank_prism_version": 6,
        "rank_utility": [30000, 15000, 0, -45000],
        "prism_layout": "q2",
        "prism_keep": {
            "defense_sacrifice": 0.5,
            "hand_change": 0.5,
            "wait_switch": 1.0,
        },
        "prediction_prism_rate": 0.25,
        "prism_response_weight": 0.1,
    }
    old = dict(launch, start_unix=100, revision="old", rank_prism_version=5)
    old.pop("rank_utility")
    info = {"sessions": [old], "event_mask": 0, "event_noise": 0, "event_shuffle": 0}
    write_json(tmp_path / "run.json", info)
    first = monitor.snapshot(args, "settings", cache)
    assert "저장 대기" in first and "켬 v5" in first

    log = tmp_path / "metrics.jsonl"
    data = [
        {"iteration": 1, "start": "normal", "learner_session": old},
        {"iteration": 2, "start": "practice", "learner_session": launch},
        {
            "iteration": 3,
            "start": "normal",
            "learner_session": launch,
            "standing.matches": 8192,
            "standing.nominated": 7000,
            "standing.s3.4.n": 3000,
            "standing.w1.3.n": 14,
        },
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in data))
    write_json(tmp_path / "commit-0002.json", {"step": 2})
    matching = monitor.snapshot(args, "settings", cache)
    assert "저장 확인" in matching and "일반 1회" in matching
    write_json(tmp_path / "run.json", dict(info, sessions=[old, launch]))
    restart = monitor.snapshot(args, "settings", cache)
    assert all(s in restart for s in ("다른 실행", "켬 v5", "켬 v6", "일반 1회"))
    assert "서1국 14" not in restart
    assert restart.count("+30/+15/0/-45") == 1

    write_json(tmp_path / "commit-0003.json", {"step": 3})
    text = monitor.snapshot(args, "settings", cache)
    assert len(monitor.pages(text, 80, 24)) == 1
    assert text.count("+30/+15/0/-45") == 2
    for term in (
        "일반 3회",
        "저장 확인",
        "abcdef01",
        "8,192",
        "켬 v6",
        "seven",
        "기본 1 · Q 2",
        "25.0%",
        "×0.1",
        "50.0%",
        "100.0%",
        "남3국 3,000",
        "서1국 14",
    ):
        assert term in text
    assert "켬 v5" not in text
    write_json(tmp_path / "config.json", {"critic_mode": "vrpo"})
    detail = subprocess.check_output(
        [
            sys.executable,
            "-S",
            "-m",
            "experiments.mahjong_wu_monitor",
            "train",
            "--out",
            str(tmp_path),
            "--section",
            "settings",
            "--detail",
        ],
        text=True,
    )
    assert '"rank_prism_version": 6' in detail and '"critic_mode": "vrpo"' in detail
    assert '"rank_prism_version": 5' not in detail


def test_monitor_empty_out_reports_once(capsys):
    with pytest.raises(SystemExit) as error:
        monitor.main(["arena", "--out", "", "--section", "overview", "grp", "rank"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.err.count("$out") == 1 and "--out runs/" in output.err
    assert not output.out


def test_rotating_watch_timer_and_controls(monkeypatch, capsys):
    from contextlib import nullcontext

    args = SimpleNamespace(watch=1, detail=False)
    keys = iter((b"d", b" ", b"]", b"[", b"p", b"q"))
    monkeypatch.setattr(monitor, "terminal", lambda: nullcontext(17))
    monkeypatch.setattr(
        monitor.shutil, "get_terminal_size", lambda: os.terminal_size((48, 6))
    )
    monkeypatch.setattr(
        monitor,
        "snapshot",
        lambda a, s, c: "첫줄\n둘\n셋\n넷\n끝" if s == "rank" else "리치",
    )
    monkeypatch.setattr(monitor.os, "read", lambda fd, n: next(keys))
    monkeypatch.setattr(monitor.select, "select", lambda *a: ([17], [], []))
    # First page advances automatically. Subsequent changes are interactive.
    ticks = iter((0, 2))
    monkeypatch.setattr(monitor.time, "monotonic", lambda: next(ticks, 2))
    monitor.rotate(args, [("train", "rank"), ("arena", "riichi")], {})
    screens = capsys.readouterr().out.split("\033[H\033[2J")[1:]
    assert all(len(s.splitlines()) == 6 for s in screens)
    assert "2/2" in screens[1] and "끝" in screens[1]
    assert "상세" in screens[2] and "정지" in screens[3]
    assert "arena  riichi" in screens[4] and "train  rank" in screens[5]


def _game(step, name):
    return {
        "step": step,
        "opponent": name,
        "error": None,
        "pairs": 1,
        "forecast_key": f"{name}-{step}",
    }


def test_cache_matches_journal_and_falls_back_per_opponent(tmp_path):
    games = [
        _game(5, "epsilon"),
        _game(4, "epsilon"),
        _game(3, "mahjax"),
        _game(2, "epsilon"),
        _game(1, "mahjax"),
    ]
    for game in games:
        analysis.report.forecast_folder(tmp_path, game).mkdir(parents=True)
        row = dict(
            game,
            version=analysis.VERSION,
            source=game["forecast_key"],
            missing=[],
            audit={"matched": {}},
        )
        if game["step"] == 5:
            row["source"] = "superseded"
        if game["step"] == 4:
            row.pop("audit")
            row["missing"] = ["모델 없음"]
        write_json(
            analysis.report.forecast_folder(tmp_path, game) / "analysis.json", row
        )
    selected, waiting = analysis.records(tmp_path, games=games, section="defense")
    assert [r["step"] for r in selected] == [3, 2]
    assert waiting == ["epsilon@5", "epsilon@4"]
    selected, _ = analysis.records(tmp_path, games=games, last=None, opponent="mahjax")
    assert [r["step"] for r in selected] == [3, 1]


def test_grp_monitor_groups_missing_original_and_uses_older_results(
    tmp_path, monkeypatch
):
    games = [
        _game(233, "mahjax"),
        _game(233, "epsilon"),
        _game(207, "epsilon"),
        _game(207, "mahjax"),
    ]
    monkeypatch.setattr(analysis, "completed", lambda out: (games, {}))
    reason = "당시 GRP SHA-256 불일치"
    for game in (games[0], games[1], games[3]):
        missing = game["step"] == 233
        path = analysis.report.forecast_folder(tmp_path, game)
        path.mkdir(parents=True)
        write_json(
            path / "analysis.json",
            dict(
                game,
                version=analysis.VERSION,
                source=game["forecast_key"],
                grp_source=reason if missing else "grp-0379.pt",
                missing=[reason] if missing else [],
                grp=[]
                if missing
                else [
                    {
                        "wu": True,
                        "rank": 3,
                        "round": 7,
                        "n": 2,
                        "last": 1,
                        "p4": 0.25,
                        "brier": 0.16,
                        "progress_brier": 0.20,
                    }
                ],
            ),
        )
    args = SimpleNamespace(
        view="arena", out=tmp_path, history=False, last=1, opponent=None, detail=False
    )
    text = monitor.snapshot(args, "grp", {})
    assert "백필 대기 1건  epsilon@207" in text
    assert "당시 GRP 확인 필요 2건" in text and text.count(reason) == 1
    assert "mahjax@207 WU 남4국" in text
    overview = monitor.snapshot(args, "overview", {})
    assert "mahjax@233" in overview and "epsilon@233" in overview
    assert overview.count(reason) == 1


def test_backfill_defaults_to_all_and_supports_per_opponent_limit(
    tmp_path, monkeypatch
):
    games = [
        _game(233, "epsilon"),
        _game(233, "mahjax"),
        _game(207, "epsilon"),
        _game(129, "wh"),
    ]
    sources = {(g["step"], g["opponent"]): g["step"] for g in games}
    monkeypatch.setattr(analysis, "completed", lambda out: (games, sources))
    seen = []

    def record(args, game, source, checkpoint):
        seen.append((source, game["opponent"], args.device))
        return True

    monkeypatch.setattr(backfill, "rebuild", record)
    backfill.main(["--out", str(tmp_path)])
    assert seen == [
        (233, "epsilon", "cuda"),
        (233, "mahjax", "cuda"),
        (207, "epsilon", "cuda"),
        (129, "wh", "cuda"),
    ]
    seen.clear()
    backfill.main(["--out", str(tmp_path), "--last", "1"])
    assert [step for step, *_ in seen] == [233, 233, 129]
    seen.clear()
    backfill.main(
        [
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
            "--last",
            "1",
            "--opponent",
            "epsilon",
        ]
    )
    assert seen == [(233, "epsilon", "cpu")]


def test_grp_monitor_keeps_split_updates_with_same_schedule_step(capsys):
    rows = [
        {
            "iteration": step,
            "start": "normal",
            "grp_validation": {
                "iteration": 304,
                "normal_matches": count,
                "train_matches": 2016,
                "held_matches": 32,
                "held_boards": 320,
                "progress_rmse": 5000,
                "previous_rmse": 4000,
                "candidate_rmse": 3900,
                "accepted": True,
            },
        }
        for step, count in [(129, 200704), (130, 204800)]
    ]
    monitor.training(rows, {}, "grp", False, 2)
    text = capsys.readouterr().out
    assert text.count("304") == 2
    assert all(s in text for s in ("129", "130", "200,704", "204,800"))


def test_historical_grp_requires_identical_copy_and_never_replaces_active(tmp_path):
    path = tmp_path / "grp-0314.pt"
    torch.save({"model": mahjong_grp.GlobalReward().state_dict()}, path)
    original = path.read_bytes()
    source = {"file": path.name, "sha256": monitor.review.digest(path)}
    sources = {129: source, 130: source}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="GRP checkpoint changed"):
        mahjong_grp.frozen(str(path), source["sha256"])
    judge, reason = rank.evaluator(tmp_path, 129, sources=sources)
    assert judge is None and "SHA-256" in reason
    assert path.name in reason and source["sha256"][:12] in reason
    assert "기록과 일치" not in reason
    swapped = {129: source, 130: dict(source, sha256=monitor.review.digest(path))}
    judge, reason = rank.evaluator(tmp_path, 129, sources=swapped)
    assert judge is None and "현재 파일은 130회 기록과 일치" in reason
    write_json(tmp_path / "commit-0130.json", {"step": 130, "file": "step-0130.pt"})
    torch.save({"grp_file": original}, tmp_path / "step-0130.pt")
    judge, origin = rank.evaluator(tmp_path, 129, sources=sources)
    assert isinstance(judge, mahjong_grp.GlobalReward) and "step-0130.pt" in origin
    review = tmp_path / "review" / "run-0129"
    review.mkdir(parents=True)
    (review / "grp.pt").write_bytes(original)
    judge, origin = rank.evaluator(tmp_path, 129, sources=sources)
    assert isinstance(judge, mahjong_grp.GlobalReward) and "review" in origin
    assert path.read_bytes() == b"changed"


def test_backfill_pins_legacy_grp_before_replay_even_when_analysis_cached(tmp_path):
    path = tmp_path / "grp-0304.pt"
    torch.save({"model": mahjong_grp.GlobalReward().state_dict()}, path)
    data = path.read_bytes()
    source = {"file": path.name, "sha256": monitor.review.digest(path)}
    torch.save({"grp_file": data}, tmp_path / "step-0129.pt")
    path.write_bytes(b"replaced")
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps({"iteration": 129, "placement_source": source})
        + "\n"
        + json.dumps({"iteration": 130, "placement_source": "progress"})
        + "\n"
    )
    write_json(tmp_path / "commit-0130.json", {"step": 130})
    checkpoint = backfill.Checkpoint(SimpleNamespace(out=tmp_path))
    games = [_game(129, "wh"), _game(129, "wt")]
    checkpoint.retain_grps(games)
    assert list(checkpoint.grps) == [129]
    assert "step-0129.pt" in checkpoint.grps[129][1]
    (tmp_path / "step-0129.pt").unlink()
    archive = tmp_path / "arena-grp" / f"{source['sha256']}.pt"
    assert archive.read_bytes() == data and path.read_bytes() == b"replaced"
    judge, origin = rank.evaluator(tmp_path, 129)
    assert isinstance(judge, mahjong_grp.GlobalReward) and "arena-grp/" in origin
    archive.write_bytes(b"wrong copy")
    assert rank.evaluator(tmp_path, 129)[0] is None


def test_shape_labels_do_not_change_oracle_or_use_future_cache():
    state = torch.zeros(1, 88)
    hidden = torch.zeros(1, 4, oracle.WIDTH, dtype=torch.uint8)
    hidden[0, 1:3, oracle.FLAGS] = 1
    hidden[0, 1, :13] = torch.tensor([1, 2, 3, 6, 7, 8, 13, 14, 15, 19, 20, 28, 33])
    hidden[0, 2, oracle.MAP + 2] = 1
    original = hidden.clone()
    labels = audit.shape_targets(state, hidden)
    assert labels[0, 0, 0] == 0 and labels[0, 0, 1] >= 0 and labels[0, 0, 2] == -1
    assert labels[0, 1].tolist() == [-1, -1, 2]
    assert labels[0, 2].tolist() == [-1, -1, -1]
    assert torch.equal(hidden, original)


def test_west_renchan_grp_and_nagashi(tmp_path, capsys):
    scores = [26000, 25500, 24500, 24000]
    game = {
        "ranks": [1, 2, 3, 4],
        "rounds": [
            {"round": i, "honba": h, "scores": scores, "draw": "nm" if i == 9 else None}
            for i, h in ((7, 0), (8, 1), (8, 2), (9, 0))
        ],
    }
    assert rank.extension_counts(game) == {
        "matches": 1,
        "west": 1,
        "west_hands": 3,
        "hands": 4,
        "nagashi": 1,
    }
    boards = []
    rank.entries(game, [True, False, False, False], Counter(), boards=boards)
    assert [r[0][1] for r in boards] == [7, 8, 9]
    judge = mahjong_grp.GlobalReward().eval()
    rows = rank.calibration({"mahjax": boards}, judge)
    assert sum(r["n"] for r in rows if r["round"] == 8) == 4
    assert "서1국" in capsys.readouterr().out
    stats = {
        "start": "normal",
        "grp": [{"length": 8, "boundaries": [[i, 0, *scores] for i in (7, 8, 8, 9)]}],
    }
    mahjong_grp.SelfGRP(tmp_path, mahjong_grp.SELF_GRP).observe(stats)
    assert stats["west_matches"] == 1 and stats["west_hands"] == 3
    analysis.render([{"step": 1, "opponent": "mahjax", "grp": rows}], "grp", True)
    assert "서2국" in capsys.readouterr().out


def test_archive_upgrade_only_accepts_matching_source(tmp_path):
    source = tmp_path / "one.json"
    source.write_text("{}")
    target = tmp_path / "one.npz"
    meta = {"oracle": False, "game_sha256": monitor.review.digest(source), "seed": 123}
    audit.pack(target, meta=audit.encoded(meta), other=np.zeros((1, 2)))
    args = SimpleNamespace(
        arena=tmp_path, device="cpu", out=tmp_path, batch=2, oracle=True
    )
    jobs = [(source, target, {"oracle": True, "seed": 123}, {})]

    def resolve():
        raise backfill.MissingCheckpoint

    with pytest.raises(backfill.MissingCheckpoint):
        audit.record(args, jobs=jobs, resolve=resolve, upgrade=True)
    audit.pack(target, meta=audit.encoded(dict(meta, oracle=True)))
    args.require_shape = True
    with pytest.raises(backfill.MissingCheckpoint):
        audit.record(args, jobs=jobs, resolve=resolve, upgrade=True)
    audit.pack(
        target,
        meta=audit.encoded(dict(meta, oracle=True)),
        **{"actual.shape": np.zeros((1, 3, 3))},
    )
    audit.record(args, jobs=jobs, resolve=resolve, upgrade=True)
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="분석과 입력 불일치"):
        audit.record(args, jobs=jobs, resolve=resolve, upgrade=True)
