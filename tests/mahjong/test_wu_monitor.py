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


def test_yaku_summary_includes_subtypes_in_train_and_arena(capsys):
    sample = {"n": 20, "positive": 1, "mean_p": 0.03, "auc": 0.88, "brier": 0.05}
    metrics = {
        "rival_hidden_dora": {
            "n": 20,
            "mean_p": 0.345,
            "mean_y": 0.42,
            "mae": 0.313,
            "rmse": 0.455,
        },
        "rival_red_s": sample,
        "rival_outside": sample,
        "rival_chanta": sample,
        "rival_junchan": dict(sample, positive=0, auc=None),
        "rival_honroutou_or_chinroutou": sample,
        "rival_sanankou": sample,
        "rival_peikou": sample,
        "rival_iipeiko": sample,
        "rival_ryanpeikou": sample,
        "rival_ryan_given_peikou": sample,
        "rival_pinfu": sample,
        "rival_yakuman": sample,
        "rival_shousangen": sample,
        "rival_daisangen": sample,
        "rival_shousuushi": sample,
        "rival_daisuushi": sample,
        "rival_big_given_suushi": dict(
            sample, n=0, positive=0, auc=None, brier=None, mean_p=None
        ),
    }
    row = {"iteration": 447, "start": "normal", "predictor_metrics": metrics}
    monitor.training([row], {}, "yaku", False, None, compact=True)
    train = capsys.readouterr().out
    assert "0/20" in next(s for s in train.splitlines() if s.startswith("준짱 "))
    assert "표본 없음" in next(
        s for s in train.splitlines() if s.startswith("사희 중 대사희 ")
    )
    labels = (
        "찬타 계열",
        "찬타",
        "준짱",
        "혼·청노두",
        "산안커",
        "이페코 계열",
        "이페코",
        "량페코",
        "계열 중 량페코",
        "핑후",
        "역만·카조에",
        "소삼원",
        "대삼원",
        "소사희",
        "대사희",
        "사희 중 대사희",
    )
    profile = {k: {"n": 20, "predicted": 0.6, "actual": 1, "square": 1} for k in labels}
    profile["숨은 도라 직접"] = {
        "n": 20,
        "predicted": 6.9,
        "actual": 8,
        "square": 4,
        "absolute": 6,
    }
    profile["적5삭 보유"] = profile["산안커"]
    profile["사희 중 대사희"] = {"n": 0, "predicted": 0, "actual": 0, "square": 0}
    game = {
        "opponent": "previous",
        "step": 447,
        "audit": {"profiles": {"yaku": profile}},
    }
    analysis.render([game], "yaku")
    arena = capsys.readouterr().out
    for view in (train, arena):
        assert "미기록" not in view
        assert "숨은 도라 직접" in view and "0.345" in view and "적5삭 보유" in view
        assert set(labels) <= {
            s.split("|")[0].strip().removeprefix("previous@447 ")
            for s in view.splitlines()
            if "|" in s
        }
    del profile["찬타 계열"]
    analysis.render([game], "yaku")
    assert "찬타 계열 예측 미기록 1건  previous@447" in capsys.readouterr().out


@pytest.mark.parametrize(
    "flags, message",
    [
        ({}, "미기록"),
        ({"outside_profiles": False}, "예측 끔"),
        ({"outside_profiles": True}, "갱신 대기"),
    ],
)
def test_yaku_summary_distinguishes_unrecorded_metrics(flags, message, capsys):
    row = {
        "iteration": 446,
        "start": "normal",
        "predictor_metrics": {
            "rival_flush": {
                "n": 40,
                "positive": 1,
                "mean_p": 0.02,
                "auc": 0.87,
                "brier": 0.04,
            }
        },
    }
    monitor.training([row], flags, "yaku", False, None)
    text = capsys.readouterr().out
    assert message in text and "혼·청일색" in text and "0/0" not in text


def test_rank_monitor_shows_own_and_rivals_after_upgrade(capsys):
    row = {
        "iteration": 400,
        "start": "normal",
        "final_rank_nll": 1.15,
        "hand_rank_nll": 0.71,
    }
    four = dict(row, iteration=401, rival_hand_rank_nll=0.85, rival_final_rank_nll=1.22)
    info = {"actor_placement": True, "all_seat_ranks": True}
    monitor.training([row, four], info, "rank", False, 2)
    table = capsys.readouterr().out
    assert "상대 최종 NLL" in table and "내 정산 NLL" in table
    assert "1.22" in table and "0.85" in table
    assert "-" in next(line for line in table.splitlines() if "400" in line)
    for i, value in enumerate((1.28, 1.22, 1.16), 1):
        four[f"seat{i}_final_rank_nll"] = value
        four[f"seat{i}_hand_rank_nll"] = 0.85
    monitor.training([row, four], info, "rank", True, 2)
    detail = capsys.readouterr().out
    assert all(word in detail for word in ("본인", "하가", "대면", "상가", "1.28"))
    joint = dict(
        four, iteration=402, order_final_rank_nll=2.78, order_hand_rank_nll=1.62
    )
    monitor.training([four, joint], dict(info, joint_ranks=True), "rank", False, 2)
    table = capsys.readouterr().out
    assert "24조합 최종" in table and "24조합 정산" in table
    assert "2.78" in table and "1.62" in table
    assert "-" in next(line for line in table.splitlines() if "401" in line)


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
    launch["trio_interval"] = 40_960
    launch["all_seat_ranks"] = True
    launch["riichi_ankan_prism"] = True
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
    write_json(
        tmp_path / "run.json",
        dict(info, sessions=[old, launch], arena_legacy_through=1),
    )
    restart = monitor.snapshot(args, "settings", cache)
    assert "204,800마다 64반장  1,024,000마다 256반장  1회까지 기존 일정" in restart
    assert "trio 직접 저장" in restart and restart.count("40,960반장") == 1
    assert all(s in restart for s in ("다른 실행", "켬 v5", "켬 v6", "일반 1회"))
    assert "서1국 14" not in restart
    assert restart.count("+30/+15/0/-45") == 1
    assert "리치 후 안깡 유지" in restart

    write_json(tmp_path / "commit-0003.json", {"step": 3})
    text = monitor.snapshot(args, "settings", cache)
    assert len(monitor.pages(text, 80, 24)) == 1
    assert text.count("+30/+15/0/-45") == 2
    assert text.count("40,960반장") == 2
    info.update(actor_placement=True, all_seat_ranks=True, sessions=[old, launch])
    write_json(tmp_path / "run.json", info)
    seats = monitor.snapshot(args, "settings", cache)
    assert "순위 보조 대상" in seats and seats.count("네 좌석") == 2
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


def test_train_response_includes_defense_once_and_keeps_filter(capsys):
    metric = {"n": 11, "positive": 5, "mean_p": 0.6, "auc": 0.72, "brier": 0.15}
    row = {
        "iteration": 2,
        "start": "normal",
        "predictor_metrics": {
            "interaction_fold": metric,
            "tsumo_rank_drop": metric,
            "hand_ron": {"decisions": 8, "n": 10, "ron_auc": 0.61, "ron_min": 0.1},
        },
    }
    info = {"public_interaction": True, "fork": {"step": 1}}
    for detail in (False, True):
        monitor.training([row], info, "response", detail, 1)
        text = capsys.readouterr().out
        for label in ("좌석 간 내리기", "쯔모 순위하락", "론 최저 선택"):
            assert text.count(label) == 1
    monitor.training([row], info, "defense", False, 1)
    text = capsys.readouterr().out
    assert "쯔모 순위하락" in text and "좌석 간 내리기" not in text


def test_watch_groups_expand_to_all_sections_and_keep_filters(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        monitor, "read_section", lambda a, s, c: seen.append((a.view, s))
    )
    args = ["arena", "--out", str(tmp_path)]
    monitor.main([*args, "--watch"])
    assert [s for v, s in seen] == ["match", "riichi", "predictor", "defense", "rank"]
    seen.clear()
    monitor.main(["all", "--out", str(tmp_path), "--watch", "--detail"])
    assert [len(groups) for groups in monitor.WATCH_GROUPS.values()] == [3, 8, 5]
    for view, keys in monitor.SECTIONS.items():
        expected = set(keys)
        if view == "train":
            expected -= monitor.TRAIN_SUBSECTIONS.keys()
        assert Counter(s for v, s in seen if v == view) == Counter(expected)
    for flags in ([], ["--watch", "--section", "all"]):
        seen.clear()
        monitor.main([*args, *flags])
        assert [s for v, s in seen] == list(analysis.SECTIONS)
    seen.clear()
    monitor.main([*args, "--watch", "--section", "grp", "safety"])
    assert seen == [("arena", "grp"), ("arena", "safety")]


def test_arena_watch_one_page_per_section_with_historical_opponents(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("COLUMNS", "80")
    write_json(tmp_path / "run.json", {"schedule": ["normal"] * 259})
    write_json(tmp_path / "commit-0259.json", {"step": 259})
    stats = {
        "hands": 100,
        "riichi_hands": 25,
        "open_hands": 30,
        "offers.riichi": 40,
        "actions.riichi": 25,
        "riichi.choice.closed.declare.offers": 20,
        "riichi.choice.closed.hold.offers": 5,
        "riichi.choice.reach.declare.offers": 5,
        "riichi.choice.reach.other.offers": 10,
    }
    for key in (
        "tenpai",
        "ron",
        "wait_ready",
        "ron_quiet",
        "ron_riichi",
        "hand_ron",
        "no_safe_riichi",
        "response_reach_later_hit",
        "response_reach_later_ron",
        "response_hold_later_hit",
        "response_hold_later_ron",
    ):
        for k, v in {
            "n": 100,
            "true": 16,
            "pred": 15,
            "brier": 10,
            "auc": 0.78,
            "sum": 70,
        }.items():
            stats[f"forecast.{key}.{k}"] = v
    (tmp_path / "metrics.jsonl").write_text(
        "{}\n" * 258 + json.dumps(dict(stats, iteration=259, start="normal")) + "\n"
    )
    side = {
        "ranks": [100, 120, 140, 152],
        "hands": 100,
        "agari": 21,
        "deal_in": 10,
        "net_score": -1300,
    }
    rivals = ("wh", "wt", "previous", "mahjax", "epsilon", "miai-c", "mortal")
    for step, name in [*((233, rival) for rival in rivals), (259, "previous")]:
        monitor.evaluation.journal(
            tmp_path,
            {
                "type": "arena",
                "id": [step, name],
                "step": step,
                "opponent": name,
                "result": {
                    "pairs": 128,
                    "rank_gap": 0.2,
                    "rank_gap_95": [-0.01, 0.41],
                    "excluded_pairs": int(name == "miai-c"),
                    "A": side,
                    "B": dict(side, deal_in=13),
                },
                "behavior": {"ppo": stats, name: stats},
            },
        )
    counts = {
        "n": 65000,
        "hits": 318,
        "legal": 331,
        "min_legal": 140,
        "same_legal": 270,
    }
    placement = {
        "n": 84000,
        "top1": 0.48,
        "nll": 1.1,
        "predicted": [0.25] * 4,
        "actual": [0.25] * 4,
        "brier4": 0.15,
        "baseline": {"GRP": {"brier4": 0.16}, "현재 순위": {"brier4": 0.24}},
    }
    for g in analysis.completed(tmp_path)[0]:
        folder = analysis.report.forecast_folder(tmp_path, g)
        folder.mkdir(parents=True)
        write_json(
            folder / "summary.json",
            {"version": 1, "source": g["forecast_key"], "stats": stats},
        )
        write_json(
            folder / "analysis.json",
            {
                "version": analysis.VERSION,
                "source": g["forecast_key"],
                "step": g["step"],
                "opponent": g["opponent"],
                "placement": {"groups": {"전체": placement}},
                "audit": {
                    "defense": {
                        "WU": {"all": dict(counts, q_rows=50000, q_legal=40)},
                        g["opponent"]: {"all": counts},
                    }
                },
            },
        )
    args = SimpleNamespace(
        view="arena",
        out=tmp_path,
        history=False,
        last=None,
        opponent=None,
        detail=False,
        grouped=True,
    )
    for section, value in (
        ("match", "10.00/13.00"),
        ("riichi", "33.3%"),
        ("predictor", "0.780"),
        ("defense", "0.08%"),
        ("rank", "0.1600"),
    ):
        output = monitor.snapshot(args, section, {})
        assert value in output and "miai-c" in output and "259" in output, output
        assert "233 previous" not in output and "previous@233" not in output
        assert len(monitor.pages(output, 80, 24)) == 1, output
        if section == "match":
            assert "25.00/25.00" in output and "62.5/62.5" in output


def test_compact_training_keeps_pooled_rates_and_prism_denominators(
    monkeypatch, capsys
):
    from experiments import mahjong_wu_effect as effect

    monkeypatch.setenv("COLUMNS", "80")
    row = {
        "iteration": 260,
        "start": "normal",
        "env_steps": 1000,
        "branch_steps": 3000,
        "matches": 8192,
        "ppo_steps": 100,
        "ppo_prism_pairs": 1,
        "prism_rollin_rows": 50,
        "prism_effect_version": effect.VERSION,
        "prism_response_weight": 0.1,
        "learner_session": {"rank_prism_version": 6},
        "standing.matches": 8192,
        "branch_kind.vrpo_policy_gap": 20,
        "prism_kind.vrpo_policy_gap.steps": 2000,
        "effect.vrpo_policy_gap.repeated": 20,
        "effect.vrpo_policy_gap.both": 20,
        "effect.vrpo_policy_gap.gain": 10,
        "effect.vrpo_policy_gap.adopt": 4,
        "effect.vrpo_policy_gap.actor": 20,
        "effect.vrpo_policy_gap.worse": 1,
        "decision_q.vrpo_policy_gap.roots": 20,
        "decision_q.vrpo_policy_gap.disagree": 12,
        "decision_q.vrpo_policy_gap.measured": 10,
        "decision_q.vrpo_policy_gap.margin_sum": 45800,
        "defense.exposure.vrpo_policy_gap.q_only": 1,
        "defense.exposure.vrpo_policy_gap.actor_only": 9,
        "predictor_metrics": {
            "response_hold_later_hit": {"n": 10, "mean_p": 0.1, "positive": 1}
        },
        "offers.riichi": 100,
        "actions.riichi": 80,
        "seat_rounds": 500,
    }
    later = dict(
        row,
        iteration=261,
        predictor_metrics={
            "response_hold_later_hit": {"n": 30, "mean_p": 0.2, "positive": 6},
            "response_hold_self_draw": {"n": 10, "mean_p": 0.25, "positive": 2},
        },
    )
    for section, fields in {
        "prism": ("75.0%", "34.0%", "8/20", "1,500.0"),
        "q": ("Q 10.00%", "Actor 90.00%", "+4,580"),
        "response": ("17.50/17.50", "25.00/20.00"),
        "actor": ("80.0%", "16.0%"),
    }.items():
        monitor.training([row, later], {}, section, False, None, compact=True)
        output = capsys.readouterr().out
        assert all(s in output for s in fields), output
        assert len(monitor.pages(output, 80, 24)) == 1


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


def test_draw_gate_choice_rule_and_independent_cache(tmp_path, capsys):
    from collections import defaultdict

    from experiments.mahjong_wu_draw_gate import record

    # Both declarations together win the gate, but the single most likely
    # action is an ordinary cut. Disabling draws flips only the declaration.
    choices = [
        SimpleNamespace(kind=k, tiles=(t,))
        for k, t in (("discard", 0), ("discard", 4), ("riichi", 0), ("riichi", 4))
    ]
    view = SimpleNamespace(
        choices=choices,
        drawn=False,
        seat=0,
        seats=[SimpleNamespace(reached=i == 2, melds=[]) for i in range(4)],
    )
    stats = defaultdict(Counter)
    record(
        stats,
        view,
        2,
        torch.tensor([0.4, 0.05, 0.30, 0.25]).log(),
        torch.tensor([0.5, 0.05, 0.25, 0.2]).log(),
        SimpleNamespace(decision_tokens=True),
        masked=torch.tensor([0.4, 0.05, 0.25, 0.30]).log(),
    )
    c = stats["추격"]
    assert c["tv"] == pytest.approx(0.1)
    assert c["masked_tv"] == pytest.approx(0.05)
    assert c["masked_changed"] == c["masked_cut"] == c["masked_reach"] == 1
    assert c["reach"] == c["down"] == c["joint_down"] == c["changed"] == 1
    assert c["cut"] == c["joint"] == c["off"] == 0
    assert c["reproduced"] == 1
    game = _game(7, "epsilon")
    dest = analysis.report.forecast_folder(tmp_path, game)
    dest.mkdir(parents=True)
    row = dict(
        game, version=analysis.DRAW_VERSION, draw=stats, source=game["forecast_key"]
    )
    write_json(dest / "draw-gate.json", row)
    assert analysis.cached(tmp_path, game) is None
    assert analysis.cached(tmp_path, dict(game, forecast_key="new"), draw=True) is None
    rows, missing = analysis.records(tmp_path, games=[game], section="draw")
    assert len(rows) == 1 and not missing
    assert backfill.draw_gate(
        SimpleNamespace(out=tmp_path, refresh=False), game, None, None
    )
    analysis.render(rows, "draw", detail=True)
    text = capsys.readouterr().out
    assert "추격" in text and "개별 1위" in text and "재사용" in text
    assert "계산값만 가림" in text and "5.0000%" in text
    for fields in stats.values():
        fields.pop("masked_tv")
    analysis.render([row], "draw", detail=True)
    assert "--refresh" in capsys.readouterr().out


def test_detailed_routes_monitor_shows_old_and_resumed_settings(tmp_path, capsys):
    info = {"sessions": [{"detailed_routes": True}], "public_interaction": True}
    row = {
        "iteration": 401,
        "start": "normal",
        "learner_session": {"public_interaction": True},
    }
    monitor.settings(tmp_path, info, row, False)
    report = capsys.readouterr().out
    assert "내 역 거리·34종 쯔모" in report
    assert "31경로" in report and "20경로" in report


def test_grp_continual_monitor_labels_active_and_candidate(tmp_path, capsys):
    info = {"sessions": [{"grp_continual": True}], "public_interaction": True}
    row = {
        "iteration": 401,
        "start": "normal",
        "learner_session": {"grp_continual": True},
        "placement_source": {"file": "old-grp.pt"},
        "grp_validation": {
            "iteration": 565,
            "normal_matches": 2304000,
            "train_matches": 8192,
            "held_matches": 8192,
            "held_boards": 84000,
            "candidate_trained": 0,
            "progress_rmse": 24000,
            "previous_rmse": 23000,
            "candidate_rmse": None,
            "accepted": False,
            "rejected": 0,
            "unavailable_matches": 6144,
            "climbs": 80,
            "previous_drops": 16,
            "candidate_drops": None,
        },
    }
    monitor.settings(tmp_path, info, row, False)
    monitor.training([row], info, "grp", False, 1)
    output = capsys.readouterr().out
    for term in (
        "점수차·지속",
        "보상용 기존 순위",
        "첫 학습",
        "20.00%",
        "6,144",
        "8,192반장",
    ):
        assert term in output
    row["grp_validation"].update(
        candidate_trained=8192,
        candidate_rmse=22000,
        candidate_drops=0,
        accepted=True,
        unavailable_matches=0,
    )
    row["placement_source"] = {"file": "new-grp.pt", "inputs": "gaps"}
    monitor.training([row], info, "grp", False, 1)
    output = capsys.readouterr().out
    for term in ("보상용 점수차·남은 친", "16,384반장", "22,000.0", "0.00%"):
        assert term in output
    info["sessions"][0]["grp_inputs"] = "global"
    row["grp_validation"].update(
        candidate_inputs="global",
        candidate_trained=0,
        candidate_rmse=None,
        accepted=False,
        rejected=0,
    )
    monitor.settings(tmp_path, info, row, False)
    monitor.training([row], info, "grp", False, 1)
    output = capsys.readouterr().out
    assert "보상용 점수차·남은 친 32×1  후보 글로벌+4좌석 64×2" in output
    assert "새 구조 첫 채택 대기" in output
    row["placement_source"]["inputs"] = "global"
    row["grp_validation"].update(candidate_rmse=22000, accepted=True)
    monitor.training([row], info, "grp", False, 1)
    output = capsys.readouterr().out
    assert "보상용 글로벌+4좌석 64×2" in output and "새 구조 첫 채택 대기" not in output


def test_grp_monitor_retains_promotion_outside_window_and_distinguishes_rollback(
    capsys,
):
    probe = {
        "rate": 0.04,
        "by_points": {
            "12000": {
                "n": 500,
                "drops": 30,
                "rises": 10,
                "climbs": 100,
                "climb_drops": 10,
            }
        },
    }
    check = {
        "iteration": 585,
        "normal_matches": 2457600,
        "held_matches": 8192,
        "train_matches": 8192,
        "held_boards": 80000,
        "candidate_trained": 8192,
        "progress_rmse": 24000,
        "previous_rmse": 23000,
        "candidate_rmse": 22000,
        "accepted": True,
        "decision": "accept",
        "paired_mse_delta": -45.0,
        "paired_mse_se": 1.0,
        "worse_streak": 0,
        "rejected": 0,
        "rollback": None,
        "previous_probe": probe,
        "candidate_probe": probe,
        "violation_limit": 0.06,
        "lr": 0.0002,
    }
    row = {
        "start": "normal",
        "iteration": 417,
        "placement_source": {"file": "grp-0585-2457600.pt", "inputs": "gaps"},
        "grp_validation": check,
        "branch_grp_predicted": 90,
        "branch_grp_terminal": 10,
    }
    rows = [row]
    for i in range(1, 4):
        rows.append(
            dict(
                row,
                iteration=417 + i,
                grp_validation=dict(
                    check,
                    accepted=False,
                    decision="worse",
                    worse_streak=i,
                    previous_rmse=21000,
                    paired_mse_delta=43.0,
                    rejected=i,
                    rollback="adamw" if i == 3 else None,
                ),
            )
        )
    monitor.training(rows, {}, "grp", True, 1)
    text = capsys.readouterr().out
    for term in (
        "저장 417회",
        "2,457,600반장",
        "이후 일반 3갱신",
        "24,576반장",
        "21,000.0점",
        "복귀+AdamW",
        "12,000점",
        "6.000%",
        "10.000%",
        "90.0%",
        "0.0002",
    ):
        assert term in text
    monitor.training(rows[:1], {}, "grp", False, 1)
    assert "새 표본 검증 대기" in capsys.readouterr().out
