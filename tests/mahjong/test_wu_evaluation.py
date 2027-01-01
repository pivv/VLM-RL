import gzip
import json
from collections import Counter

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_wu_evaluation as ev
from experiments.mahjong_wu_diagnostics import Predictions, q_outcomes, review_sample
from experiments.run_storage import write_json


def test_stable_schedule_and_previous():
    jobs = ev.stages(2048, 1)
    assert [x.matches for x in jobs] == [
        9600,
        19200,
        28800,
        41600,
        54400,
        83072,
        102400,
        122880,
        143360,
        163840,
        184320,
        204800,
    ]
    assert dict(jobs[4].pairs) == {
        "wh": 32,
        "previous": 32,
        "wt": 32,
        "mahjax": 32,
        "epsilon": 32,
    }
    assert dict(ev.stages(2048, 1, "all")[4].pairs)["miai-c"] == 32
    assert [s.model for s in jobs if s.step in (944, 968, 1018)] == [
        "curriculum.pt",
        "hanchan-102400.pt",
        "model.pt",
    ]
    assert all(n % 4 == 0 for s in jobs for _, n in s.pairs)
    assert len(ev.stages(8192, 10)) == len(jobs)


def test_late_ftt_replaces_local_references_only_in_standard_interim():
    from experiments import mahjong_wu_compare as compare

    def plan(suite):
        return ev.stages(8192, 1, suite, "0x4x8", 18_000_000, "spiral", 2_000_000, "2x")

    standard, full, core = map(plan, ("standard", "all", "core"))
    assert standard[-1].pairs == ()
    after = [s for s in standard if s.matches > 204_800 and s.pairs]
    assert len(after) == 86
    assert (after[0].step, after[0].matches) == (155, 409_600)
    frozen = ev.fork_plan(standard, {"step": 260, "placement": {"step": 251}})
    assert frozen[0] == ev.Stage(260, 0, "fork-original.pt", ())
    assert frozen[-1].pairs == ()
    assert {dict(s.pairs)["placement"] for s in frozen if s.pairs} == {32, 128}
    for stage in frozen[1:-1]:
        assert stage.step > 260
        assert tuple(dict(stage.pairs)) == (
            "previous",
            "placement",
            "mahjax",
            "epsilon",
            "miai-c",
        )
        assert dict(stage.pairs)["placement"] == dict(stage.pairs)["previous"]
    for s, f, c in zip(standard, full, core, strict=True):
        assert (s.step, s.matches, s.model) == (f.step, f.matches, f.model)
        assert s.model == c.model
        assert set(dict(c.pairs)).issubset({"mahjax", "epsilon"})
        if s.matches == 204_800:
            assert dict(s.pairs) == dict.fromkeys(
                ("wh", "previous", "wt", "mahjax", "epsilon"), 32
            )
        if s in after:
            assert s.pairs == tuple((k, n) for k, n in f.pairs if k not in ("wh", "wt"))
            assert tuple(dict(s.pairs)) == ("previous", "mahjax", "epsilon", "miai-c")
    assert compare.SUITES["standard"] == ("wh", "wt", "mahjax", "epsilon")
    assert compare._preflight_players("standard").count("miai-c") == 1
    assert compare._preflight_players("all") == compare.SUITES["all"]
    assert compare._preflight_players("core") == compare.CORE


@pytest.mark.parametrize("packing", ["0x4x8", "0x4x8,150x4x2", "0x4x8,399x4x3"])
def test_every_fifth_arena_uses_larger_budget_at_exact_count(packing):
    options = (packing, 18_000_000, "spiral", 2_000_000, "2x", 2_048_000)
    jobs = ev.scale.plan(8192, 1, *options)
    stages = ev.stages(8192, 1, "standard", *options)
    assert len({s.step for s in stages}) == len(stages)
    targets = range(204_800, 18_000_000, 204_800)
    expected = [ev.scale.stop_at(jobs, n) for n in targets]
    checks = [s for s in stages if s.matches >= 204_800 and s.pairs]
    assert [s.matches for s in checks] == list(targets)
    assert [(s.step, s.matches) for s in checks] == expected
    opponents = ("previous", "mahjax", "epsilon", "miai-c")
    for i, stage in enumerate(checks, 1):
        assert {n for _, n in stage.pairs} == {128 if i % 5 == 0 else 32}
        if i > 1:
            assert tuple(dict(stage.pairs)) == opponents
        assert ev.checkpoint_name(8192, 1, stage.step, *options) == stage.model
    assert stages[-1].step == len(jobs) and not stages[-1].pairs


def test_arena_restart_keeps_old_snapshots_and_uses_absolute_fork_clock(tmp_path):
    run = {
        "tables_per_gpu": 1024,
        "shards": 8,
        "wu_matches": 18_000_000,
        "wu_eval_through": 2_000_000,
        "wu_packing": "0x4x8",
        "wu_curriculum": "spiral",
        "wu_riichi_drill": "2x",
        "fork": {"step": 282, "placement": {"step": 275}},
    }
    write_json(tmp_path / "commit-0399.json", {"step": 399})
    before_launch = ev.plan_for_run(run, tmp_path)
    run["arena_legacy_through"] = 399
    run["wu_arena_align_from"] = 2_457_600
    write_json(tmp_path / "commit-0490.json", {"step": 490})
    stages = ev.plan_for_run(run, tmp_path)
    assert stages[:6] == before_launch[:6]
    assert before_launch[6].matches == 2_461_696
    assert [(s.step, dict(s.pairs)["previous"] * 2) for s in stages[1:10]] == [
        (285, 64),
        (311, 64),
        (337, 64),
        (357, 256),
        (389, 64),
        (414, 64),
        (439, 64),
        (464, 64),
        (489, 256),
    ]
    for s in stages[1:6]:
        for name, n in s.pairs:
            ev.journal(
                tmp_path,
                {
                    "type": "arena",
                    "id": [s.step, name],
                    "step": s.step,
                    "opponent": name,
                    "result": {"pairs": n},
                },
            )
    assert ev.arena_status(tmp_path, run, 399)["next"] == (
        414,
        2_457_600,
        "previous",
        64,
    )
    run["fork"]["step"] = 388
    hybrid = ev.plan_for_run(run, tmp_path)
    assert hybrid[0].model == "fork-original.pt"
    assert hybrid[1:] == stages[5:]
    assert dict(hybrid[5].pairs)["placement"] == 128


def test_core_only_at_milestones(tmp_path):
    run = {"tables_per_gpu": 1024, "shards": 2}
    with ev.alongside(tmp_path, False, 2, "core"):
        jobs = ev.plan_for_run(run, tmp_path)
    assert [s.matches for s in jobs if s.pairs] == [54400, 102400]
    assert all(dict(s.pairs) == {"mahjax": 16, "epsilon": 16} for s in jobs if s.pairs)
    assert [s.model for s in jobs] == [s.model for s in ev.stages(2048, 1)]


def test_interim_timing_uses_matching_cpu_games_and_resumed_progress(
    tmp_path, monkeypatch, capsys
):
    from experiments import mahjong_wu as wu

    run = {
        "tables_per_gpu": 1024,
        "shards": 8,
        "wu_matches": 18_000_000,
        "wu_eval_through": 2_000_000,
        "wu_packing": "0x4x8",
        "wu_curriculum": "spiral",
        "wu_riichi_drill": "2x",
    }
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "commit-0132.json", {"step": 132})
    for s in ev.plan_for_run(run):
        if s.step >= 129:
            break
        for name, n in s.pairs:
            gpu = s.step == 126
            ev.journal(
                tmp_path,
                {
                    "type": "arena",
                    "id": [s.step, name],
                    "step": s.step,
                    "opponent": name,
                    "result": {"pairs": n},
                    "timing": {
                        "games": 2 * n,
                        "elapsed": 1 if gpu else 20 * n,
                        "device": "cuda" if gpu else "cpu",
                        "tables": 32,
                    },
                },
            )
    folder = tmp_path / "arena-progress/0129/wh"
    folder.mkdir(parents=True)
    log = folder / "match.log"
    log.write_text("대결 1종\n[past] cpu  완료 18/156반장  진행 14탁  정산 312국\n")
    args = ["wu", "arena-results", "--out", str(tmp_path), "--timing"]
    monkeypatch.setattr("sys.argv", args)
    with ev.lock(folder / "compare.lock"):
        wu.main()
    printed = capsys.readouterr().out
    assert "처리 118/1,280반장  남은 대결 약 3시간 13분" in printed
    assert "118/256반장  남은 시간 약 23분 0초" in printed
    assert "처리 0/256반장  측정 가능한 상대만 약 32분 0초" in printed
    assert "miai-c" in printed and "시간 미측정" in printed
    assert "181회" not in printed
    # Per-game lines include the 100 games verified before the resumed batch.
    with log.open("a") as stream:
        stream.write("[wh] 1000670059 ppo 2  119/256반장\n")
    with ev.lock(folder / "compare.lock"):
        wu.main()
    printed = capsys.readouterr().out
    assert "완료 119/256반장" in printed
    assert "처리 119/1,280반장" in printed
    assert "119/256반장  남은 시간 약 22분 50초" in printed
    monkeypatch.setattr("sys.argv", args + ["--step", "116", "--opponent", "epsilon"])
    wu.main()
    assert "64/64반장  완료  실측 10분 40초" in capsys.readouterr().out


def test_pending_progress_tracks_live_tables_without_reusing_old_attempt(
    tmp_path, monkeypatch
):
    folder = tmp_path / "arena-progress/0300/wh"
    folder.mkdir(parents=True)
    log = folder / "match.log"
    log.write_text(
        "대결 1종  동시 1종\n"
        "[past] cpu  완료 0/32반장  진행 32탁  정산 151국  123.4스텝/s\n"
        "[past] cpu  완료 3/32반장  진행 29탁  정산 175국"
    )
    monkeypatch.setattr(ev.time, "time", lambda: log.stat().st_mtime + 12)
    with ev.lock(folder / "compare.lock"):
        text = ev.match_progress(folder, 32)
        assert "대결 중" in text and "로그 12초 전" in text
        assert "완료 0/32반장" in text and "정산 151국" in text and "진행 32탁" in text
    text = ev.match_progress(folder, 32)
    assert "대결 잠금 없음" in text and "진행 32탁" not in text
    with log.open("a") as f:
        f.write("\n대결 1종  동시 1종\n")
    assert "정산" not in ev.match_progress(folder, 32)
    with log.open("a") as f:
        f.write("[wh] 1000670000 ppo 2  4/32반장\n")
    assert "완료 4/32반장" in ev.match_progress(folder, 32)
    with log.open("a") as f:
        f.write("[past] cpu  완료 1/28반장  진행 27탁  정산 123국  30.2스텝/s\n")
    assert "이번 실행 완료 1/28반장" in ev.match_progress(folder, 32)


def test_committed_only_and_deduplication(tmp_path):
    out = tmp_path
    write_json(out / "run.json", {"schedule": ["normal", "yaku"]})
    write_json(out / "commit-0001.json", {"step": 1})
    row = {
        "iteration": 1,
        "seconds": 4,
        "start": "normal",
        "matches": 8,
        "ppo_steps": 100,
        "ppo_prism_pairs": 4,
        "prism_rollin_rows": 20,
        "rollin_nonzero_rows": 15,
        "branch_reviews": [{"seed": 1}],
    }
    (out / "metrics.jsonl").write_text(json.dumps(row) + '\n{"incomplete":')
    (out / "arena.jsonl").write_text('{"torn":')
    for new in (True, False):
        assert ev.journal(out, {"id": [1, "wh"], "type": "arena"}) is new
    with gzip.open(ev.archive(out)) as f:
        header, update, result = map(json.loads, f)
    assert header["commit"]["step"] == 1
    assert update["prism"]["prism_training_share"] == pytest.approx(0.2)
    assert update["metrics"]["branch_reviews"] == row["branch_reviews"]
    assert result["id"] == [1, "wh"]


def test_failed_opponent_does_not_block_another(tmp_path, monkeypatch):
    stages = ev.stages(2048, 1)
    out = tmp_path
    write_json(
        out / "run.json",
        {"tables_per_gpu": 1024, "shards": 2, "schedule": ["normal"] * 1018},
    )
    write_json(out / "commit-0462.json", {"step": 462})
    (out / "models").mkdir()
    for stage in stages[:2]:
        (out / "models" / stage.model).touch()
    attempts = []

    def evaluate(out, stage, name, opp, *args):
        attempts.append((name, opp))
        if name == "wh":
            raise FileNotFoundError(name)

    monkeypatch.setattr(ev, "evaluate", evaluate)
    monkeypatch.setattr(ev, "refresh", lambda out: None)
    assert ev.watch(out) == 2
    assert attempts[-1] == ("previous", out / "models" / stages[0].model)
    assert len((out / "arena.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("devices", [0, 1])
def test_only_cpu_evaluation_lowers_priority_and_hides_gpu(
    tmp_path, monkeypatch, devices
):
    from unittest.mock import MagicMock

    launch = MagicMock()
    child = launch.return_value.__enter__.return_value
    child.poll.return_value = child.returncode = 0
    monkeypatch.setattr(ev.subprocess, "Popen", launch)
    monkeypatch.setattr(ev.shutil, "which", lambda _: "/usr/bin/nice")
    monkeypatch.setattr(ev, "record", lambda *args: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    ev.evaluate(
        tmp_path, ev.stages(2048, 1)[0], "wh", "wh", 2, 2, 32, devices, ev.Event()
    )
    assert launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == (
        "5" if devices else ""
    )
    assert (launch.call_args.args[0][:3] == ["/usr/bin/nice", "-n", "5"]) == (
        not devices
    )
    assert ev.os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_prediction_metrics_and_unmeasured_actions():
    meter = Predictions()
    meter.binary(
        "wait", torch.tensor([0.1, 0.5, 0.6, 0.7, 0.9]), torch.tensor([0, 1, -1, 0, 1])
    )
    row = meter.report()["wait"]
    assert (row["n"], row["positive"], row["auc"]) == (4, 2, 0.75)
    totals = Counter()
    pair = cf.Comparison(
        0,
        1,
        4.0,
        kind="test",
        additional=(cf.Comparison(0, 2, 9.0),),
        audit={"q_top": 2},
    )
    record = {"before": 1, "review": False}
    q_outcomes(totals, record, pair)
    q_outcomes(totals, {"before": 3}, pair)
    assert totals["decision_q.disagree"] == 2 and totals["decision_q.measured"] == 1
    assert totals["decision_q.q_better"] == 1 and totals["decision_q.margin_sum"] == 5
    assert record in review_sample(
        [record] + [{"review": False} for i in range(80)], 42
    )


def test_single_retry_while_watching(tmp_path, monkeypatch):
    run = {
        "tables_per_gpu": 1024,
        "shards": 2,
        "wu_packing": "68x4",
        "schedule": ["normal"] * 425,
    }
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "commit-0119.json", {"step": 119})
    stage = ev.plan_for_run(run, tmp_path)[0]
    ev.failure(tmp_path, stage, "wh", "missing han")
    calls = []

    def evaluate(out, stage, name, opponent, pairs, workers, tables, devices, stop):
        calls.append((stage.step, opponent, pairs, devices))
        folder = out / "arena-progress" / "0119" / name
        write_json(folder / "config.json", {"start": ev.INTERIM_SEED})
        write_json(
            folder / "comparison.json",
            {
                "A": {"sha256": "a", "avg_rank": 2.1},
                "B": {"sha256": "b", "avg_rank": 2.9},
                "pairs": 16,
                "rank_gap": -0.8,
            },
        )
        ev.record(out, folder, stage, name)

    monkeypatch.setattr(ev, "evaluate", evaluate)
    monkeypatch.setattr(ev, "refresh", lambda out: None)
    with ev.lock(tmp_path / "arena-progress.lock", wait=False):
        for _ in range(2):
            ev.retry(tmp_path, 119, "wh")
        with pytest.raises(ValueError):
            ev.retry(tmp_path, 119, "wt")
        with pytest.raises(ValueError):
            ev.retry(tmp_path, 185, "wh")
    assert calls == [(119, "wh", 16, 0)]
    assert len((tmp_path / "arena.jsonl").read_text().splitlines()) == 2
    status = ev.arena_status(tmp_path, run, 119)
    assert status["results"][0]["gap"] == -0.8
    assert status["results"][0]["error"] is None


def test_pipeline_watcher_survives_previous_stop_during_restart(tmp_path):
    from unittest.mock import Mock

    write_json(tmp_path / "commit-0001.json", {"step": 1})
    write_json(tmp_path / "run.json", {"schedule": ["normal", "normal"]})
    write_json(tmp_path / "failed.json", {"reason": "previous SIGINT"})
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.return_value = True
    ev.watch(tmp_path, follow=True, stop=stop)
    stop.wait.assert_called_once_with(10)
    assert (tmp_path / "failed.json").is_file()


def test_arena_results_read_only_and_success_survives_retry(
    tmp_path, monkeypatch, capsys
):
    from experiments import mahjong_wu as wu

    run = {"tables_per_gpu": 1024, "shards": 2, "wu_packing": "68x4"}
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "commit-0141.json", {"step": 141})
    stage = ev.plan_for_run(run, tmp_path)[0]
    ev.failure(tmp_path, stage, "wh", "missing han")
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["wu", "arena-results", "--out", str(tmp_path)])
    wu.main()
    text = capsys.readouterr().out
    assert "missing han" in text and "집계된 대결 결과 없음" in text
    assert "다음 185회" in text
    ev.journal(
        tmp_path,
        {
            "type": "arena",
            "id": [119, "wh", "success"],
            "step": 119,
            "opponent": "wh",
            "excluded": {"1000670004": {"ppo": "ValueError: unexpected pass"}},
            "result": {
                "A": {"avg_rank": 2.4},
                "B": {"avg_rank": 2.6},
                "pairs": 15,
                "excluded_pairs": 1,
                "rank_gap": -0.2,
                "rank_gap_95": [-0.5, 0.1],
            },
        },
    )
    ev.failure(tmp_path, stage, "wh", "busy")
    capsys.readouterr()
    saved = {p: p.read_bytes() for p in tmp_path.iterdir()}
    wu.main()
    text = capsys.readouterr().out
    assert "busy" not in text and "missing han" not in text
    assert "30반장" in text and "제외 1쌍" in text
    assert "WU 2.400  상대 2.600  차이 -0.200" in text and "+0.100" in text
    ev.show_results(tmp_path, summary=True)
    summary = capsys.readouterr().out
    assert summary.count("-/-") == 4 and "제외 쌍" in summary
    assert "시드 1000670004  ppo 단독  ValueError: unexpected pass" in summary
    assert saved == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_follow_existing_learner_after_duplicate_launch(tmp_path, monkeypatch):
    from unittest.mock import Mock

    write_json(tmp_path / "commit-0001.json", {"step": 1})
    write_json(tmp_path / "run.json", {"schedule": ["normal", "normal"]})
    write_json(tmp_path / "failed.json", {"reason": "BlockingIOError"})
    event = Mock()
    event.is_set.return_value = False
    event.wait.return_value = True
    monkeypatch.setattr(ev, "Event", lambda: event)
    with ev.lock(tmp_path / "learner.lock"):
        ev.watch(tmp_path, follow=True)
    event.wait.assert_called_once_with(10)
    event.wait.reset_mock()
    ev.watch(tmp_path, follow=True)
    event.wait.assert_not_called()


def test_arena_results_use_verified_seats_and_behavior_from_journal(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("COLUMNS", "260")
    write_json(
        tmp_path / "run.json",
        {"tables_per_gpu": 1024, "shards": 2, "wu_packing": "68x4"},
    )
    write_json(tmp_path / "commit-0250.json", {"step": 250})
    ev.journal(
        tmp_path,
        {
            "type": "arena",
            "id": [119, "wh"],
            "step": 119,
            "opponent": "wh",
            "config": {"opponent": "past"},
            "result": {
                "A": {"ranks": [1, 2, 3, 2], "hands": 100, "agari": 26, "deal_in": 9},
                "B": {
                    "rank_rates": [0.375, 0.25, 0.125, 0.25],
                    "hands": 80,
                    "agari_rate": 0.2,
                    "deal_in_rate": 0.125,
                },
                "pairs": 2,
                "rank_gap": 0.5,
            },
            "summary": {"ppo": {"hands": 5, "agari": 5}},
            "behavior": {
                "ppo": {"hands": 100, "riichi_hands": 15, "open_hands": 31},
                "past": {"hands": 80, "riichi_hands": 20, "open_hands": 0},
            },
        },
    )
    ev.show_results(tmp_path)
    output = " ".join(capsys.readouterr().out.split())
    assert "화료 방총 리치 부로" in output
    assert "WU 100 12.50% 25.00% 37.50% 25.00% 26.00% 9.00% 15.00% 31.00%" in output
    assert "상대 80 37.50% 25.00% 12.50% 25.00% 20.00% 12.50% 25.00% 0.00%" in output
    ev.show_results(tmp_path, brief=True)
    brief = capsys.readouterr().out
    assert "화료" not in brief and "차이 +0.500" in brief
    ev.show_results(tmp_path, summary=True)
    text = " ".join(capsys.readouterr().out.split())
    assert "1위 WU/상대 2위 WU/상대 3위 WU/상대 4위 WU/상대" in text
    assert "12.50/37.50 25.00/25.00 37.50/12.50 25.00/25.00" in text
    assert "화료율 방총률 리치율 부로율" in text
    assert "26.00/20.00 9.00/12.50 15.00/25.00 31.00/0.00" in text
    assert "WU선언율" not in text  # per-hand rates are not offer rates


def test_arena_rates_missing_behavior_never_assumes_zero():
    from experiments.mahjong_wu_compare import arena_rates

    seats = {"hands": 40, "ranks": [4, 0, 0, 0], "agari": 0}
    assert arena_rates(seats, {}) == (40, 1, 0, 0, 0, 0, None, None, None)
    assert arena_rates(seats, {"hands": 10, "open_hands": 2})[-1] is None


def test_arena_report_selects_checkpoints_and_splits_focal_and_other_seats(
    tmp_path, capsys, monkeypatch
):
    from experiments.mahjong_wu_display import cells

    monkeypatch.setenv("COLUMNS", "200")
    run = {"schedule": ["normal"] * 3}
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "commit-0003.json", {"step": 3})
    for step, name in ((1, "wh"), (2, "wh"), (2, "epsilon"), (3, "epsilon")):
        ev.journal(
            tmp_path,
            {
                "id": [step, name],
                "type": "arena",
                "step": step,
                "opponent": name,
                "matches": 1000 * step,
                "config": {"opponent": "past" if name == "wh" else name},
                "summary": {"ppo": {"ranks": [2, 0, 0, 0], "net_score": 9000}},
                "paired": {
                    "seeds": [{"ranks": [1, 4]}] * 2,
                    "bootstrap_95": {"candidate_dan": [56.25, 56.25]},
                },
                "result": {
                    "pairs": 2,
                    "rank_gap": -1.5,
                    "rank_gap_95": [-1.5, -1.5],
                    "A": {
                        "ranks": [4, 2, 2, 0],
                        "avg_rank": 1.75,
                        "hands": 10,
                        "net_score": 3000,
                    },
                    "B": {"ranks": [0, 2, 2, 4], "avg_rank": 3.25, "hands": 10},
                },
                "behavior": {
                    "ppo": {
                        "hands": 10,
                        "offers.riichi": 8,
                        "actions.riichi": 6,
                        "riichi.direct": 1,
                        "riichi.later": 2,
                        "south4.3.n": 2,
                        "south4.3.last": 0,
                        "south4.4.n": 3,
                        "south4.4.last": 1,
                        "forecast.tenpai.n": 5,
                        "forecast.tenpai.pred": 1.5,
                        "forecast.tenpai.true": 2,
                        "forecast.tenpai.brier": 0.7,
                    },
                    "past": {"hands": 10, "offers.riichi": 1},
                    "epsilon": {"hands": 10, "offers.riichi": 5, "actions.riichi": 2},
                },
            },
        )
    ev.show_results(tmp_path, summary=True, opponent="wh", last=1)
    text = " ".join(capsys.readouterr().out.split())
    assert "2 wh | 2,000 4 50.00/0.00 25.00/25.00 25.00/25.00 0.00/50.00" in text
    assert "1.750 -1.500 [-1.500, -1.500] 1.000 2.000 +56.25 +3,000 75.0% 0.0%" in text
    assert "1,000" not in text and "epsilon" not in text
    monkeypatch.setenv("COLUMNS", "80")
    ev.show_results(tmp_path, summary=True, opponent="epsilon", last=1)
    output = capsys.readouterr().out
    assert all(cells(line) < 80 for line in output.splitlines())
    text = " ".join(output.split())
    assert "WU선언율 상대선언율" in text and "75.0% 40.0%" in text
    ev.show_results(tmp_path, detail=True, only_step=2, opponent="wh")
    text = " ".join(capsys.readouterr().out.split())
    assert "WU 세 자리 6 2.000 33.33% 33.33% 33.33% 0.00% +45.00 +1,000" in text
    assert "상대 단독 2 4.000" in text and "-135.00 -" in text
    assert "선언 통과 후 방총 2/5 (40.0%)" in text and "선언패 방총 -" in text
    assert "4위 탈출 2/3 (66.7%)" in text
    assert "예측 30.00% 실제 40.00% Brier 0.1400" in text
    assert "epsilon" not in text
    with pytest.raises(SystemExit):
        ev.show_results(tmp_path, last=0)


def test_extended_watcher_tops_up_short_match_but_not_excluded_pairs(
    tmp_path, monkeypatch
):
    run = {
        "tables_per_gpu": 1024,
        "shards": 8,
        "wu_packing": "0x4x8",
        "wu_matches": 18_000_000,
        "wu_eval_through": 2_000_000,
        "wu_curriculum": "spiral",
        "wu_riichi_drill": "2x",
        "schedule": ["normal"] * 2311,
    }
    stage = ev.plan_for_run(run)[0]
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / stage.model).touch()
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / f"commit-{stage.step:04}.json", {"step": stage.step})
    folder = tmp_path / f"arena-progress/{stage.step:04}/wh"
    folder.mkdir(parents=True)
    write_json(folder / "config.json", {"start": ev.INTERIM_SEED})
    report = {"A": {"sha256": "a"}, "B": {"sha256": "b"}, "pairs": 16, "rank_gap": 0}
    write_json(folder / "comparison.json", report)
    ev.record(tmp_path, folder, stage, "wh")
    assert ev.arena_status(tmp_path, run, stage.step)["next"] == (
        stage.step,
        9600,
        "wh",
        64,
    )
    calls = []

    def expand(out, stage, name, opp, pairs, *rest):
        calls.append(pairs)
        write_json(
            folder / "comparison.json",
            dict(report, pairs=31, excluded_pairs=1, requested_pairs=pairs),
        )
        ev.record(out, folder, stage, name)

    monkeypatch.setattr(ev, "evaluate", expand)
    monkeypatch.setattr(ev, "refresh", lambda out: None)
    assert ev.watch(tmp_path) == ev.watch(tmp_path) == 0
    assert calls == [32]
    status = ev.arena_status(tmp_path, run, stage.step)
    assert len(status["results"]) == 1 and status["results"][0]["pairs"] == 31
    assert status["next"][0] > stage.step


def test_smaller_interim_budget_keeps_completed_large_result(
    tmp_path, monkeypatch, capsys
):
    stage = ev.Stage(233, 1_024_000, "arena-0233.pt", (("mahjax", 128),))
    monkeypatch.setattr(ev, "plan_for_run", lambda *_: [stage])
    monkeypatch.setattr(ev, "evaluate", lambda *_: pytest.fail("replayed large match"))
    monkeypatch.setattr(ev, "refresh", lambda *_: None)
    run = {
        "wu_matches": 18_000_000,
        "wu_eval_through": 2_000_000,
        "schedule": ["normal"] * 2311,
    }
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "commit-0233.json", {"step": stage.step})
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / stage.model).touch()
    folder = tmp_path / "arena-progress/0233/mahjax"
    folder.mkdir(parents=True)
    write_json(folder / "config.json", {"start": ev.INTERIM_SEED})
    write_json(
        folder / "comparison.json",
        {
            "A": {"sha256": "a", "avg_rank": 2.5},
            "B": {"sha256": "b", "avg_rank": 2.5},
            "pairs": 511,
            "excluded_pairs": 1,
            "rank_gap": 0,
        },
    )
    assert ev.watch(tmp_path) == 0
    ev.retry(tmp_path, stage.step, "mahjax")
    status = ev.arena_status(tmp_path, run, stage.step)
    assert status["next"] is None
    assert len(status["results"]) == 1 and status["results"][0]["pairs"] == 511
    ev.show_results(tmp_path, timing=True)
    text = capsys.readouterr().out
    assert "유효 511/512쌍" in text and "1,024/1,024반장" in text


def test_explicit_retry_fills_excluded_seed_and_updates_journal(tmp_path, monkeypatch):
    stage = ev.Stage(233, 1_024_000, "arena-0233.pt", (("miai-c", 128),))
    monkeypatch.setattr(ev, "plan_for_run", lambda *_: [stage])
    monkeypatch.setattr(ev, "refresh", lambda out: None)
    write_json(tmp_path / "run.json", {})
    write_json(tmp_path / "commit-0233.json", {"step": 233})
    folder = tmp_path / "arena-progress/0233/miai-c"
    folder.mkdir(parents=True)
    write_json(folder / "config.json", {"start": ev.INTERIM_SEED})
    report = {
        "A": {"sha256": "a", "avg_rank": 2.5},
        "B": {"sha256": "b", "avg_rank": 2.5},
        "pairs": 127,
        "excluded_pairs": 1,
        "rank_gap": 0,
    }
    write_json(folder / "comparison.json", report)
    ev.record(tmp_path, folder, stage, "miai-c")
    calls = []

    def fill(out, stage, name, opp, pairs, *rest):
        calls.append((name, pairs))
        write_json(
            folder / "comparison.json", dict(report, pairs=pairs, excluded_pairs=0)
        )
        ev.record(out, folder, stage, name)

    monkeypatch.setattr(ev, "evaluate", fill)
    ev.retry(tmp_path, 233, "miai-c")
    ev.retry(tmp_path, 233, "miai-c")
    assert calls == [("miai-c", 128)]
    (game,) = ev.arena_status(tmp_path, {}, 233)["results"]
    assert game["pairs"] == 128 and game["excluded"] == 0


@pytest.mark.parametrize(
    "override,expected", [([], "10000"), (["--pairs", "32"], "32")]
)
def test_ftt_final_tournament_uses_held_out_pairs(
    tmp_path, monkeypatch, override, expected
):
    import sys

    from experiments import mahjong_wu as wu
    from experiments import mahjong_wu_pipeline as pipeline

    out = tmp_path / "long"
    out.mkdir()
    write_json(
        out / "run.json", {"wu_matches": 18_000_000, "wu_eval_through": 2_000_000}
    )
    monkeypatch.setattr(pipeline, "finished", lambda *a, **k: out)
    monkeypatch.setattr(pipeline, "bundle", lambda *a, **k: out)
    calls = []
    monkeypatch.setattr(
        pipeline.subprocess, "run", lambda cmd, check: calls.append(cmd)
    )
    monkeypatch.setattr(
        sys, "argv", ["wu", "train-arena", "--out", str(out), "--no-interim", *override]
    )
    wu.main()
    cmd = calls[-1]
    assert cmd[2] == "compare" and cmd[cmd.index("--pairs") + 1] == expected
    assert cmd[cmd.index("--start") + 1] == "1000870000"
