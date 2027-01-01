"""Concurrent trio duels and backfill using real checkpoint and analysis manifests."""

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import mahjong_wu_trio as trio
from experiments.run_storage import digest, write_json


def setup_run(out, fork):
    (out / "models").mkdir(parents=True)
    write_json(
        out / "run.json",
        {
            "tables_per_gpu": 1024,
            "shards": 8,
            "wu_packing": "0x4x8",
            "wu_matches": 18_000_000,
            "wu_eval_through": 2_000_000,
            "wu_curriculum": "spiral",
            "wu_riichi_drill": "2x",
            "arena_legacy_through": 399,
            "wu_arena_align_from": 2_457_600,
            "fork": {"step": fork, "placement": {"step": 275}},
        },
    )
    for step in (389, 414, 439, 464, 489):
        (out / "models" / f"arena-{step:04}.pt").write_text(f"{out.name}-{step}")
    commit(out, 389)


def commit(out, step):
    write_json(out / f"commit-{step:04}.json", {"step": step})


@pytest.fixture
def args(tmp_path):
    runs = tuple(tmp_path / name for name in trio.NAMES)
    for run in runs:
        setup_run(run, 388 if run.name == "hybrid" else 282)
    dest = tmp_path / "results"
    dest.mkdir()
    return SimpleNamespace(
        out=dest,
        runs=runs,
        start=1001070000,
        pairs=None,
        arena_tables=256,
        duel_jobs=3,
        batch=128,
        interval=60,
        every=204800,
        last=3,
        detail=True,
        once=True,
        draw=True,
    )


def compare(args):
    summary = {"warnings": [], "results": []}
    jobs = list(
        trio.comparisons(args, dict(zip(trio.NAMES, args.runs, strict=True)), summary)
    )
    return jobs, summary


def test_wait_for_equal_budgets_and_use_all_three_pairs(args):
    for out in args.runs[:2]:
        commit(out, 489)
    jobs, summary = compare(args)
    assert summary["common"] == [2_256_896]
    assert [job.command[1].parents[1].name for job in jobs] == [
        "prob",
        "prob",
        "latent",
    ]
    assert [job.command[2].parents[1].name for job in jobs] == [
        "latent",
        "hybrid",
        "hybrid",
    ]
    assert all(job.command[4] == 128 for job in jobs)
    assert sum(job.cycle.tables for job in jobs) == 768
    commit(args.runs[-1], 489)
    jobs, summary = compare(args)
    assert summary["common"] == [3_072_000, 2_867_200, 2_662_400, 2_457_600, 2_256_896]
    assert [job.command[4] for job in jobs] == [128] * 15
    assert all(job.command[6] == args.start for job in jobs)
    args.pairs = 64
    assert all(job.command[4] == 64 for job in compare(args)[0])
    (args.runs[-1] / "models/arena-0489.pt").unlink()
    jobs, summary = compare(args)
    assert len(jobs) == 12 and "0489" in summary["warnings"][0]
    assert summary["common"][0] == 2_867_200
    assert summary["next_snapshot"]["last_missing"]["models"] == ["hybrid"]


def complete_duel(job):
    _, a, b, _, n, *_ = job.command
    job.log.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        job.log.parent / "paired.json",
        {
            "seeds": [
                {"seed": job.command[6] + i, "ranks": [1 if i < n // 2 else 2, 2]}
                for i in range(n)
            ]
        },
    )
    write_json(
        job.log.parent / "comparison.json",
        {
            "A": {
                "sha256": digest(a),
                "avg_rank": 2.375,
                "net_score": 500,
                "agari": 21,
                "deal_in": 9,
                "hands": 100,
                "ranks": [n + n // 2, n // 2, n, n],
            },
            "B": {
                "sha256": digest(b),
                "avg_rank": 2.625,
                "net_score": -500,
                "agari": 17,
                "deal_in": 11,
                "hands": 100,
                "ranks": [n // 2, n + n // 2, n, n],
            },
            "pairs": n,
            "rank_gap": -0.25,
            "rank_gap_95": [-0.3, -0.1],
        },
    )
    write_json(
        job.log.parent / "behavior.json", {"ppo": {"hands": 100, "open_hands": 32}}
    )


def complete_replay(job):
    cmd = job.command
    out = cmd[cmd.index("--out") + 1]
    game = trio.analysis.completed(out)[0][0]
    draw = "--draw-gate" in cmd
    dest = trio.forecast_folder(out, game)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(
        dest / ("draw-gate.json" if draw else "analysis.json"),
        {
            "source": game["forecast_key"],
            "opponent": game["opponent"],
            "step": game["step"],
            "missing": [],
            "version": trio.analysis.DRAW_VERSION if draw else trio.analysis.VERSION,
        },
    )


class NoWait:
    def is_set(self):
        return False

    def wait(self, delay):
        return True


def test_live_status_reads_running_logs_without_a_new_scan(args, capsys):
    initial, _ = compare(args)
    a = initial[0].log
    b = args.out / "series" / "1001070032" / "prob-vs-hybrid" / "duel.log"
    c = initial[2].log
    for path in (a, b, c):
        path.parent.mkdir(parents=True, exist_ok=True)
    a.write_text(
        "[past] cuda  완료 240/256반장  진행 16탁  정산 2,312국  83.8스텝/s\n"
        "대결 1종  동시 1종\n128쌍, 총 256반장\n"
        "[past] cuda  완료 0/256반장  진행 256탁  정산 120국  100.2스텝/s\n"
        "[past] cuda  완료 5/256반장  진행 251탁  정산 1"
    )
    b.write_text(
        "[past] cuda  완료 18/156반장  진행 138탁  정산 1,312국  85,141스텝  1,220.3스텝/s\n"
    )
    c.write_text("CUDA 커널 컴파일  NVRTC sm_90  시작\n")
    old = time.time() - 75
    os.utime(c, (old, old))
    write_json(
        args.out / "summary.json",
        {
            "common": [],
            "results": [],
            "time": "now",
            "latest": {},
            "backfill": {},
            "warnings": [],
            "workers": ["대결  조합당 128쌍", "백필"],
            "logs": [str(a), str(b), str(c), "full.log"],
        },
    )
    command = ["--status", "--out", str(args.out)]
    assert trio.main(command) == 0
    text = capsys.readouterr().out
    assert "이번 바퀴  완료 118/768반장" in text
    assert "진행 256탁  정산 120국" in text
    assert "prob-vs-hybrid" in text and "85,141스텝" in text
    assert "CUDA 컴파일 중  로그 갱신 없음" in text and str(c) in text
    assert "full.log" not in text
    with b.open("a") as log:
        log.write("[prob-vs-hybrid] 1001070032 ppo 2  119/256반장\n")
    assert trio.main(command) == 0
    assert "이번 바퀴  완료 119/768반장" in capsys.readouterr().out


def test_runner_prints_live_steps_between_scans(args, monkeypatch, capsys):
    started = []

    def launch(job, device):
        started.append(job)
        job.log.parent.mkdir(parents=True, exist_ok=True)
        job.log.write_text("128쌍, 총 256반장\n")
        return SimpleNamespace(poll=lambda: None)

    class StopAfterTick:
        stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, delay):
            if self.stopped:
                return True
            for job in started:
                with job.log.open("a") as log:
                    log.write(
                        "[past] cuda  완료 0/256반장  진행 256탁  정산 0국  6,144스텝  100.2스텝/s\n"
                    )
            self.stopped = True
            return False

    monkeypatch.setattr(trio, "launch", launch)
    monkeypatch.setattr(trio, "shutdown", lambda p: None)
    monkeypatch.setattr(trio.progress, "INTERVAL", 0)
    assert trio.watch(args, ["0", "1"], StopAfterTick()) == 0
    text = capsys.readouterr().out
    assert text.count("세 모델 대결") == 1
    assert text.count("이번 바퀴  완료 0/768반장") == 2
    assert text.count("진행 256탁  정산 0국  6,144스텝") == 3


def test_two_workers_reuse_and_follow_new_results(args, monkeypatch):
    for out in args.runs:
        trio.arena.journal(
            out,
            {
                "type": "arena",
                "id": [389, "previous"],
                "step": 389,
                "opponent": "previous",
                "matches": 2_256_896,
                "result": {"pairs": 32},
            },
        )
    started = []

    def launch(job, device):
        started.append((job, device))
        if job.command[0] == "duel":
            assert device == "GPU-foo"
            complete_duel(job)
        else:
            assert device == "GPU-bar"
            complete_replay(job)
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(trio, "launch", launch)
    devices = ["GPU-foo", "GPU-bar"]
    assert trio.watch(args, devices, NoWait()) == 0
    assert len(started) == 9
    assert [device for _, device in started[:4]] == ["GPU-foo"] * 3 + ["GPU-bar"]
    summary = trio.review.read(args.out / "summary.json")
    assert list(summary["backfill"].values()) == [[2, 2]] * 3
    assert len(summary["results"]) == 3
    assert trio.watch(args, devices, NoWait()) == 0
    assert len(started) == 9
    saved = subprocess.check_output(
        [
            "bash",
            "scripts/mahjong_wu.sh",
            "trio",
            "--out",
            str(args.out),
            "--status",
            "--detail",
        ],
        text=True,
    )
    assert "prob−hybrid" in saved and "32.00%" in saved and "-0.250" in saved
    assert saved.startswith("2,256,896반장 3/3 완료 두 상대 평균순위 1위 prob 2.375")
    assert "2.375/+500" in saved and "2.625/-500" in saved
    assert "표본 선두" in saved and "판정" in saved
    # A retry invalidates just that opponent's two analyses.
    trio.arena.journal(
        args.runs[0],
        {
            "type": "arena",
            "id": [389, "previous", 2],
            "step": 389,
            "opponent": "previous",
            "matches": 2_256_896,
            "result": {"pairs": 31},
        },
    )
    for out in args.runs:
        commit(out, 414)
    assert trio.watch(args, devices, NoWait()) == 0
    assert len(started) == 14
    assert all(
        "prob" in job.label for job, device in started[9:] if device == "GPU-bar"
    )
    assert len(compare(args)[1]["results"]) == 6
    (args.runs[0] / "models/arena-0414.pt").write_text("changed")
    assert len(compare(args)[0]) == 2


def test_process_has_its_own_visible_device(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(
        trio.arena, "SCRIPT", ["bash", "-c", 'echo "$CUDA_VISIBLE_DEVICES $*"', "wu"]
    )
    job = trio.Job(
        "test", tmp_path / "test.log", ("duel", Path("a"), Path("b"), "--arena-gpus", 1)
    )
    process = trio.launch(job, "7")
    assert process.wait(timeout=5) == 0
    assert job.log.read_text().strip() == "7 duel a b --arena-gpus 1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,7"


def test_failure_does_not_block_the_other_matchups(args, monkeypatch):
    seen = []

    def launch(job, device):
        seen.append(job)
        if len(seen) == 1:
            return SimpleNamespace(poll=lambda: 1)
        complete_duel(job)
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(trio, "launch", launch)
    assert trio.watch(args, ["0", "1"], NoWait()) == 1
    assert len(seen) == 3 and compare(args)[0] == [seen[0]]
    assert trio.watch(args, ["0", "1"], NoWait()) == 0
    assert len(seen) == 4 and seen[3] == seen[0]


def test_parallel_cycle_waits_for_straggler_and_publishes_together(args, monkeypatch):
    args.once = False
    started = []

    def launch(job, device):
        assert device == "0"
        started.append(job)
        return SimpleNamespace(
            poll=lambda: 0 if (job.log.parent / "comparison.json").exists() else None
        )

    class SlowLast(NoWait):
        scans = 0

        def wait(self, delay):
            self.scans += 1
            status = trio.review.read(args.out / "summary.json")
            if self.scans == 1:
                assert len(started) == 3
                assert len({j.cycle for j in started}) == 1
                assert len({j.log for j in started}) == 3
                assert "동시 3조합  최대 768탁" in status["workers"][0]
                for job in started[:2]:
                    complete_duel(job)
                for out in args.runs:
                    commit(out, 414)
            elif self.scans == 2:
                assert len(started) == 3
                assert "동시 1조합  최대 256탁" in status["workers"][0]
                assert [status["live_duels"][j.label]["state"] for j in started] == [
                    "완료",
                    "완료",
                    "진행",
                ]
                assert status["results"] == []
                assert status["duel_speed"] is None
                complete_duel(started[-1])
            elif self.scans == 3:
                assert len(started) == 6
                assert [j.cycle.matches for j in started[3:]] == [2_457_600] * 3
                assert [r["pairs"] for r in status["results"]] == [128] * 3
                assert status["duel_speed"]["games"] == 768
                assert status["duel_speed"]["seconds"] > 0
                for job in started[3:]:
                    complete_duel(job)
                args.once = True
            else:
                pytest.fail("did not drain completed cycles")
            return True

    monkeypatch.setattr(trio, "launch", launch)
    assert trio.watch(args, ["0", "1"], SlowLast()) == 0
    assert len(trio.review.read(args.out / "summary.json")["results"]) == 6


def test_open_first_cycle_keeps_legacy_size_and_new_cycles_use_custom_capacity(args):
    args.pairs = 32
    first, _ = compare(args)
    complete_duel(first[0])
    args.pairs = None
    pending, summary = compare(args)
    assert pending == first[1:]
    assert summary["results"] == []
    for job in pending:
        complete_duel(job)
    args.once = False
    second, summary = compare(args)
    assert [r["pairs"] for r in summary["results"]] == [32] * 3
    assert [j.command[6] for j in second] == [args.start + 32] * 3
    assert "최대 768탁" in trio.running_status(second)
    args.pairs = 168
    args.arena_tables = 336
    larger, _ = compare(args)
    assert "최대 1,008탁" in trio.running_status(larger)


def test_polling_picks_up_next_commit_without_restart(args, monkeypatch):
    args.once = False
    args.duel_jobs = 1
    args.pairs = 32
    started = []

    def launch(job, device):
        started.append(job)
        complete_duel(job)
        return SimpleNamespace(poll=lambda: 0)

    class UntilSecondRound(NoWait):
        scans = 0

        def wait(self, delay):
            self.scans += 1
            if self.scans == 3:
                args.pairs = None
            if self.scans == 4:
                for out in args.runs:
                    commit(out, 414)
            if self.scans == 9:
                args.once = True
            return True

        def is_set(self):
            return self.scans >= 10

    monkeypatch.setattr(trio, "launch", launch)
    assert trio.watch(args, ["0", "1"], UntilSecondRound()) == 0
    assert len(started) == 9
    assert [job.command[1].name for job in started] == ["arena-0389.pt"] * 6 + [
        "arena-0414.pt"
    ] * 3
    assert [job.command[6] - args.start for job in started] == [0] * 3 + [32] * 3 + [
        0
    ] * 3
    rows = trio.review.read(args.out / "summary.json")["results"]
    assert [(r["pairs"], r["cycles"]) for r in rows] == [(128, 1)] * 3 + [(160, 2)] * 3


def test_repeating_only_commits_full_cycles_and_keeps_history(args, capsys):
    args.once = False
    args.pairs = 32
    for job in compare(args)[0]:
        complete_duel(job)
    args.pairs = None
    second, first = compare(args)
    assert len(second) == 3 and all(
        job.compact and job.command[4] == 128 for job in second
    )
    complete_duel(second[0])
    remaining, partial = compare(args)
    assert remaining == second[1:]
    assert partial["results"] == first["results"]
    args.once = True
    assert compare(args)[0] == remaining
    for job in remaining:
        complete_duel(job)
    jobs, summary = compare(args)
    assert jobs == []
    for row in summary["results"]:
        assert row["pairs"] == 160 and row["cycles"] == 2
        assert row["gap_histogram"] == [0, 0, 80, 80, 0, 0, 0]
        assert row["rank_gap_95"][0] < -0.25 < row["rank_gap_95"][1] < 0
        assert row["A"]["seats"] == 640
        assert row["rates"][0][-1] == 0.32
    args.once = False
    third, restarted = compare(args)
    assert restarted["results"] == summary["results"]
    assert [job.command[6] for job in third] == [args.start + 160] * 3
    for out in args.runs:
        commit(out, 414)
    args.pairs = 32
    for job in compare(args)[0]:
        complete_duel(job)
    _, updated = compare(args)
    summary = dict(updated, time="now", workers=[], backfill={})
    trio.show(summary, last=3, detail=True)
    text = capsys.readouterr().out
    assert "일반 누적" in text and "2,256,896" in text and "960" in text
    assert "2,457,600" in text and "192" in text
    comparisons, details = text.split("대결  모델", 1)
    for matchup in ("prob−latent", "prob−hybrid", "latent−hybrid"):
        assert f"2,457,600  {matchup}" in comparisons
        assert f"2,256,896  {matchup}" in comparisons
        assert f"2,457,600  {matchup}" in details
    assert "2,256,896" not in details
    assert "2,256,896반장" not in text
    trio.show(summary, last=1)
    short = capsys.readouterr().out
    assert "2,256,896" not in short
    assert "2,457,600  prob−hybrid" in short and "부로" not in short


def test_compact_duels_preserve_counts_and_pin_the_open_cycle(
    args, monkeypatch, capsys
):
    import torch

    from experiments import mahjong_arena as arena
    from experiments import mahjong_arena_batch as batch

    for job in compare(args)[0]:
        complete_duel(job)
    args.once = False
    args.pairs = 4
    job = compare(args)[0][0]
    monkeypatch.setattr(
        trio.arena,
        "SCRIPT",
        [
            "bash",
            "-c",
            'echo "$WU_ARENA_SUMMARY_ONLY $WU_ARENA_SCORES $WU_TRIO_PROGRESS"',
            "wu",
        ],
    )
    assert trio.launch(job, "0").wait(timeout=5) == 0
    assert job.log.read_text().strip() == "1 0 5"
    args.pairs = 8
    assert [j.command[4] for j in compare(args)[0]] == [4] * 3

    monkeypatch.setattr(arena, "load", lambda _: torch.nn.Identity())
    monkeypatch.setattr(batch, "decisions", lambda p, tables: [0] * len(tables))
    monkeypatch.setenv("WU_ARENA_SUMMARY_ONLY", "1")
    monkeypatch.setenv("WU_TRIO_PROGRESS", "5")
    out = job.log.parent
    arena.main(
        [
            "past",
            "--checkpoint",
            str(job.command[1]),
            "--previous",
            str(job.command[2]),
            "--games",
            "2",
            "--start",
            str(job.command[6]),
            "--arena-tables",
            "4",
            "--out",
            str(out),
        ]
    )
    assert "완료 0/4반장  진행 4탁  정산 0국  0스텝" in capsys.readouterr().out
    assert not list(out.glob("*-ppo.json")) and not list(out.glob("*-past.json"))
    assert trio.review.read(out / "paired.json")["pairs"] == 2
    for player in ("ppo", "past"):
        side = trio.review.read(out / "all_seats.json")[player]
        assert side["seats"] == 8
        assert side["hands"] == trio.review.read(out / "behavior.json")[player]["hands"]


def test_learner_exports_survive_without_a_trio_worker(args):
    import torch

    from experiments import mahjong_fleet as fleet

    args.every = trio.series.INTERVAL
    for out in args.runs:
        cfg = dict(trio.review.read(out / "run.json"), device="cpu", wu_tables=8192)
        runtime = fleet.Runtime(SimpleNamespace(out=out, shards=8, until=None))
        for step in (414, 419, 420, 421):
            state = {
                "iteration": step,
                "config": cfg,
                "policy": {"a": torch.tensor(step)},
                "optimizer": {"step": step},
            }
            runtime.commit(out, state, league=step == 420)
        models = out / "models"
        assert not (out / "commit-0419.json").exists()
        assert not (out / "recovery-0419.pt").exists()
        assert (out / "step-0420.pt").is_file()
        assert [p.name for p in models.glob("trio-*.pt")] == ["trio-0419-2498560.pt"]
        for name, step in (("arena-0414.pt", 414), ("trio-0419-2498560.pt", 419)):
            saved = torch.load(models / name, weights_only=True)
            assert (
                set(saved) == {"config", "policy"}
                and saved["policy"]["a"].item() == step
            )

    jobs, summary = compare(args)
    assert summary["common"] == [2_498_560, 2_457_600, 2_256_896]
    assert jobs[0].command[1] == args.runs[0] / "models/trio-0419-2498560.pt"
    assert not (args.out / "snapshots").exists()
    args.every = 204_800
    assert compare(args)[1]["common"] == [2_457_600, 2_256_896]


def test_trio_ignores_export_until_training_commit(args):
    from experiments import mahjong_fleet as fleet

    out = args.runs[0]
    cfg = dict(trio.review.read(out / "run.json"), device="cpu", wu_tables=8192)
    runtime = fleet.Runtime(SimpleNamespace(out=out, shards=8, until=None))
    state = {"iteration": 394, "config": cfg, "policy": {}}
    cache = args.out / "snapshots" / "prob"

    def pending(timing):
        assert (out / "models/trio-0394-2297856.pt").is_file()
        assert 2_297_856 not in trio.snapshots(out, cache, [])

    runtime.commit(out, state, False, before_publish=pending)
    assert trio.snapshots(out, cache, [])[2_297_856].model == "trio-0394-2297856.pt"
    assert not cache.exists()


def test_trio_boundaries_share_the_arena_clock(args):
    scale = trio.arena.scale
    cfg = trio.review.read(args.runs[0] / "run.json")
    assert not trio.arena.trio_checkpoints(8192, 1, matches=204_800)
    assert trio.series.INTERVAL * 5 == trio.arena.INTERIM_INTERVAL == 204_800
    for packing in ("0x4x8", "0x4x8,399x4x3"):
        options = scale.plan_options(dict(cfg, wu_packing=packing))
        stages = trio.arena.trio_checkpoints(8192, 1, **options)
        jobs = scale.plan(8192, 1, **options)
        assert all(jobs[i - 1].task == "normal" for i in stages)
        assert [s.matches for s in stages.values() if s.matches >= 2_457_600] == list(
            range(2_457_600, 18_000_000, 40_960)
        )
        for arena in trio.arena.stages(8192, 1, **options):
            if arena.pairs and arena.matches >= 2_457_600:
                assert stages[arena.step].matches == arena.matches
        if packing == "0x4x8":
            assert stages[394].matches == 2_297_856
            assert stages[414].matches == 2_457_600
            assert stages[439].matches == 2_662_400


def test_pin_intermediate_policy_before_other_runs_catch_up(args):
    import torch

    args.every = trio.series.INTERVAL
    assert args.every == 40_960
    for index, out in enumerate(args.runs):
        cfg = dict(trio.review.read(out / "run.json"), wu_tables=8192, wu_drills=1)
        path = out / "recovery-0394.pt"
        torch.save(
            {
                "config": cfg,
                "iteration": 394,
                "policy": {"a": torch.ones(1)},
                "optimizer": {},
            },
            path,
        )
        pointer = out / "commit-0394.json"
        meta = {"step": 394, "file": path.name, "sha256": digest(path)}
        commit(out, 395)
        if index == 2:
            write_json(pointer, dict(meta, sha256="wrong"))
            _, waiting = compare(args)
            assert waiting["common"] == [2_256_896]
            assert "SHA-256" in waiting["warnings"][0]
        write_json(pointer, meta)
        jobs, summary = compare(args)
        assert summary["warnings"] == []
        assert summary["latest"][out.name] == 2_297_856
        if index < 2:
            assert len(jobs) == 3
        pointer.unlink()
        path.unlink()
    jobs, summary = compare(args)
    assert summary["common"] == [2_297_856, 2_256_896]
    assert [job.command[4] for job in jobs] == [128] * 6
    model = torch.load(jobs[0].command[1], weights_only=True)
    assert set(model) == {"config", "policy"} and model["policy"]["a"].item() == 1
    args.every = 204_800
    assert compare(args)[1]["common"] == [2_256_896]


@pytest.mark.parametrize(
    "gap,ci,expected",
    [
        (-0.09375, [-0.328, 0.141], ("prob", "우열 미정")),
        (-0.09, [-0.17, -0.01], ("prob", "우세")),
        (0.09, [0.01, 0.17], ("latent", "우세")),
        (0.09, [0.0, 0.17], ("latent", "우열 미정")),
        (0, [-0.1, 0.1], ("동률", "우열 미정")),
        (0.09, None, ("latent", "CI 없음")),
    ],
)
def test_matchup_lead_and_uncertainty(gap, ci, expected):
    row = {"a": "prob", "b": "latent", "rank_gap": gap, "rank_gap_95": ci}
    assert trio.matchup(row) == expected


def test_partial_standings_and_equal_opponent_weight(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    games = [
        {
            "a": "prob",
            "b": "latent",
            "pairs": 32,
            "A": {"avg_rank": 2.453125},
            "B": {"avg_rank": 2.546875},
            "rank_gap": -0.09375,
            "rank_gap_95": [-0.328, 0.141],
        },
        {
            "a": "prob",
            "b": "hybrid",
            "pairs": 16,
            "A": {"avg_rank": 2.625},
            "B": {"avg_rank": 2.375},
            "rank_gap": 0.25,
            "rank_gap_95": [0.01, 0.5],
        },
        {
            "a": "latent",
            "b": "hybrid",
            "pairs": 32,
            "A": {"avg_rank": 2.53125},
            "B": {"avg_rank": 2.46875},
        },
    ]
    trio.standings(2_256_896, games[:2])
    text = capsys.readouterr().out
    assert "prob 0.094 앞섬 (우열 미정)" in text
    assert "hybrid 0.250 앞섬 (우세)" in text
    assert "1위" not in text
    trio.standings(2_256_896, games)
    assert "1위 hybrid 2.422 | 공동 2위 prob·latent 2.539" in capsys.readouterr().out


def test_dan_ci_keeps_shared_seeds_and_upgrades_previous_totals(args):
    args.once = False
    # All three matchups use identical rank pairs. The middle model's
    # opponent-balanced score cancels exactly in every bootstrap replicate.
    for _ in range(2):
        jobs, _ = compare(args)
        for job in jobs:
            complete_duel(job)
    _, result = compare(args)
    assert not result["warnings"]
    rows = result["results"]
    assert trio.averages(rows, "dan") == {"prob": 5.625, "latent": 0, "hybrid": -5.625}
    assert rows[0]["dan_ci"]["latent"] == [0, 0]
    assert 0 < rows[0]["dan_gap_95"][0] < 11.25 < rows[0]["dan_gap_95"][1]
    path = next(args.out.glob("*/series-*/totals.json"))
    data = trio.review.read(path)
    data.pop("dan")
    for r in data["rows"]:
        r.pop("dan_gap_95")
    write_json(path, data)
    assert compare(args)[1]["results"] == rows


def test_next_common_snapshot_reports_missing_legacy_exports(args, capsys):
    args.every = trio.series.INTERVAL
    for run in args.runs:
        middle = run.name == "latent"
        commit(run, 409 if middle else 399)
        path = "trio-0409-2420736.pt" if middle else "trio-0399-2338816.pt"
        (run / "models" / path).touch()
    _, summary = compare(args)
    assert summary["common"] == [2_256_896]
    pending = summary["next_snapshot"]
    assert pending["matches"] == 2_420_736
    assert pending["last_missing"] == {"matches": 2_379_776, "models": ["latent"]}
    assert pending["steps"]["prob"] == (399, 409)
    trio.show(dict(summary, time="now", workers=[], backfill={}), 1)
    text = capsys.readouterr().out
    assert "latent 409회 확보" in text and "prob 399→409회" in text
    for run in args.runs:
        commit(run, 414)
    _, summary = compare(args)
    assert summary["common"][0] == 2_457_600
    assert summary["next_snapshot"]["matches"] == 2_498_560
