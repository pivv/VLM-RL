"""Two independent GPU jobs using the real checkpoint and analysis manifests."""

import os
import subprocess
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
        batch=128,
        interval=60,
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
    assert all(job.command[4] == 32 for job in jobs)
    commit(args.runs[-1], 489)
    jobs, summary = compare(args)
    assert summary["common"] == [3_072_000, 2_867_200, 2_662_400, 2_457_600, 2_256_896]
    assert [job.command[4] for job in jobs] == [128] * 3 + [32] * 12
    assert all(job.command[6] == args.start for job in jobs)
    args.pairs = 64
    assert all(job.command[4] == 64 for job in compare(args)[0])
    (args.runs[-1] / "models/arena-0489.pt").unlink()
    jobs, summary = compare(args)
    assert len(jobs) == 12 and "0489" in summary["warnings"][0]


def complete_duel(job):
    _, a, b, _, n, *_ = job.command
    job.log.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        job.log.parent / "comparison.json",
        {
            "A": {
                "sha256": digest(a),
                "avg_rank": 2.4,
                "hands": 100,
                "ranks": [50, 30, 30, 18],
            },
            "B": {
                "sha256": digest(b),
                "avg_rank": 2.6,
                "hands": 100,
                "ranks": [14, 34, 34, 46],
            },
            "pairs": n,
            "rank_gap": -0.2,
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
    assert [device for _, device in started[:2]] == devices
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
    assert "prob−hybrid" in saved and "32.00%" in saved and "-0.200" in saved
    assert saved.startswith("2,256,896반장 3/3 완료 두 상대 평균순위 1위 prob 2.400")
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


def test_polling_picks_up_next_commit_without_restart(args, monkeypatch):
    args.once = False
    started = []

    def launch(job, device):
        started.append(job)
        complete_duel(job)
        return SimpleNamespace(poll=lambda: 0)

    class UntilSecondRound(NoWait):
        scans = 0

        def wait(self, delay):
            self.scans += 1
            if self.scans == 4:
                for out in args.runs:
                    commit(out, 414)
            return True

        def is_set(self):
            return self.scans >= 8

    monkeypatch.setattr(trio, "launch", launch)
    assert trio.watch(args, ["0", "1"], UntilSecondRound()) == 0
    assert len(started) == 6
    assert [job.command[1].name for job in started] == ["arena-0389.pt"] * 3 + [
        "arena-0414.pt"
    ] * 3
    assert len(trio.review.read(args.out / "summary.json")["results"]) == 6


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
