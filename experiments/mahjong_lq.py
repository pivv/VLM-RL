"""Train the selected candidate from scratch, then evaluate against frozen L, retaining the existing run and lock paths."""

import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import torch

from experiments import mahjong_lmn as runner
from experiments.mahjong_curriculum import WC_ENDS, WC_SCHEDULE, WH_SCHEDULE

RESULTS = Path("runs/mj-lq-1024")
EARLY = Path("runs/mj-ppo-shape-v2/step-0128.pt")
STEPS = (32, 64, runner.FINAL)


def matches_at(step, candidate):
    batches = (
        (WH_SCHEDULE if candidate in runner.recipe.NORMAL_PREDICTORS else WC_SCHEDULE)[
            :step
        ].count("normal")
        if candidate in runner.recipe.TABLE_EXPERIMENTS
        else step
    )
    return batches * runner.recipe.BATCH


def plan(candidate="W"):
    return {
        **(
            {
                "progress_unit": "updates",
                "training_updates": WC_ENDS[-1],
                "targets": {"L": runner.FINAL, candidate: WC_ENDS[-1]},
                "stage_ends": WC_ENDS,
                "practice_rounds": (len(WC_SCHEDULE) - WC_SCHEDULE.count("normal"))
                * runner.recipe.DRILL_BATCH
                + (
                    runner.recipe.YAKU_EXTRA * WC_SCHEDULE.count("yaku")
                    if candidate in runner.recipe.WAIT_EXPERIMENTS
                    else 0
                ),
            }
            if candidate in runner.recipe.TABLE_EXPERIMENTS
            else {}
        ),
        "training_matches_each": runner.FINAL * runner.recipe.BATCH,
        "paths": {k: str(runner.folder(k)) for k in ("L", candidate)},
        "order": [
            "L",
            f"{candidate} from scratch with own GRP, compare against L",
            "L vs shape-v2",
        ],
        "deferred": ["M", "N", "Q", "R"],
        "deferred_grp_checkpoint": str(runner.GRP),
        "self_grp": runner.SELF_GRP,
        "s_rank_utility": runner.recipe.S_UTILITY,
        "s_recipe": "docs/mahjong-s-recipe.json",
        "candidate": candidate,
        "results": str(RESULTS),
        "pairs_by_match_count": {
            str(matches_at(step, candidate)): pairs
            for step, pairs in zip(
                (WC_ENDS[2], WC_ENDS[4], WC_ENDS[5])
                if candidate in runner.recipe.TABLE_EXPERIMENTS
                else STEPS,
                (10, 10, 50),
                strict=True,
            )
        },
    }


def duel(a, b, name, seed, pairs):
    out = RESULTS / name
    if not (out / "summary.json").exists():
        runner.run(
            "mahjong_duel",
            a,
            b,
            "--out",
            out,
            "--pairs",
            pairs,
            "--start",
            seed,
            "--workers",
            2,
            "--resume",
            log=name + ".log",
        )
    return json.loads((out / "summary.json").read_text())


def compare(step, candidate="W"):
    matches = matches_at(step, candidate)
    current = runner.checkpoint(candidate, step)
    baseline = runner.checkpoint(
        "L", runner.FINAL if candidate in runner.recipe.TABLE_EXPERIMENTS else step
    )
    out = RESULTS / f"endgame-{candidate}-{matches:04}.json"
    if not out.exists():
        runner.run(
            "mahjong_learning",
            current,
            baseline,
            "--seeds",
            0,
            "--hands",
            0,
            "--endgames",
            32,
            *(
                ["--call-cases", 192]
                if candidate in runner.recipe.TABLE_EXPERIMENTS
                else []
            ),
            "--start",
            1_000_480_000,
            "--out",
            out,
            log="learning.log",
        )
    name = f"{candidate}-vs-L-{matches:04}"
    return duel(
        current,
        baseline,
        name,
        1_000_470_000 + step * 100,
        plan(candidate)["pairs_by_match_count"][str(matches)],
    )


def run(candidate):
    runner.train("L")
    report = {}
    previous = RESULTS / "L-vs-v1-0768" / "summary.json"
    if previous.exists():
        report["L-vs-v1-0768"] = json.loads(previous.read_text())
    # Intermediate matches read only immutable snapshots. A training failure
    # must surface even if the requested evaluation checkpoint never appeared.
    name = candidate
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(runner.train, name)
        stages = WC_ENDS if name in runner.recipe.TABLE_EXPERIMENTS else STEPS
        for step in (0, *stages):
            while not runner.checkpoint(name, step).exists():
                if wait([job], timeout=15).done:
                    job.result()
                    if not runner.checkpoint(name, step).exists():
                        raise RuntimeError(f"missing {name} checkpoint {step}")
            if not step:
                runner.verify(name)
                print(name, "verified shared initial weights", flush=True)
                continue
            if step == stages[-1]:
                job.result()
            matches = matches_at(step, name)
            if name in runner.recipe.TABLE_EXPERIMENTS:
                runner.run(
                    "mahjong_stage_eval",
                    runner.folder(name),
                    "--step",
                    step,
                    log="stages.log",
                )
            if str(matches) not in plan(name)["pairs_by_match_count"]:
                continue
            report[f"{name}-vs-L-{matches:04}"] = compare(step, name)
            runner.save(runner.OUT / "duels.json", report)
    report["L-vs-shape-1024"] = duel(
        runner.checkpoint("L"), EARLY, "L-vs-shape-1024", 1_000_461_000, runner.PAIRS
    )
    runner.save(runner.OUT / "duels.json", report)
    summary = {
        "training": {
            k: json.loads((runner.OUT / f"{k}.json").read_text())
            for k in ("L", candidate)
        },
        "duels": report,
        "plan": plan(candidate),
    }
    runner.save(RESULTS / "summary.json", summary)
    runner.save(runner.OUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        choices=("S", "W", "WM", "WR", *runner.recipe.TABLE_EXPERIMENTS),
        default="W",
    )
    candidate = parser.parse_args().candidate
    torch.set_num_threads(1)
    runner.OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (
        (runner.OUT / "lq.lock").open("a") as guard,
        (runner.OUT / "run.lock").open("a") as lock,
    ):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(runner.checkpoint(k, 0).exists() for k in plan(candidate)["deferred"]):
            raise RuntimeError("A deferred training run has already started")
        if not EARLY.is_file():
            raise FileNotFoundError(EARLY)
        # The active supervisor owns run.lock until it finishes L and GRP.
        # Its queued recipe subprocesses read this plan before starting PPO.
        runner.save(runner.OUT / "plan.json", plan(candidate))
        print(
            f"L/{candidate} plan published. Waiting for the current run lock.",
            flush=True,
        )
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"L/{candidate} owns run.lock", flush=True)
        run(candidate)


if __name__ == "__main__":
    main()
