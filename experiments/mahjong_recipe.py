"""Versioned Mahjong PPO curriculum. Run via bash scripts/mahjong_ppo.sh."""

import argparse
import fcntl
import json
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

from vlm_rl.envs.mahjong.policy import (
    ARCHITECTURES,
    ATTENTION_ARCHITECTURES,
    DIRECT_ARCHITECTURES,
)

# v1 fixes the match budget, wall seeds, optimizer and feedback schedule.
# A different recipe should use a new version and a separate run directory.
UPDATES = 128
BATCH = 8
SAVE_EVERY = 8
COMMON = f"""
    --seed 1222 --long --device cpu --threads 2
    --updates {UPDATES} --batch {BATCH} --epochs 2 --minibatch 256
    --lr 0.0007 --gae-lambda 0.95 --round-rewards --curriculum
    --save-every {SAVE_EVERY} --eval-seeds 0 --width 32 --layers 3
    --hand-shape --opponent-aux 0.1 --call-aux 0.1 --structured-aux
    --aux-replay 32768 --replay-batch 128 --replay-steps 32
""".split()
ATTENTION = [
    "--action-tokens",
    "--yaku-features",
    "--opponent-history",
    "--opponent-points",
]
GATE = ["--strategy-slots", "4", "--gate-balance", "0.01"]

# Different forecasts are conditional on different events. Never average the
# per-update accuracies without their denominators, especially after a stage change.
FORECAST_METRICS = {
    "samples": (
        "win_brier",
        "win_mean",
        "win_rate",
        "opponent_time_nll",
        "discard_nll",
    ),
    "win_samples": ("han_mae", "points_mae", "draws_mae"),
    "future_samples": ("ready_brier", "time_nll"),
    "ready_samples": ("wait_hit", "delay_mae"),
    "discard_samples": ("discard_hit",),
}


def directory(architecture, version="v1", device="cpu", width=32, experiment=None):
    # Preserve the path of the first four-player run.
    name = "public" if architecture == "public_players" else architecture
    suffix = (f"-w{width}" if width != 32 else "") + (
        "-cuda" if device == "cuda" else ""
    )
    if experiment:
        suffix += f"-{experiment}"
    return Path("runs") / f"mj-ppo-{name}-{version}{suffix}"


EXPERIMENTS = tuple("ABCDEFG")


def settings(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError("unknown experiment")
    return ("v3" if experiment in "EFG" else "v2", 32 if experiment == "A" else 96)


def command(
    architecture,
    action,
    version="v1",
    device="cpu",
    width=32,
    experiment=None,
    workers=None,
):
    if experiment:
        version, width = settings(experiment)
    out = directory(architecture, version, device, width, experiment)
    python = [sys.executable, "-u", "-m"]
    if action == "evaluate":
        return [
            *python,
            "experiments.mahjong_vs_sl",
            "--checkpoint",
            str(out / f"step-{UPDATES:04}.pt"),
            "--out",
            str(out / "vs-sl"),
            "--start",
            "1000060000",
            "--pairs",
            "50",
            "--workers",
            "2",
        ]
    options = COMMON.copy()
    if experiment:
        options[options.index("--lr") + 1] = "0.0003"
        options += [
            "--final-lr",
            "0.00003",
            "--entropy-coef",
            "0.03",
            "--final-entropy",
            "0.005",
            "--compact-replay",
        ]
        if experiment in "CDEFG":
            options += ["--value-head", "hlgauss"]
        if experiment in "DEFG":
            options[options.index("--gae-lambda") + 1] = "0.8"
            options += ["--value-lambda", "0.95"]
        if experiment in "FG":
            options += ["--league-size", "4"]
        if experiment == "G":
            options += ["--suit-swap"]
    if workers is not None or experiment:
        options += ["--rollout-workers", str(2 if workers is None else workers)]
    options[options.index("--device") + 1] = device
    options[options.index("--width") + 1] = str(width)
    return [
        *python,
        "experiments.mahjong_ppo",
        "--out",
        str(out),
        "--architecture",
        architecture,
        *options,
        *(["--curriculum-version", version] if version != "v1" else []),
        *(
            GATE
            if architecture in ATTENTION_ARCHITECTURES
            and architecture not in DIRECT_ARCHITECTURES
            else []
        ),
        *(ATTENTION if architecture in ATTENTION_ARCHITECTURES else []),
        *(["--resume"] if action == "resume" else []),
    ]


def progress(out):
    """Aggregate event counts. Denominators vary with round and draw counts."""
    cfg = json.loads((out / "config.json").read_text())
    stages = {}
    metrics = out / "metrics.jsonl"
    iteration = 0
    seconds = 0
    if metrics.exists():
        with metrics.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # Only complete updates while the trainer is writing.
                row = json.loads(line)
                if row["kind"] != "self_play":
                    continue
                iteration, seconds = row["iteration"], row["seconds"]
                group = stages.setdefault(row["start"], Counter())
                for key, value in row.items():
                    if key.startswith("scenario."):
                        group[key] += value
                for key in (
                    "draws.reach4",
                    "draws.exhaustive",
                    "env_steps",
                    "rollout_seconds",
                    "ppo_seconds",
                    "replay_seconds",
                ):
                    if key in row:
                        group[key] += row[key]
                if row.get("forecast_samples"):
                    for count, names in FORECAST_METRICS.items():
                        n = row.get("forecast_" + count, 0)
                        group["forecast_" + count] += n
                        if n:
                            for name in names:
                                group["forecast_" + name] += n * row["forecast_" + name]
                for key in (
                    "matches",
                    "rounds",
                    "ppo_steps",
                    "wins",
                    "seat_rounds",
                    "dealt_in",
                    "tenpai",
                    "draw_seats",
                    "actions.ron",
                    "offers.ron",
                    "actions.tsumo",
                    "offers.tsumo",
                    "actions.yao9",
                    "offers.yao9",
                ):
                    group[key] += row.get(key, 0)
    for group in stages.values():
        for count, names in FORECAST_METRICS.items():
            n = group["forecast_" + count]
            if n:
                for name in names:
                    group["forecast_" + name] /= n
        for key, num, den in (
            ("win_rate", "wins", "seat_rounds"),
            ("deal_in_rate", "dealt_in", "seat_rounds"),
            ("draw_tenpai_rate", "tenpai", "draw_seats"),
            ("take_ron", "actions.ron", "offers.ron"),
            ("take_tsumo", "actions.tsumo", "offers.tsumo"),
            ("take_yao9", "actions.yao9", "offers.yao9"),
        ):
            group[key] = group[num] / group[den] if group[den] else None
        elapsed = sum(
            group[k] for k in ("rollout_seconds", "ppo_seconds", "replay_seconds")
        )
        if elapsed:
            group["seconds_per_match"] = elapsed / group["matches"]
            group["env_steps_per_second"] = group["env_steps"] / elapsed
    return {
        "run": str(out),
        "update": iteration,
        "saved_update": max(
            (int(p.stem[5:]) for p in out.glob("step-*.pt")), default=None
        ),
        "matches": sum(g["matches"] for g in stages.values()),
        "target": cfg["updates"] * cfg["batch"],
        "seconds": seconds,
        "stages": stages,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("architecture", choices=ARCHITECTURES)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--recipe", choices=("v1", "v2", "v3"), default="v1")
    ap.add_argument(
        "--experiment",
        choices=EXPERIMENTS,
        help="preset overrides width and curriculum",
    )
    ap.add_argument("--workers", type=int)
    ap.add_argument(
        "action",
        nargs="?",
        default="train",
        choices=("train", "resume", "status", "evaluate"),
    )
    ap.add_argument("--dry-run", action="store_true", help="print the exact command")
    args = ap.parse_args()
    if args.experiment:
        args.recipe, args.width = settings(args.experiment)
    if args.width <= 0 or args.width % 4:
        ap.error("width must be a positive multiple of four")
    out = directory(
        args.architecture, args.recipe, args.device, args.width, args.experiment
    )
    if args.action == "status":
        if not (out / "config.json").exists():
            ap.error(f"no training run in {out}")
        print(json.dumps(progress(out), indent=2))
        return
    cmd = command(
        args.architecture,
        args.action,
        args.recipe,
        args.device,
        args.width,
        args.experiment,
        args.workers,
    )
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if args.action == "train" and out.exists():
        ap.error(f"{out} exists. Use status or resume an interrupted run.")
    if args.action == "resume" and not list(out.glob("step-*.pt")):
        ap.error(f"no checkpoint in {out}")
    if args.action == "evaluate" and not (out / f"step-{UPDATES:04}.pt").exists():
        ap.error("evaluation requires the final checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out / "vs-sl.log" if args.action == "evaluate" else out.with_suffix(".log")
    with log.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"another process is already writing to {log}")
        print(f"Writing to {log}", flush=True)
        result = subprocess.run(
            cmd, check=False, stdout=stream, stderr=subprocess.STDOUT
        )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
