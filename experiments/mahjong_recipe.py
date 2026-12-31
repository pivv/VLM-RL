"""Versioned Mahjong PPO curriculum. Run via bash scripts/mahjong_ppo.sh."""

import argparse
import fcntl
import json
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

from experiments.mahjong_curriculum import WC_SCHEDULE
from experiments.mahjong_wu_scale import WU_UTILITY
from vlm_rl.envs.mahjong.policy import (
    ARCHITECTURES,
    ATTENTION_ARCHITECTURES,
    DIRECT_ARCHITECTURES,
)

# v1 fixes the match budget, wall seeds, optimizer and feedback schedule.
# A different recipe should use a new version and a separate run directory.
UPDATES = 128
BATCH = 8
DRILL_BATCH = 32
YAKU_EXTRA = 16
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
    "payment_samples": (
        "payment_brier",
        "payment_observed",
        "payment_estimate",
        "payment_mse",
    ),
    "future_samples": ("ready_brier", "time_nll"),
    "ready_samples": ("wait_hit", "delay_mae"),
    "discard_samples": ("discard_hit",),
}


# WS has no neural own-hand score/time outputs. Win calibration is scored
# only on executed discards. Opponent labels still cover other decisions.
CALIBRATED_METRICS = {
    "samples": ("opponent_time_nll", "discard_nll"),
    "calibration_samples": ("win_brier", "win_mean", "win_rate"),
    "win_samples": (),
    "discard_samples": ("discard_hit",),
}


def directory(
    architecture,
    version="v1",
    device="cpu",
    width=32,
    experiment=None,
    *,
    jax_tables=None,
    batch_features=None,
):
    # Preserve the path of the first four-player run.
    name = "public" if architecture == "public_players" else architecture
    suffix = (f"-w{width}" if width != 32 else "") + (
        "-cuda" if device == "cuda" else ""
    )
    if experiment:
        suffix += f"-{experiment}"
    if jax_tables:
        suffix += f"-jax-{jax_tables}"
    if batch_features:
        suffix += f"-features-{batch_features}"
    return Path("runs") / f"mj-ppo-{name}-{version}{suffix}"


# WP preserves WO's full prediction stack and removes cross-hand player history.
CALCULATED_EXPERIMENTS = ("WS", "WT", "WU")
CURRENT_HAND_EXPERIMENTS = ("WP", "WQ", *CALCULATED_EXPERIMENTS)
PAYMENT_EXPERIMENTS = ("WO", *CURRENT_HAND_EXPERIMENTS)
WHOLE_WAIT_EXPERIMENTS = ("WN", *PAYMENT_EXPERIMENTS)
RIVER_EXPERIMENTS = ("WL", *WHOLE_WAIT_EXPERIMENTS)
TURN_EXPERIMENTS = ("WK", *RIVER_EXPERIMENTS)
WAIT_EXPERIMENTS = ("WI", "WJ", *TURN_EXPERIMENTS)
NORMAL_PREDICTORS = ("WH", *WAIT_EXPERIMENTS)
TABLE_EXPERIMENTS = ("WC", "WD", "WE", "WF", "WG", *NORMAL_PREDICTORS)
EXPERIMENTS = (
    *tuple("ABCDEFGHIJKLMNOPQRSTUVW"),
    "W0",
    "WM",
    "WR",
    *TABLE_EXPERIMENTS,
    "X",
)
CALL_HEADS = {
    "V": "hand",
    "W": "incoming",
    "W0": "incoming",
    "WM": "incoming",
    "WR": "incoming",
    **dict.fromkeys(TABLE_EXPERIMENTS, "incoming"),
    "X": "followup",
}
Q_WEIGHT = 0.1
# Preserve the completed WC prefix through the step-0024 snapshot.
WC_PAIRED_FROM = 25
WG_TACTICS_FROM = WC_PAIRED_FROM
WG_RARE_FROM = WC_PAIRED_FROM
WC_DEFENSE_FROM = 78  # First normal update after the 72-update checkpoint.
GRP_EXPERIMENTS = tuple("MNOPQR")
S_UTILITY = [35000, 5000, -15000, -40000]


def default_updates(experiment):
    return len(WC_SCHEDULE) if experiment in TABLE_EXPERIMENTS else UPDATES


def settings(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError("unknown experiment")
    if experiment in CALCULATED_EXPERIMENTS:
        return "v3", 128
    return ("v3" if experiment >= "E" else "v2", 32 if experiment == "A" else 96)


def command(
    architecture,
    action,
    version="v1",
    device="cpu",
    width=32,
    experiment=None,
    workers=None,
    *,
    grp_checkpoint=None,
    updates=None,
    practice_updates=0,
    step=None,
    games=8,
    arena_start=1000220000,
    jax_tables=None,
    batch_features=None,
):
    if experiment:
        version, width = settings(experiment)
    if (
        experiment in CURRENT_HAND_EXPERIMENTS
        and architecture != "public_players_forecast_critic"
    ):
        raise ValueError(
            f"{experiment} uses public_players_forecast_critic without strategy slots"
        )
    base = default_updates(experiment)
    if updates is None:
        updates = base
    if step is None:
        step = updates
    out = directory(
        architecture,
        version,
        device,
        width,
        experiment,
        jax_tables=jax_tables,
        batch_features=batch_features,
    )
    python = [sys.executable, "-u", "-m"]
    if action == "probe":
        return [
            *python,
            "experiments.mahjong_learning",
            str(out / "step-0000.pt"),
            str(out / f"step-{step:04}.pt"),
            "--out",
            str(out / f"learning-{step:04}.json"),
            *(["--endgames", "32"] if experiment and experiment >= "O" else []),
            *(["--call-cases", "192"] if experiment in TABLE_EXPERIMENTS else []),
        ]
    if action == "mahjax":
        # The device selects the training run. The arena itself always uses CPU.
        return [
            "bash",
            "scripts/mahjong_arena.sh",
            "mahjax",
            "--checkpoint",
            str(out / f"step-{step:04}.pt"),
            "--out",
            str(out / f"vs-mahjax-{step:04}-{arena_start}"),
            "--start",
            str(arena_start),
            "--games",
            str(games),
            "--workers",
            str(2 if workers is None else workers),
        ]
    if action == "evaluate":
        return [
            *python,
            "experiments.mahjong_vs_sl",
            "--checkpoint",
            str(out / f"step-{updates:04}.pt"),
            "--out",
            str(out / "vs-sl"),
            "--start",
            "1000060000",
            "--pairs",
            "50",
            "--workers",
            "2",
        ]
    if (experiment in GRP_EXPERIMENTS) != bool(grp_checkpoint):
        raise ValueError("only experiments M through R require --grp-checkpoint")
    options = COMMON.copy()
    options[options.index("--updates") + 1] = str(updates)
    if updates > base:
        options += ["--schedule-updates", str(base)]
        if practice_updates:
            options += ["--practice-updates", str(practice_updates)]
    if grp_checkpoint:
        options += ["--grp-checkpoint", str(grp_checkpoint)]
    if experiment and experiment >= "N":
        options += ["--grp-branches"]
    if experiment and experiment >= "O":
        options += ["--rank-only"]
    if experiment and experiment >= "P":
        options += ["--rank-forecast"]
    if experiment and experiment >= "Q":
        options += ["--endgame-drills"]
    if experiment and experiment >= "R":
        options += ["--tile-context"]
    if experiment and experiment >= "S":
        options += [
            "--self-grp",
            "--decision-drills",
            "--rank-targets",
            "--rank-utility",
            *map(str, WU_UTILITY if experiment == "WU" else S_UTILITY),
            "--yaku-widths",
            "--discard-context",
            "--call-routes",
            "--opponent-tiles",
        ]
    if experiment and experiment >= "T":
        options += ["--defense-targets", "--extended-plans"]
    if experiment and experiment >= "U":
        options += ["--grouped-responses"]
    if experiment in CALL_HEADS:
        options += ["--call-head", CALL_HEADS[experiment]]
    if experiment in ("W", "W0", "WM", "WR", *TABLE_EXPERIMENTS):
        options += ["--action-critic", "--situational-drills"]
        if experiment in ("WM", "WR", *TABLE_EXPERIMENTS):
            options += ["--mirror-towers"]
        if experiment in ("WR", *TABLE_EXPERIMENTS):
            options += ["--rank-changes"]
        if experiment in TABLE_EXPERIMENTS:
            options += [
                "--table-context",
                "--generated-calls",
                "--expanded-drills",
                "--prism-selection",
                "--paired-wall-from",
                str(WC_PAIRED_FROM),
                "--tempo-from",
                str(WC_PAIRED_FROM),
                "--defense-prism-from",
                str(WC_DEFENSE_FROM),
                "--drill-batch",
                str(DRILL_BATCH),
            ]
        if experiment in ("WD", "WE", "WF", "WG", *NORMAL_PREDICTORS):
            options += ["--tile-heads"]
        if experiment in ("WE", "WF", "WG", *NORMAL_PREDICTORS):
            options += ["--pooled-value"]
        if experiment in ("WF", "WG", *NORMAL_PREDICTORS):
            options += ["--no-prediction-bias"]
        if experiment in ("WG", *NORMAL_PREDICTORS):
            options += [
                "--independent-hand",
                "--tactics-prism-from",
                str(WG_TACTICS_FROM),
                "--rare-prism-from",
                str(WG_RARE_FROM),
            ]
        if experiment in WAIT_EXPERIMENTS:
            options += ["--wait-profiles", "--yaku-extra", str(YAKU_EXTRA)]
        if experiment == "WJ":
            options += ["--opponent-shanten"]
        if experiment in TURN_EXPERIMENTS:
            options += [
                "--turn-forecasts",
                "--review-contrasts",
                "--rare-yaku-weight",
                "2",
            ]
        if experiment in ("WQ", *CALCULATED_EXPERIMENTS):
            options += [
                "--score-routes",
                "--face-memory",
                "--compact-waits",
                "--hand-melds",
                "--draw-recovery",
                "--table-details",
            ]
            if experiment in CALCULATED_EXPERIMENTS:
                options += [
                    "--token-roles",
                    "--calculated-hand",
                    "--table-fusion",
                    "joint_readout",
                ]
            else:
                options += ["--hand-table", "--table-self", "1", "--table-reads", "2"]
        if experiment in ("WT", "WU"):
            options += ["--review-predictor-errors"]
        if experiment == "WU":
            options += [
                "--decision-tokens",
                "--ron-distribution",
                "--reader-layers",
                "2",
            ]
        if experiment in PAYMENT_EXPERIMENTS:
            options += ["--action-payments"]
        if experiment in WHOLE_WAIT_EXPERIMENTS:
            options += ["--whole-waits"]
        if experiment in RIVER_EXPERIMENTS:
            if experiment not in CALCULATED_EXPERIMENTS:
                options += [
                    "--hand-observer-width",
                    "128",
                    "--hand-observer-layers",
                    "2",
                    "--direct-yaku",
                ]
            options += [
                "--final-read",
                "unified" if experiment in CALCULATED_EXPERIMENTS else "joint",
                "--local-supervision",
                "--river-context",
            ]
        if experiment in NORMAL_PREDICTORS:
            options += ["--normal-only-predictors", "--practice-from-matches"]
        if experiment != "W0":
            options += ["--q-weight", str(Q_WEIGHT)]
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
        if experiment >= "C":
            options += ["--value-head", "hlgauss"]
        if experiment >= "D":
            options[options.index("--gae-lambda") + 1] = "0.8"
            options += ["--value-lambda", "0.95"]
        if experiment >= "F":
            options += ["--league-size", "4"]
        if experiment >= "G":
            options += ["--suit-swap"]
        if experiment >= "H":
            options[options.index("--layers") + 1] = "4"
            options += ["--public-layers", "2", "--critic-layers", "3"]
        if experiment >= "I":
            options += ["--tile-safety"]
        if experiment >= "J":
            options += [
                "--branches-per-match",
                "2",
                "--branch-repeats",
                "2",
                "--branch-weight",
                "0.1",
            ]
        if experiment >= "K":
            options += ["--separate-public"]
        if experiment >= "L":
            options += ["--opponent-yaku"]
    if jax_tables:
        if experiment not in ("WT", "WU") or workers not in (None, 1):
            raise ValueError("Use WT or WU with one batched collector for --jax-tables")
        workers = 1
        options += ["--jax-tables", jax_tables]
    if batch_features:
        if (
            experiment not in ("WT", "WU")
            or workers not in (None, 1)
            or (
                batch_features != device
                and not (
                    experiment == "WU" and device == "cuda" and batch_features == "cpu"
                )
            )
        ):
            raise ValueError(
                "WT and WU feature kernels need one collector on the training device"
            )
        workers = 1
        options += ["--batch-features", batch_features]
    if workers is not None or experiment:
        options += ["--rollout-workers", str(2 if workers is None else workers)]
    options[options.index("--device") + 1] = device
    options[options.index("--width") + 1] = str(width)
    attention = ATTENTION if architecture in ATTENTION_ARCHITECTURES else []
    if experiment in CURRENT_HAND_EXPERIMENTS:
        attention = [flag for flag in attention if flag != "--opponent-history"]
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
        *attention,
        *(["--resume"] if action in ("resume", "extend") else []),
    ]


def run_plan(out):
    """The queue can extend a run without editing the active trainer's config."""
    config = out / "config.json"
    cfg = json.loads(config.read_text()) if config.exists() else {}
    plan = out / "extension.json"
    if plan.exists():
        extra = json.loads(plan.read_text())
        if extra["updates"] > cfg.get("updates", 0):
            cfg.update(extra)
    return cfg.get("updates", default_updates(out.name.split("-")[-1])), cfg.get(
        "practice_updates", 0
    )


def planned_budget(cfg, updates, practice):
    """Report complete matches and single-hand exercises in separate units."""
    if cfg.get("wu_tables"):
        from experiments import mahjong_wu_scale as scale

        totals = scale.totals(scale.from_config(cfg)[:updates])
        return totals["matches"], totals["practice_rounds"]
    if not cfg.get("drill_batch"):
        return updates * cfg["batch"], 0
    from experiments.mahjong_curriculum import training_stage

    span = cfg.get("schedule_updates", cfg["updates"])
    stages = Counter(
        training_stage(
            i,
            span,
            cfg.get("curriculum_version", "v1"),
            practice,
            endgame=cfg.get("endgame_drills", False),
            decision_drills=cfg.get("decision_drills", False),
            situational_drills=cfg.get("situational_drills", False),
            expanded_drills=cfg.get("expanded_drills", False),
            practice_from_matches=cfg.get("practice_from_matches", False),
        )
        for i in range(1, updates + 1)
    )
    normal = stages["normal"]
    extra = cfg.get("yaku_extra", 0) * stages["yaku"]
    return normal * cfg["batch"], (updates - normal) * cfg["drill_batch"] + extra


def progress(out):
    """Aggregate event counts. Denominators vary with round and draw counts."""
    cfg = json.loads((out / "config.json").read_text())
    forecast_metrics = (
        CALIBRATED_METRICS if cfg.get("calculated_hand") else FORECAST_METRICS
    )
    stages = {}
    grp = {"validations": []} if cfg.get("self_grp") else None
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
                if grp is not None:
                    grp.update(
                        source=row["placement_source"],
                        normal_matches=row["normal_matches_seen"],
                    )
                    if "grp_validation" in row:
                        grp["validations"].append(row["grp_validation"])
                group = stages.setdefault(row["start"], Counter())
                for key, value in row.items():
                    if key.startswith(
                        (
                            "scenario.",
                            "practice_start.",
                            "review.",
                            "branch_kind.",
                            "defense.",
                            "tactics.",
                            "rare.",
                            "change.",
                            "settled.",
                            "actions.",
                            "offers.",
                            "call_offers.",
                            "calls.",
                        )
                    ):
                        group[key] += value
                for key in (
                    "draws.reach4",
                    "draws.exhaustive",
                    "env_steps",
                    "branch_pairs",
                    "branch_steps",
                    "branch_rollouts",
                    "branch_wall_trials",
                    "branch_wall_reversals",
                    "branch_abs_gap",
                    "branch_alt_better",
                    "branch_ties",
                    "branch_grp_predicted",
                    "branch_grp_terminal",
                    "branch_grp_reversed",
                    "branch_grp_ties_broken",
                    "grp_boundaries",
                    "grp_abs_bonus_delta",
                    "predictor_update",
                    "replay_draws",
                    "rollout_seconds",
                    "ppo_seconds",
                    "replay_seconds",
                ):
                    if key in row:
                        group[key] += row[key]
                if row.get("forecast_samples"):
                    for count, names in forecast_metrics.items():
                        n = row.get("forecast_" + count, 0)
                        group["forecast_" + count] += n
                        if n:
                            for name in names:
                                group["forecast_" + name] += n * row["forecast_" + name]
                for key in (
                    "matches",
                    "practice_rounds",
                    "practice_match_endings",
                    "practice_reserved",
                    "practice_unavailable",
                    "final_win_reviews",
                    "rounds",
                    "ppo_steps",
                    "wins",
                    "seat_rounds",
                    "dealt_in",
                    "tenpai",
                    "draw_seats",
                ):
                    group[key] += row.get(key, 0)
    for group in stages.values():
        for count, names in forecast_metrics.items():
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
        group["total_env_steps"] = group["env_steps"] + group["branch_steps"]
        for name in ("defense", "tactics", "rare"):
            # Exclude drills and the ordinary matches before activation.
            if group.get(name + ".matches"):
                added = group[name + ".added"]
                covered = group.get(name + ".covered", added)
                group[name + ".coverage"] = covered / group[name + ".matches"]
                if name == "defense":
                    added += group.get("defense.sacrifice_added", 0)
                group[name + ".extra_rollouts"] = 2 * cfg["branch_repeats"] * added
        if group["branch_pairs"]:
            group["branch_mean_abs_gap"] = (
                group["branch_abs_gap"] / group["branch_pairs"]
            )
        if elapsed:
            if group["matches"]:
                group["seconds_per_match"] = elapsed / group["matches"]
            elif group["practice_rounds"]:
                group["seconds_per_drill"] = elapsed / group["practice_rounds"]
            group["env_steps_per_second"] = group["env_steps"] / elapsed
    target, practice = run_plan(out)
    matches, drills = planned_budget(cfg, target, practice)
    configured, _ = planned_budget(cfg, cfg["updates"], cfg.get("practice_updates", 0))
    return {
        "run": str(out),
        "update": iteration,
        "saved_update": max(
            (int(p.stem[5:]) for p in out.glob("step-*.pt")), default=None
        ),
        "matches": sum(g["matches"] for g in stages.values()),
        "practice_rounds": sum(g["practice_rounds"] for g in stages.values()),
        "target": matches,
        "target_practice_rounds": drills,
        "target_updates": target,
        "configured_matches": configured,
        "practice_matches": 0 if cfg.get("drill_batch") else practice * cfg["batch"],
        "seconds": seconds,
        "stages": stages,
        **({"self_grp": grp} if grp is not None else {}),
    }


def at_checkpoint(out, step):
    """Only include work up to this checkpoint, even during active training."""
    matches = drills = env = extra = seconds = 0
    seen = 0
    with (out / "metrics.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["kind"] != "self_play" or row["iteration"] > step:
                continue
            seen = row["iteration"]
            seconds = row["seconds"]
            matches += row["matches"]
            drills += row.get("practice_rounds", 0)
            env += row["env_steps"]
            extra += row.get("branch_steps", 0)
    if seen != step:
        raise ValueError("missing training metrics for checkpoint")
    return {
        "step": step,
        "seconds": seconds,
        "matches": matches,
        **({"practice_rounds": drills} if drills else {}),
        "env_steps": env,
        "branch_steps": extra,
        "total_env_steps": env + extra,
    }


def deferred(experiment, grp_checkpoint):
    """Respect a changed comparison plan even for jobs queued by an older runner."""
    if not experiment or not grp_checkpoint:
        return False
    plan = Path(grp_checkpoint).parent / "plan.json"
    if not plan.is_file():
        return False
    data = json.loads(plan.read_text())
    return data.get("deferred_grp_checkpoint", data.get("grp_checkpoint")) == str(
        grp_checkpoint
    ) and experiment in data.get("deferred", [])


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
    ap.add_argument("--batch-features", choices=("cpu", "cuda"))
    ap.add_argument(
        "--jax-tables",
        choices=("cpu", "gpu"),
        help="checked MahJax batch for WT or WU normal hanchans only",
    )
    ap.add_argument("--grp-checkpoint", type=Path, help="frozen GRP for M through R")
    ap.add_argument("--step", type=int, help="evaluation checkpoint")
    ap.add_argument("--total-matches", type=int, help="cumulative target for extend")
    ap.add_argument(
        "--practice-matches",
        type=int,
        help="initial extension span with 1 in 4 special starts",
    )
    ap.add_argument("--games", type=int, default=8, help="MahJax hanchan per lineup")
    ap.add_argument("--arena-start", type=int, default=1000220000)
    ap.add_argument(
        "action",
        nargs="?",
        default="train",
        choices=("train", "resume", "extend", "status", "probe", "evaluate", "mahjax"),
    )
    ap.add_argument("--dry-run", action="store_true", help="print the exact command")
    args = ap.parse_args()
    if args.jax_tables and (
        args.experiment not in ("WT", "WU") or args.workers not in (None, 1)
    ):
        ap.error("--jax-tables requires WT or WU and one batched collector")
    if args.action in ("train", "resume", "extend") and (
        args.experiment in GRP_EXPERIMENTS
    ) != bool(args.grp_checkpoint):
        ap.error("only experiments M through R require --grp-checkpoint")
    if args.experiment:
        args.recipe, args.width = settings(args.experiment)
    if args.width <= 0 or args.width % 4:
        ap.error("width must be a positive multiple of four")
    out = directory(
        args.architecture,
        args.recipe,
        args.device,
        args.width,
        args.experiment,
        jax_tables=args.jax_tables,
        batch_features=args.batch_features,
    )
    updates, practice = run_plan(out)
    if args.action == "extend":
        if args.experiment in TABLE_EXPERIMENTS:
            if args.practice_matches is not None:
                ap.error("table-context experiments extend only ordinary matches")
            if args.total_matches:
                args.total_matches += (
                    default_updates(args.experiment) - UPDATES
                ) * BATCH
        if (
            not args.total_matches
            or args.total_matches <= updates * BATCH
            or (args.total_matches - updates * BATCH) % (BATCH * SAVE_EVERY)
        ):
            ap.error(
                "extend needs a larger --total-matches in complete checkpoint intervals"
            )
        if args.practice_matches is not None:
            if (
                args.recipe != "v3"
                or args.practice_matches < 0
                or args.practice_matches % (16 * BATCH)
            ):
                ap.error("use complete 16-update practice cycles with v3")
            if updates > UPDATES and args.practice_matches != practice * BATCH:
                ap.error("cannot change a previously scheduled practice span")
            practice = args.practice_matches // BATCH
        updates = args.total_matches // BATCH
        if practice > updates - UPDATES:
            ap.error("practice span exceeds the extension")
    elif args.total_matches is not None or args.practice_matches is not None:
        ap.error("match budget options require extend")
    if args.step is None:
        args.step = updates
    if args.action == "mahjax" and (
        args.step < 0
        or args.step > updates
        or (args.step != updates and args.step % SAVE_EVERY)
        or args.games < 1
        or args.arena_start
        < 1222
        + updates
        * (
            (DRILL_BATCH if args.experiment in TABLE_EXPERIMENTS else BATCH)
            + (YAKU_EXTRA if args.experiment in WAIT_EXPERIMENTS else 0)
        )
    ):
        ap.error("use a saved step, positive games and fresh arena seeds")
    if args.action == "probe" and not (
        0 < args.step <= updates
        and (args.step == updates or args.step % SAVE_EVERY == 0)
    ):
        ap.error("use a saved step after initialization")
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
        grp_checkpoint=args.grp_checkpoint,
        updates=updates,
        practice_updates=practice,
        step=args.step,
        games=args.games,
        arena_start=args.arena_start,
        jax_tables=args.jax_tables,
        batch_features=args.batch_features,
    )
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if args.action in ("train", "resume", "extend") and deferred(
        args.experiment, args.grp_checkpoint
    ):
        raise SystemExit(f"{args.experiment} deferred by the updated comparison plan")
    if args.action == "train" and out.exists():
        ap.error(f"{out} exists. Use status or resume an interrupted run.")
    if args.action in ("resume", "extend") and not list(out.glob("step-*.pt")):
        ap.error(f"no checkpoint in {out}")
    if args.action == "evaluate" and not (out / f"step-{updates:04}.pt").exists():
        ap.error("evaluation requires the final checkpoint")
    if args.action == "probe":
        if not (out / f"step-{args.step:04}.pt").exists():
            ap.error("missing evaluation checkpoint")
        with (out / f"learning-{args.step:04}.log").open("a") as log:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(Path(cmd[cmd.index("--out") + 1]).read_text())
        return
    if args.action == "mahjax":
        if not (out / f"step-{args.step:04}.pt").exists():
            ap.error("missing evaluation checkpoint")
        arena = Path(cmd[cmd.index("--out") + 1])
        arena.mkdir(exist_ok=True)
        with (arena / "arena.log").open("a") as log:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            report = {
                "training": at_checkpoint(out, args.step),
                "arena": json.loads((arena / "summary.json").read_text()),
            }
            paired = json.loads((arena / "paired.json").read_text())
            del paired["seeds"]
            report["paired"] = paired
            (arena / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out / "vs-sl.log" if args.action == "evaluate" else out.with_suffix(".log")
    with log.open("a") as stream:
        if args.action == "extend":
            with (out / "extension.lock").open("a") as queue:
                try:
                    fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    ap.error("an extension is already waiting")
                if updates <= run_plan(out)[0]:
                    ap.error("extension already scheduled")
                plan = out / "extension.json"
                tmp = plan.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"updates": updates, "practice_updates": practice})
                )
                tmp.replace(plan)
                print(
                    f"Queued through update {updates}. Waiting for {log}",
                    flush=True,
                )
                fcntl.flock(stream, fcntl.LOCK_EX)
        else:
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
