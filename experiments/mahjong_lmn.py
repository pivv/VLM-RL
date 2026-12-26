"""Run L, fit one self-play GRP, train M and N, and compare frozen policies."""

import fcntl
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments import mahjong_recipe as recipe
from experiments.mahjong_grp import SELF_GRP

ARCH = "public_players_forecast_critic"
OUT = Path("runs/mj-lmn-1024")
GRP = OUT / "grp-L.pt"
FINAL = recipe.UPDATES
PAIRS = 50
START = 1_000_410_000


def folder(name):
    version, width = recipe.settings(name)
    return recipe.directory(ARCH, version, "cpu", width, name)


def checkpoint(name, step=None):
    if step is None:
        step = recipe.default_updates(name)
    return folder(name) / f"step-{step:04}.pt"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(module, *args, log):
    print(module, *args, flush=True)
    with (OUT / log).open("a") as stream:
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments." + module, *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def training_rows(name):
    rows = [
        json.loads(line)
        for line in (folder(name) / "metrics.jsonl").read_text().splitlines()
    ]
    rows = [row for row in rows if row["kind"] == "self_play"]
    if [r["iteration"] for r in rows] != list(
        range(1, recipe.default_updates(name) + 1)
    ) or any(
        (r["matches"], r.get("practice_rounds", 0))
        != (
            (
                0,
                recipe.DRILL_BATCH
                + (
                    recipe.YAKU_EXTRA
                    if name in recipe.WAIT_EXPERIMENTS and r["start"] == "yaku"
                    else 0
                ),
            )
            if name in recipe.TABLE_EXPERIMENTS and r["start"] != "normal"
            else (recipe.BATCH, 0)
        )
        for r in rows
    ):
        raise ValueError(f"incomplete {name} training log")
    return rows


def train(name):
    out = folder(name)
    if recipe.run_plan(out) != (recipe.default_updates(name), 0):
        raise ValueError(f"unexpected schedule for {name}")
    # An active recipe holds the log lock until its subprocess exits.
    print(f"Checking or waiting for {name} at {out}", flush=True)
    with out.with_suffix(".log").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
    if not checkpoint(name).exists():
        action = "resume" if checkpoint(name, 0).exists() else "train"
        extra = ["--grp-checkpoint", GRP] if name in recipe.GRP_EXPERIMENTS else []
        run(
            "mahjong_recipe",
            ARCH,
            action,
            "--experiment",
            name,
            "--workers",
            2,
            *extra,
            log=f"{name}.log",
        )
    if not checkpoint(name).exists():
        raise ValueError(f"missing final checkpoint for {name}")
    verify(name)
    rows = training_rows(name)
    counts = {
        k: sum(r.get(k, 0) for r in rows)
        for k in (
            "matches",
            "practice_rounds",
            "rounds",
            "env_steps",
            "branch_steps",
            "branch_pairs",
            "grp_boundaries",
            "grp_abs_bonus_delta",
            "branch_grp_predicted",
            "branch_grp_terminal",
            "branch_grp_reversed",
            "branch_grp_ties_broken",
        )
    }
    if bool(counts["grp_boundaries"]) != (name != "L") or bool(
        counts["branch_grp_predicted"] + counts["branch_grp_terminal"]
    ) != (name >= "N"):
        raise ValueError(f"unexpected GRP usage for {name}")
    if name >= "S":
        counts["grp_validations"] = [
            row["grp_validation"] for row in rows if "grp_validation" in row
        ]
        counts["placement_source"] = rows[-1]["placement_source"]
        counts["normal_matches_seen"] = rows[-1]["normal_matches_seen"]
    save(OUT / f"{name}.json", counts)
    print(name, counts, flush=True)


def verify(name):
    def read(key):
        return torch.load(checkpoint(key, 0), map_location="cpu", weights_only=True)

    if name in recipe.CALCULATED_EXPERIMENTS:
        # Fresh initialization with a separate width and no L dependency.
        from experiments.mahjong_mixed import policy_from_config
        from experiments.mahjong_observer_data import wk_config

        cfg = wk_config(name)
        snapshot = read(name)
        if snapshot["config"] != cfg:
            raise ValueError(f"mismatched recipe for {name}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["seed"])
            expected = policy_from_config(cfg).state_dict()
        current = snapshot["policy"]
        if current.keys() != expected.keys() or not all(
            torch.equal(current[k], v) for k, v in expected.items()
        ):
            raise ValueError(f"different initial weights for {name}")
        return
    base = read("L")
    other = read(name)
    config = dict(base["config"], out=str(folder(name)))
    if name in recipe.GRP_EXPERIMENTS:
        config.update(
            grp_checkpoint=str(GRP),
            grp_sha256=hashlib.sha256(GRP.read_bytes()).hexdigest(),
        )
    if name >= "N":
        config.update(grp_branches=True)
    if name >= "Q":
        config.update(rank_only=True, rank_forecast=True, endgame_drills=True)
    if name >= "R":
        config.update(tile_context=True)
    if name >= "S":
        config.update(
            self_grp=SELF_GRP,
            decision_drills=True,
            rank_targets=True,
            rank_utility=recipe.S_UTILITY,
            yaku_widths=True,
            discard_context=True,
            call_routes=True,
            opponent_tiles=True,
        )
    if name >= "T":
        config.update(defense_targets=True, extended_plans=True)
    if name >= "U":
        config.update(grouped_responses=True)
    if name in recipe.CALL_HEADS:
        config.update(call_head=recipe.CALL_HEADS[name])
    mirrored = name in ("WM", "WR", *recipe.TABLE_EXPERIMENTS)
    if mirrored:
        config.update(mirror_towers=True, situational_drills=True)
        if name in ("WR", *recipe.TABLE_EXPERIMENTS):
            config.update(rank_changes=True)
        if name in recipe.TABLE_EXPERIMENTS:
            if name in ("WD", "WE", "WF", "WG", *recipe.NORMAL_PREDICTORS):
                config.update(tile_heads=True)
            if name in ("WE", "WF", "WG", *recipe.NORMAL_PREDICTORS):
                config.update(pooled_value=True)
            if name in ("WF", "WG", *recipe.NORMAL_PREDICTORS):
                config.update(no_prediction_bias=True)
            if name in ("WG", *recipe.NORMAL_PREDICTORS):
                config.update(independent_hand=True)
                if name in recipe.WAIT_EXPERIMENTS:
                    config.update(wait_profiles=True, yaku_extra=recipe.YAKU_EXTRA)
                if name == "WJ":
                    config.update(opponent_shanten=True)
                if name in recipe.TURN_EXPERIMENTS:
                    config.update(
                        turn_forecasts=True, review_contrasts=True, rare_yaku_weight=2.0
                    )
                if name == "WQ":
                    config.update(
                        score_routes=True,
                        face_memory=True,
                        hand_table=True,
                        compact_waits=True,
                        hand_melds=True,
                        draw_recovery=True,
                        table_details=True,
                        table_self=1,
                        table_reads=2,
                    )
                if name in recipe.CURRENT_HAND_EXPERIMENTS:
                    config.update(opponent_history=False)
                if name in recipe.PAYMENT_EXPERIMENTS:
                    config.update(action_payments=True)
                if name in recipe.WHOLE_WAIT_EXPERIMENTS:
                    config.update(whole_waits=True)
                if name in recipe.RIVER_EXPERIMENTS:
                    config.update(
                        hand_observer_width=128,
                        direct_yaku=True,
                        final_read="joint",
                        local_supervision=True,
                        river_context=True,
                    )
                if name in recipe.NORMAL_PREDICTORS:
                    config.update(
                        normal_only_predictors=True, practice_from_matches=True
                    )
                if "tactics_prism_from" in other["config"]:
                    config["tactics_prism_from"] = recipe.WG_TACTICS_FROM
                if "rare_prism_from" in other["config"]:
                    config["rare_prism_from"] = recipe.WG_RARE_FROM
            # An original step-zero snapshot can predate these future-only changes.
            for flag in ("paired_wall_from", "tempo_from"):
                if flag in other["config"]:
                    config[flag] = recipe.WC_PAIRED_FROM
            if "defense_prism_from" in other["config"]:
                config["defense_prism_from"] = recipe.WC_DEFENSE_FROM
            config.update(
                table_context=True,
                generated_calls=True,
                expanded_drills=True,
                updates=recipe.default_updates(name),
                prism_selection=True,
                drill_batch=recipe.DRILL_BATCH,
            )
    if name in ("W", "W0", "WM", "WR", *recipe.TABLE_EXPERIMENTS):
        config.update(action_critic=True)
        # An initial snapshot can predate the extra drills. The trainer
        # checks the completed curriculum prefix separately when resuming.
        if "situational_drills" in other["config"]:
            config.update(situational_drills=True)
        if name != "W0":
            config.update(q_weight=recipe.Q_WEIGHT)
    if (
        other["config"] != config
        or config["updates"] != recipe.default_updates(name)
        or config["batch"] != recipe.BATCH
    ):
        raise ValueError(f"mismatched recipe for {name}")
    shared, current = base["policy"], other["policy"]
    if name in recipe.TABLE_EXPERIMENTS:
        # The old state projection and two of the three seat-attention
        # blocks no longer exist. Verify the entire seeded replacement.
        from experiments.mahjong_mixed import policy_from_config

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            expected = policy_from_config(config).state_dict()
        if current.keys() != expected.keys() or not all(
            torch.equal(current[k], v) for k, v in expected.items()
        ):
            raise ValueError(f"different initial weights for {name}")
        for k in (
            "face.weight",
            "encoder.layers.0.self_attn.in_proj_weight",
            "public_encoder.layers.0.self_attn.in_proj_weight",
        ):
            if not torch.equal(shared[k], current[k]):
                raise ValueError(f"mismatched shared initialization {k}")
        return
    extras = current.keys() - shared.keys()
    if name >= "Q":
        prefixes = (
            "actor_decoder.forecast.ranks.",
            "actor_decoder.forecast.rank_project.",
            "critic_forecast.rank_project.",
        )
        if name >= "R":
            prefixes += (
                "neighborhood.weight",
                "actions.widths.weight",
                "actions.width_scale",
            )
        if name >= "S":
            prefixes += (
                "actions.route_widths.weight",
                "actions.route_scale",
                "actions.reserves.weight",
                "actions.reserve_scale",
                "actions.outcomes.call_routes.weight",
                "actions.outcomes.call_scale",
                "opponents.tiles.",
                "self_visibility.weight",
                "tile_beliefs.weight",
                "actor_routes.weight",
                "actor_targets.weight",
                "critic_targets.weight",
                "critic_routes.weight",
            )
        if name >= "T":
            prefixes += (
                "actor_situation.weight",
                "critic_situation.weight",
                "actor_seats.weight",
                "critic_seats.weight",
                "actions.outcomes.extra.weight",
                "actions.riichi_delta.weight",
            )
        if name >= "U":
            prefixes += (
                "meld_group.",
                "critic_inputs.meld_group.",
                "public_inputs.meld_group.",
                "meld_relative.",
                "critic_inputs.meld_relative.",
                "public_inputs.meld_relative.",
                "response_decoder.",
            )
        if config.get("action_critic"):
            prefixes += ("critic_features.",)
        if mirrored:
            # L used a different value tower. Both new critic attention blocks
            # must start from independent copies of the actor weights.
            prefixes += ("critic_decoder.",)
            shared = {
                k: v
                for k, v in shared.items()
                if not k.startswith(
                    ("critic_encoder.", "critic_opponents.", "critic_forecast.kind.")
                )
            }
            for target, source in (
                ("critic_encoder.", "encoder."),
                ("critic_decoder.", "actor_decoder.decoder."),
            ):
                for key, value in current.items():
                    if key.startswith(source):
                        other_key = target + key[len(source) :]
                        if other_key not in current or not torch.equal(
                            current[other_key], value
                        ):
                            raise ValueError(f"mismatched starting layer {other_key}")
        if name == "WR":
            prefixes += (
                "actor_rank_risk.",
                "critic_rank_risk.",
                "opponents.rank_changes.",
                "player_forecast.tsumo.",
            )
        if not all(any(k.startswith(p) for k in extras) for p in prefixes):
            raise ValueError(f"missing additional inputs or rank heads in {name}")
        extras = {k for k in extras if not k.startswith(prefixes)}
    if extras or not all(
        k in current and torch.equal(v, current[k]) for k, v in shared.items()
    ):
        raise ValueError(f"different initial weights for {name}")


def fit_grp():
    rows = training_rows("L")
    natural = [r for r in rows if r["start"] == "normal"]
    if any(len(r.get("grp", [])) != r["matches"] for r in natural):
        raise ValueError("missing normal-deal results for GRP")
    if not GRP.exists():
        tmp = GRP.with_suffix(".partial")
        run("mahjong_grp", folder("L") / "metrics.jsonl", "--out", tmp, log="grp.log")
        tmp.replace(GRP)
    report = torch.load(GRP, map_location="cpu", weights_only=True)["metrics"]
    report.update(
        matches=sum(r["matches"] for r in natural),
        sha256=hashlib.sha256(GRP.read_bytes()).hexdigest(),
    )
    save(OUT / "grp.json", report)
    print("Frozen GRP", report, flush=True)


def compare():
    # Evaluate the same freshly shuffled walls in each matchup. Both copies
    # act independently and play for their own rank. No GRP at inference.
    report = {}
    for a, b in ("ML", "NM", "NL"):
        path = OUT / f"{a}-vs-{b}"
        if not (path / "summary.json").exists():
            run(
                "mahjong_duel",
                checkpoint(a),
                checkpoint(b),
                "--out",
                path,
                "--pairs",
                PAIRS,
                "--start",
                START,
                "--workers",
                2,
                "--resume",
                log=path.name + ".log",
            )
        row = json.loads((path / "summary.json").read_text())
        row[a] = row.pop("candidate")
        row[b] = row.pop("reference")
        report[path.name] = row
        save(OUT / "duels.json", report)
    return report


def main():
    plan = OUT / "plan.json"
    if plan.exists() and set("QRS").intersection(
        json.loads(plan.read_text()).get("paths", {})
    ):
        raise SystemExit(
            "A newer plan is active. Resume with python -m experiments.mahjong_lq"
        )
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(
            OUT / "plan.json",
            {
                "training_matches_each": recipe.BATCH * FINAL,
                "order": [
                    "L",
                    "fit GRP from normal L matches",
                    "M and N",
                    "evaluation",
                ],
                "paths": {key: str(folder(key)) for key in "LMN"},
                "pairs_per_matchup": PAIRS,
                "evaluation_start": START,
            },
        )
        train("L")
        fit_grp()
        # Limit concurrent owners and rollout workers on a shared CPU machine.
        available = int(
            Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
        )
        with ThreadPoolExecutor(2 if available >= 8 * 1024**2 else 1) as pool:
            list(pool.map(train, "MN"))
        run(
            "mahjong_learning",
            *(checkpoint(k, step) for step in (32, 64, FINAL) for k in "LMN"),
            "--start",
            START + 1000,
            "--out",
            OUT / "learning.json",
            log="learning.log",
        )
        duels = compare()
        replays = sorted(Path("runs/mj-arena-epsilon").glob("10001900??-web.json"))
        if replays:
            run(
                "mahjong_call_distance",
                *(checkpoint(k) for k in "LMN"),
                "--replays",
                *replays,
                "--ablate",
                "--out",
                OUT / "calls.json",
                log="calls.log",
            )
        save(
            OUT / "summary.json",
            {
                "training": {
                    k: json.loads((OUT / f"{k}.json").read_text()) for k in "LMN"
                },
                "grp": json.loads((OUT / "grp.json").read_text()),
                "duels": duels,
                "learning": "learning.json",
                "calls": "calls.json" if replays else None,
            },
        )
        print("Finished", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
