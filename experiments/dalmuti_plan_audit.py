"""Test short and extended options, then preview budgeted public Astra questions."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch

from experiments.astra_options import payload
from experiments.dalmuti import load_policy
from experiments.dalmuti_audit import RULES, compact, name, normalized
from experiments.dalmuti_league import League
from experiments.dalmuti_plans import (
    archive,
    choose_methods,
    compare,
    decisions,
    discover,
    encode,
    play,
    select_entries,
    train_and_predict,
    training_branches,
    validation_branches,
)
from experiments.dalmuti_successor import sample
from experiments.dalmuti_world import dataset
from vlm_rl.context import Window
from vlm_rl.planning import review_level

INSTRUCTIONS = """The candidate is a rare public decision. Its preceding move
has become less probable under a newer PPO policy. The forecasts compare the
best alternative at each horizon with PPO in normalized final score units.
Spread is disagreement among predictors. These signals are uncertain.
The horizon is measured in learner decisions. End estimates the chance of a
terminal outcome within that horizon. Lead and cards are approximate opening
initiative and own hand size IF another decision remains. Compare with PPO.
Choose b from allowed_b (zero-based in this window) and copy a legal_actions
string there as first. Preserve sound play if appropriate. Give a minimal
goal and a publicly observable handoff test for an executor on NEW observations.
Use later events only for diagnosis. Never use hindsight in a plan.
A clipped end is not terminal. """
TASK = {
    "local": """Assess the single contested move at the candidate. Specify
when PPO can safely resume at the next decision.""",
    "strategy": """Review the sequence, including entry into the rare state.
Choose where a strategic change should start. Specify a coherent intention
that can guide multiple decisions and a condition for handing back to PPO.
Do not prescribe a fixed duration.""",
}


def review_queue(cases, paths, estimates, methods, budgets):
    """Only historical observations and ex ante predictions are available here."""
    rows = []
    for j, (drop, i, t) in enumerate(cases):
        level, gaps = review_level(*(estimates[h]["ensemble"][:, j] for h in (1, 4)))
        actions = paths[i].rollout.steps[t].obs.choices
        forecasts = {}
        for h, (gain, spread) in zip((1, 4), gaps, strict=True):
            best = int(estimates[h]["world"][j, 1:].argmax())
            forecasts[h] = {
                "mode": best + 1,
                "first": name(actions[int(estimates[h]["selected"][j, best])]),
                "gain": gain,
                "spread": spread,
            }
            for key, mode in (("ppo", 0), ("alternative", best + 1)):
                end, lead, cards = estimates[h]["public"][j, mode].tolist()
                forecasts[h][key] = {"end": end, "lead": lead, "cards": cards}
        option = int(methods["world_both"][j])
        h = 1 if option <= 3 else 4
        rows.append(
            {
                "episode": i,
                "index": t,
                "entry_logp_drop": drop,
                "forecast": forecasts,
                "chosen_horizon": h if option else 0,
                "mode": forecasts[h]["mode"] if option else 0,
                "first": forecasts[h]["first"] if option else None,
                "review": level,
                "queued": False,
            }
        )
    for level, h in (("local", 1), ("strategy", 4)):
        if budgets[level] < 0:
            raise ValueError("negative review budget")
        pool = [r for r in rows if r["review"] == level]
        # Favor a large drop in entry probability and disputed consequences.
        pool.sort(
            key=lambda r: r["entry_logp_drop"] * r["forecast"][h]["spread"],
            reverse=True,
        )
        for row in pool[: budgets[level]]:
            row["queued"] = True
    return rows


def preview(path, row):
    level = row["review"]
    steps = normalized(path).rollout.steps
    before, after = (1, 1) if level == "local" else (2, 3)
    window = Window.around(len(steps), row["index"], before=before, after=after)
    starts = (
        [window.candidate] if level == "local" else list(range(window.candidate + 1))
    )
    case = {
        "level": level,
        "candidate": window.candidate,
        "allowed_b": starts,
        "clipped_left": window.start > 0,
        "clipped_right": window.stop < len(steps),
        "trajectory": window.extract(steps, compact),
        "entry_logp_drop": row["entry_logp_drop"],
        "forecast": row["forecast"],
    }
    names = sorted({a for i in starts for a in case["trajectory"][i]["legal_actions"]})
    return payload(
        "window",
        [case],
        rules=RULES,
        names=names,
        instructions=INSTRUCTIONS + TASK[level],
    )


def profiles(paths, train):
    # Characterize the options after fitting. No hand-written strategy targets.
    result = {}
    for mode in range(4):
        actions = [
            paths[r["episode"]].rollout.steps[r["index"]].obs.choices[r["first"]]
            for r in train
            if r["duration"] == 4 and r["mode"] == mode
        ]
        result[mode] = {
            "pass_rate": fmean(a.kind == "pass" for a in actions),
            "cards_per_decision": fmean(len(a.cards) for a in actions),
        }
    return result


def write_previews(out, paths, rows):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "decisions.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    for level in TASK:
        with (out / f"{level}-preview.jsonl").open("w") as f:
            for row in rows:
                if row["queued"] and row["review"] == level:
                    print(json.dumps(preview(paths[row["episode"]], row)), file=f)


def review_outcomes(rows, paths, verification):
    """Post-selection diagnostics only. No response from Astra is simulated."""
    groups = {}
    for r in verification:
        groups.setdefault(
            (r["episode"], r["index"], r["duration"], r["mode"]), []
        ).append(r)
    by_level = {}
    errors = {1: [], 4: []}
    for row in rows:
        key = row["episode"], row["index"]
        base = groups[*key, 4, 0]
        chosen = groups[*key, row["chosen_horizon"] or 4, row["mode"]]
        gain = fmean(r["score"] for r in chosen) - fmean(r["score"] for r in base)
        by_level.setdefault(row["review"], []).append(gain)
        if row["queued"]:
            by_level.setdefault("queued", []).append(gain)
        obs = paths[key[0]].rollout.steps[key[1]].obs
        for h in (1, 4):
            forecast = row["forecast"][h]
            for r in groups[*key, h, forecast["mode"]]:
                if name(obs.choices[r["first"]]) != forecast["first"]:
                    raise ValueError("executed move differs from forecast")
                if h in r["ends"]:
                    end = r["ends"][h]
                    pred = forecast["alternative"]
                    errors[h].append(
                        (
                            (pred["lead"] > 0.5) == (not end.table),
                            abs(pred["cards"] - len(end.hand)),
                            not end.table,
                        )
                    )
    return {
        "world_gain_without_astra": {k: fmean(v) for k, v in by_level.items()},
        "nonterminal_probes": {
            h: {
                "n": len(v),
                "lead_accuracy": fmean(a for a, _, _ in v),
                "lead_rate": fmean(lead for _, _, lead in v),
                "cards_mae": fmean(b for _, b, _ in v),
            }
            for h, v in errors.items()
            if v
        },
    }


def report(out, paths, cases, counts, rows, methods, training, verification):
    summary = {
        **counts,
        "cases": len(cases),
        "training_branches": len(training),
        "validation_branches": len(verification),
        "profiles": profiles(paths, training),
        "horizons": Counter(r["chosen_horizon"] for r in rows),
        "reviews": Counter(r["review"] for r in rows),
        "queued": Counter(r["review"] for r in rows if r["queued"]),
        "diagnostics": review_outcomes(rows, paths, verification),
        "performance": compare(cases, methods, verification),
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    return summary


def shortlist(paths, policy, encoder, centers, reference, budget, first):
    idx = [
        (i, j)
        for i, path in enumerate(paths)
        if i < 200 or i >= first
        for j in decisions(path)
    ]
    steps = [paths[i].rollout.steps[j] for i, j in idx]
    z, _ = encode(encoder, [(s.obs, s.action) for s in steps])
    cases, counts = select_entries(
        paths, policy, encoder, centers, idx, z, reference, budget
    )
    if not cases:
        raise ValueError("no qualifying rare entries")
    return cases, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--local", type=int, default=4)
    parser.add_argument("--strategy", type=int, default=4)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Use a second independent 200-deal cohort",
    )
    args = parser.parse_args()
    if min(args.cases, args.repeats) < 1 or min(args.local, args.strategy) < 0:
        parser.error("need positive cases and repeats, nonnegative budgets")
    if args.repeats > 100:
        parser.error("the paired seed scheme reserves 100 seeds per start")
    torch.set_num_threads(1)
    old, policy, encoder = map(load_policy, (args.old, args.current, args.encoder))
    info = torch.load(args.current, weights_only=True, map_location="cpu")
    if not info.get("league") or not info.get("skip_passes"):
        parser.error("expected a single-deal league with skipped forced passes")
    pool = info["league"]
    league = League(pool["capacity"])
    league.load_models(pool["models"], policy)
    reference = dataset(encoder, sample(args.current, 200))
    paths = archive(old, league)
    if args.confirm:
        paths.extend(archive(old, league, 200, offset=400))
    centers = discover(encoder, paths[:200])
    cases, counts = shortlist(
        paths,
        policy,
        encoder,
        centers,
        reference,
        args.cases,
        400 if args.confirm else 200,
    )
    print("shortlist", counts, len(cases), flush=True)
    training = [
        play(policy, encoder, centers, league, paths, b)
        for b in training_branches(paths)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    estimates = {}
    for h in (1, 4):
        model, estimates[h] = train_and_predict(
            policy, encoder, centers, paths, training, cases, h
        )
        torch.save(
            {
                "model": model.state_dict(),
                "config": model.world.config,
                "centers": centers,
            },
            args.out / f"planner{h}.pt",
        )
    methods = choose_methods(estimates)
    rows = review_queue(
        cases,
        paths,
        estimates,
        methods,
        {"local": args.local, "strategy": args.strategy},
    )
    write_previews(args.out, paths, rows)
    verified = [
        play(policy, encoder, centers, league, paths, b)
        for b in validation_branches(cases, args.repeats)
    ]
    print(
        json.dumps(
            report(args.out, paths, cases, counts, rows, methods, training, verified),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
