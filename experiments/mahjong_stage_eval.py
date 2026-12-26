"""Frozen pre/post WC drills against three fixed opponents. No training writes."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments import mahjong_lmn as runner
from experiments.mahjong_curriculum import (
    WC_ENDS,
    WC_PHASES,
    defense_table,
    endgame_table,
)
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_learning import opening
from experiments.mahjong_mixed import load
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_yaku_starts import YakuStart
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.placement import index as rank

# Revisit the identical test cases for retention. Never feed these walls or
# labels to PPO, GRP, replay, or the branching selector.
TEST_SEED = 1_001_000_000
TASKS = tuple(dict.fromkeys(t for phase in WC_PHASES for t in phase if t != "normal"))
COUNTS = {"call_drill": 576, "yaku": 384}


def case(task, index):
    first = TEST_SEED + 10000 * TASKS.index(task)
    seed = first + index
    if task == "yaku":
        start = YakuStart(advanced=True, sample=(index, first))
        table = Table((), seed, 169, wall_transform=start)
        return table, start.seat, start.shape
    if task in ("one_away", "tenpai"):
        return opening(seed, task), index % 4, task
    if task == "defense":
        table, name = defense_table(seed, 169)
        return table, (table.dealer + 1) % 4, name
    if task == "endgame":
        table, name = endgame_table(seed, 169, False, index % 3)
    else:
        table, name, _ = decision_table(
            seed, 169, task, seed - index % 8, call_offset=index - index % 8
        )
    return table, table.turn, name


def note_action(row, obs, action, encoded):
    choice = obs.choices[action]
    if obs.choices[0].kind == "pass":
        kind = obs.choices[1].kind
        row.setdefault("take_" + kind, int(action != 0))
        return
    if "first_min_shanten" not in row:
        i = obs.hand.index(choice.tiles[0])
        row.update(
            first_min_shanten=int(encoded.shape[i, 1] == 0),
            first_tenpai=int(encoded.shape[i, 2]),
            first_ukeire=round(float(encoded.shape[i, 4]) * 32),
            first_riichi=int(choice.kind == "riichi"),
        )


@torch.inference_mode()
def evaluate(task, policies, opponent, count):
    """Only the focus seat changes. The wall, opponents and seat stay paired."""
    rows = []
    for lo in range(0, count, 32):
        games = []
        for i in range(lo, min(lo + 32, count)):
            table, seat, name = case(task, i)
            entry = {"index": i, "case": name, "before": {}, "after": {}}
            rows.append(entry)
            for label, model in policies.items():
                games.append((deepcopy(table), seat, model, entry[label]))
        while games:
            groups = defaultdict(list)
            for t, seat, policy, row in games:
                if len(t.choices) == 1:
                    t.play(0)
                else:
                    groups[policy if t.turn == seat else opponent].append(
                        (t, seat, row)
                    )
            for policy, batch in groups.items():
                inputs = [policy.encode(t.observation) for t, _, _ in batch]
                logits = policy.action_logits(inputs)
                for (t, seat, row), x, scores in zip(
                    batch, inputs, logits, strict=True
                ):
                    a = choose_greedy(t.choices, scores[: len(t.choices)], policy)
                    if t.turn == seat:
                        note_action(row, t.observation, a, x)
                    t.play(a)
            for t, seat, _, row in games:
                if t.phase == "play":
                    continue
                wins = t.result["wins"]
                won = [w for w in wins if w["seat"] == seat]
                initial = (t.dealer - t.round) % 4
                row.update(
                    rank_gain=rank(t.start_scores, seat, initial)
                    - rank(t.scores(), seat, initial),
                    points=int(t.result["delta"][seat]),
                    win=int(bool(won)),
                    deal_in=int(any(w.get("from") == seat for w in wins)),
                    yakuman=int(any(w["yakuman"] for w in won)),
                    ends_match=int(t.phase == "end"),
                    yaku=[YAKUS[k] for w in won for k, _ in w["yaku"]],
                )
            games = [g for g in games if g[0].phase == "play"]
        print(task, len(rows), "/", count, flush=True)
    return rows


def paired_interval(rows, field, block):
    # Some synthetic exercises use a common prefix, or a pair of walls
    # differing only in the dora indicator. Resample whole design blocks.
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["index"] // block].append(r["after"][field] - r["before"][field])
    sums = np.array([sum(group) for group in clusters.values()])
    sizes = np.array([len(group) for group in clusters.values()])
    ids = np.random.default_rng(1222).integers(len(sums), size=(2000, len(sums)))
    means = sums[ids].sum(1) / sizes[ids].sum(1)
    return {
        "change": float(sums.sum() / sizes.sum()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "blocks": len(sums),
    }


def summarize(task, rows):
    # Thresholds are provisional triage criteria, never PPO targets.
    block = 8 if task.endswith("_drill") and task != "call_drill" else 1
    diff = {
        field: paired_interval(rows, field, block)
        for field in ("points", "win", "deal_in")
    }
    out = {"cases": len(rows), "paired": diff}
    for side in ("before", "after"):
        metrics = defaultdict(list)
        for r in rows:
            for field, value in r[side].items():
                if field != "yaku":
                    metrics[field].append(value)
        out[side] = {
            k: {"n": len(v), "mean": sum(v) / len(v)} for k, v in metrics.items()
        }
    lo, hi = diff["points"]["ci95"]
    # A flat learning curve can hide failure at both checkpoints. Apply
    # absolute checks only to elementary shape preservation, not tactical
    # choices such as whether to call, pass a win, fold or declare riichi.
    check = {
        "tenpai": "first_tenpai",
        "one_away": "first_min_shanten",
        "kokushi_drill": "first_tenpai",
    }.get(task)
    skill = out["after"].get(check)
    if diff["points"]["blocks"] < 20:
        verdict = "more_evaluation"
    elif hi < 0:
        verdict = "extra_practice"
        out["reason"] = "score_regression"
    elif skill and skill["n"] >= 40 and skill["mean"] < 0.8 and lo <= 0:
        verdict = "extra_practice"
        out["reason"] = check
    elif lo > 0 and diff["deal_in"]["ci95"][0] <= 0:
        verdict = "improved"
    else:
        verdict = "more_evaluation"
    out["verdict"] = verdict
    return out


def report(task, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"]].append(row)
    return {
        "overall": summarize(task, rows),
        "by_case": {k: summarize(task, v) for k, v in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, choices=WC_ENDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    phase = WC_ENDS.index(args.step)
    out = args.run / "stages" / f"{args.step:04}"
    out.mkdir(parents=True, exist_ok=True)
    opponent = load(runner.checkpoint("L"))
    current = load(args.run / f"step-{args.step:04}.pt")
    final = args.step == WC_ENDS[-1]
    tasks = TASKS if final else [t for t in TASKS if t in WC_PHASES[phase]]
    results = {}
    for task in tasks:
        # At the final checkpoint, compare with the last time this skill
        # appeared in practice, not just the start of the normal-only phase.
        before = (
            max(
                end
                for end, phase_tasks in zip(WC_ENDS, WC_PHASES, strict=True)
                if task in phase_tasks
            )
            if final
            else (0, *WC_ENDS)[phase]
        )
        path = out / f"{task}.json"
        if not path.exists():
            previous = load(args.run / f"step-{before:04}.pt")
            rows = evaluate(
                task,
                {"before": previous, "after": current},
                opponent,
                COUNTS.get(task, 192),
            )
            runner.save(path, {"before": before, "after": args.step, "rows": rows})
        data = json.loads(path.read_text())
        results[task] = {"before": before, **report(task, data["rows"])}
        runner.save(out / "summary.json", results)


if __name__ == "__main__":
    main()
