"""Behavioral evidence from recorded hands. No access to it during action selection."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.mahjong_observer_eval import evaluate
from experiments.mahjong_observer_fit import samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong import yaku_distance as yd


def response(o, action):
    """Retrospective weak labels only. Shanten and available choices are private."""
    threats = np.flatnonzero(o.state[5:8])
    if o.state[4] or len(threats) != 1 or o.choices[action, 0] != 1:
        return None
    ids = np.flatnonzero(o.choices[:, 0] == 1)
    positions = o.choices[ids, 2] - 1
    safe = o.safety[positions, threats[0]] != 0
    if safe.all() or not safe.any():
        return "no_contrast"
    rows = o.outcomes
    ready = rows[rows[:, yd.KNOWN] == 1]
    shanten = dict(zip(ready[:, yd.PARENT] - 1, ready[:, yd.SHANTEN], strict=True))
    if not all(i in shanten for i in ids):
        return "unscored"
    distance = np.array([shanten[i] for i in ids])
    # Compare only dilemmas where safety costs at least one shanten.
    if distance[safe].min() <= distance[~safe].min():
        return "no_cost"
    if o.safety[o.choices[action, 2] - 1, threats[0]]:
        return "safe"
    if shanten[action] == distance.min():
        return "progress"
    return "unclear"


def past(row, how):
    o = row[0]
    previous = o.previous.copy()
    if how == "clear":
        previous[1:] = 0
    elif how == "rotate":
        previous[1:] = np.roll(previous[1:], 1, axis=0)
    else:
        raise ValueError(how)
    return (replace(o, previous=previous), *row[1:])


def tendencies(folder):
    """One observation per player per hand, including multiple calls only once."""
    roles = {"WH": Counter(), "rival": Counter()}
    for path in sorted(folder.glob("*-[01].json")):
        match = json.loads(path.read_bytes())["match"]
        candidates = match["ppo"] if "ppo" in match else match["candidate"]
        for hand in match["rounds"]:
            for seat in range(4):
                counts = roles["WH" if seat in candidates else "rival"]
                counts["hands"] += 1
                actions = {
                    move["kind"] for move in hand["actions"] if move["seat"] == seat
                }
                counts["open"] += int(bool(actions & {"chi", "pon", "daiminkan"}))
                counts["riichi"] += int("riichi" in actions)
                counts["dealt_in"] += int(
                    any(w["kind"] == "ron" and w["from"] == seat for w in hand["wins"])
                )
                for win in hand["wins"]:
                    if win["seat"] == seat:
                        counts["win"] += 1
                        counts["base_points"] += win["hand_points"]
    return {role: dict(stats) for role, stats in roles.items()}


def prior_safety(rows):
    # Score observable behavior only. No risk estimates or current hand facts.
    truth, score = [], []
    for o, a, *_ in rows:
        choice = response(o, a)
        if choice not in ("safe", "progress"):
            continue
        history = o.previous[0].sum(0)
        truth.append(choice == "safe")
        # Laplace smoothing covers the first hand and no previous opportunities.
        score.append((float(history[6]) + 1) / (float(history[5]) + 2))
    return {
        "rows": len(truth),
        "safe": sum(truth),
        "auc": round(auc(np.array(truth), np.array(score)), 4)
        if len(set(truth)) == 2
        else None,
    }


def probe(folder, checkpoint):
    rows = samples(folder, True)
    result = {"all_valid": len(rows), "decisions": {}}
    for role, which in (("WH", True), ("rival", False)):
        counts = Counter(
            response(o, a) for o, a, *_, candidate in rows if candidate == which
        )
        counts.pop(None, None)
        result["decisions"][role] = dict(counts)
    if rows[0][0].previous is None:
        raise ValueError("requires opponent history")
    result["prior_safety"] = prior_safety(rows)
    result["prior_safety_rival"] = prior_safety([r for r in rows if not r[-1]])
    rows = [r for r in rows if np.any(r[0].previous[1:])]
    result["with_past"] = len(rows)
    keys = (
        "other.ready_no_riichi",
        "other.wait_unknown",
        "other.held",
        "pair.held",
        "pair.wait",
        "other.immediate_ron_ready_unknown",
        "other.ron_pair",
        "called.any",
        "called.later_offered",
        "other.released",
        "other.win",
        "own.win",
    )
    for how in ("intact", "rotate", "clear"):
        variant = rows if how == "intact" else [past(r, how) for r in rows]
        report = evaluate(checkpoint, variant)["metrics"]
        result[how] = {k: report[k] for k in keys}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--games", type=Path, help="paired arena games used to build this cache"
    )
    args = parser.parse_args()
    output = probe(args.folder, args.model)
    if args.games:
        output["arena"] = tendencies(args.games)
    print(json.dumps(output, indent=2))
