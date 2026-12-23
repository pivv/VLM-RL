"""Attribute placement differences and audit selection separately from the guide."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch

from experiments.astra_cost import cost
from experiments.astra_selected import read_log
from experiments.dalmuti_audit import MAX_CHANGE, TARGET, WINDOWS
from experiments.dalmuti_counterfactual import evaluate, load, predict, replay
from experiments.dalmuti_counterfactual_selector import windows
from experiments.dalmuti_prompt import name
from vlm_rl.intervention import Trigger


def gain(trials, control="ppo"):
    """Positive means Astra moved up in the final standings."""
    return fmean(t[control] - t["astra"] for t in trials)


def positions(rows):
    return {(r["deal"], r["turn"]) for r in rows}


def summarize(rows):
    if not rows:
        return {"count": 0}
    # Draw deals, not individual states or suffixes, to retain within-deal dependence.
    by_deal = defaultdict(list)
    for row in rows:
        by_deal[row["deal"]].append(gain(row["trials"]))
    totals = np.array([(sum(v), len(v)) for v in by_deal.values()])
    ids = np.random.default_rng(732).integers(len(totals), size=(5000, len(totals)))
    sums, counts = totals[ids].sum(axis=1).T
    trials = [t for r in rows for t in r["trials"]]
    return {
        "count": len(rows),
        "deals": len(by_deal),
        "gain": gain(trials),
        "gain_ci": np.quantile(sums / counts, [0.025, 0.975]).tolist()
        if len(by_deal) > 1
        else None,
        "vs_mode": gain(trials, "mode"),
        "first_delta": fmean((t["astra"] == 1) - (t["ppo"] == 1) for t in trials),
        "up_half": sum(gain(row["trials"]) >= 0.5 for row in rows),
        "down_half": sum(gain(row["trials"]) <= -0.5 for row in rows),
    }


def qualifies(values):
    """Only a window anchored at the evaluated decision counts."""
    steps = [SimpleNamespace(value=v) for v in values]
    original = SimpleNamespace(rollout=SimpleNamespace(steps=steps))
    trigger = Trigger(TARGET, MAX_CHANGE, WINDOWS)
    return any(s.b == 0 for s in trigger.candidates([original]))


def detection(rows):
    # A single lucky/unlucky PPO control must not define both the label and the
    # selector input. Label with one half, test the trigger using the opposite half.
    part = defaultdict(list)
    for r in rows:
        trials = r["trials"]
        for x in (0, 1):
            control = trials[x::2]
            other = trials[1 - x :: 2]
            high = gain(other) >= 0.5
            for t in control:
                values = t["values"]
                hit = qualifies(values)
                # Exploratory check motivated by a plateau following a missed
                # revolution. This threshold was not fixed before seeing the deal.
                drop = len(values) > 1 and values[0] - values[1] >= 0.1
                part["all"].append(hit)
                part["drop_all"].append(drop)
                if high:
                    part["high"].append(hit)
                    part["drop_high"].append(drop)
                    part["either_high"].append(hit or drop)
                    if len(values) > min(WINDOWS):
                        part["high_with_window"].append(hit)
                    if r["astra"] != r["mode"]:
                        part["high_disagreements"].append(hit)
                else:
                    part["others"].append(hit)
                    part["drop_others"].append(drop)
                    part["either_others"].append(hit or drop)
    return {k: {"hits": sum(x), "n": len(x), "rate": fmean(x)} for k, x in part.items()}


def classify(root):
    obs = root.obs
    action = obs.choices[root.action]
    if action.kind != "play":
        return action.kind
    size = len(action.cards)
    return ("respond" if obs.table else "lead") + ("_3+" if size >= 3 else f"_{size}")


def retrospective(rows, roots, predictions, budget):
    pairs, candidates = windows(roots, predictions, budget)
    starts = {(s.episode, s.b) for s in candidates}
    selected = {(s.episode, s.b) for s, _ in pairs}
    random = {(s.episode, s.b) for _, s in pairs}
    groups = defaultdict(list)
    for root, r in zip(roots, rows, strict=True):
        if (root.deal, root.turn, name(root.obs.choices[root.action])) != (
            r["deal"],
            r["turn"],
            r["astra"],
        ):
            raise ValueError("action log mismatch")
        r["category"] = classify(root)
        pos = (root.deal, root.turn)
        r["candidate"] = pos in starts
        r["selected"] = pos in selected
        groups["all"].append(r)
        groups[r["category"]].append(r)
        obs = root.obs
        if r["category"].startswith("lead_"):
            groups["lead"].append(r)
            # Exploratory opportunity visible before knowing Astra's decision.
            if any(
                a.cards[0] in (10, 11, 12) and len(a.cards) >= 2 for a in obs.choices
            ):
                groups["lead_weak_available"].append(r)
                if not any(a.cards == obs.hand for a in obs.choices):
                    groups["lead_weak_no_finish"].append(r)
        elif obs.table:
            groups["respond_or_pass"].append(r)
        if r["astra"] != r["mode"]:
            groups["disagreements"].append(r)
            groups["different_" + r["category"]].append(r)
        if r["p_astra"] < 0.1:
            groups["unlikely"].append(r)
        if r["category"].endswith("_3+"):
            groups["three_or_more"].append(r)
            rank = root.obs.choices[root.action].cards[0]
            groups["three_weak" if rank >= 10 else "three_strong"].append(r)
        if " J" in r["astra"] and r["astra"].startswith("play "):
            groups["jester"].append(r)
        if pos in starts:
            groups["candidate"].append(r)
        if pos in selected:
            groups["selected"].append(r)
        if pos in random:
            groups["matched_random"].append(r)
    return {k: summarize(v) for k, v in groups.items()}


def extremes(rows, count):
    """Preselect the largest gains and losses on distinct deals for new seeds."""
    choices = []
    seen = set()
    for sign in (1, -1):
        accepted = 0
        for j in sorted(
            range(len(rows)), key=lambda i: -sign * gain(rows[i]["trials"])
        ):
            r = rows[j]
            if r["deal"] in seen or r["mode"] == r["astra"]:
                continue
            if sign * gain(r["trials"]) <= 0 or accepted >= count:
                break
            choices.append(j)
            seen.add(r["deal"])
            accepted += 1
    return choices


def confirm(model, roots, rows, predictions, draws):
    checks = []
    for j in extremes(rows, 4):
        r = evaluate(model, roots[j], predictions[j], draws, offset=2**15)
        r.update(
            discovery_gain=gain(rows[j]["trials"]),
            gain=gain(r["trials"]),
            vs_mode=gain(r["trials"], "mode"),
        )
        checks.append(r)
        print(
            r["deal"] + 1,
            r["turn"] + 1,
            r["astra"],
            r["mode"],
            r["discovery_gain"],
            r["gain"],
            flush=True,
        )
    return checks


def selector_report(data):
    rows = data["rows"]
    by_key = {(r["deal"], r["turn"]): r for r in rows}
    results = {}
    for label, keys in data["groups"].items():
        selected = [by_key[tuple(k)] for k in keys]
        results[label] = summarize(selected)
    for label in ("plateau", "bundle"):
        diff = []
        for a, b in zip(
            data["groups"][label], data["groups"][label + "_random"], strict=True
        ):
            if a[0] != b[0]:
                raise ValueError("expected matched deals")
            diff.append(
                gain(by_key[tuple(a)]["trials"]) - gain(by_key[tuple(b)]["trials"])
            )
        if diff:
            means = np.random.default_rng(732).choice(diff, (5000, len(diff))).mean(1)
            results[label]["minus_random"] = fmean(diff)
            results[label]["minus_random_ci"] = np.quantile(
                means, [0.025, 0.975]
            ).tolist()
    return results


def confirm_controls(model, source, rows, draws):
    roots = {(r.deal, r.turn): r for r in replay(model, source, autonomous=True)}
    checks = []
    for row in rows:
        if abs(gain(row["trials"])) < 0.5:
            continue
        r = roots[row["deal"], row["turn"]]
        a = [name(x) for x in r.obs.choices].index(row["astra"])
        x = evaluate(
            model,
            replace(r, action=a),
            next(predict(model, [r.obs])),
            draws,
            offset=2**15 + 8192,
        )
        x.update(
            gain=gain(x["trials"]),
            vs_mode=gain(x["trials"], "mode"),
            initial=gain(row["trials"]),
            hand=r.obs.hand,
            table=r.obs.table,
        )
        checks.append(x)
    return checks


def export(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "판",
                "결정",
                "Astra",
                "PPO 최빈 수",
                "PPO의 Astra 수 확률",
                "정규화 가치",
                "Astra 평균 순위",
                "PPO 평균 순위",
                "순위 개선",
                "최빈 수 대비 개선",
                "분류",
                "해당 경로 정체 후보",
                "해당 경로 예산 내 선정",
            ]
        )
        for r in rows:
            ts = r["trials"]
            w.writerow(
                [
                    r["deal"] + 1,
                    r["turn"] + 1,
                    r["astra"],
                    r["mode"],
                    r["p_astra"],
                    r["value"],
                    fmean(t["astra"] for t in ts),
                    fmean(t["ppo"] for t in ts),
                    gain(ts),
                    gain(ts, "mode"),
                    r.get("category", ",".join(r.get("groups", []))),
                    r.get("candidate"),
                    r.get("selected"),
                ]
            )


def run(args):
    torch.set_num_threads(1)
    rows = read_log(args.out / f"draws-0-{args.draws}.jsonl")
    if (
        not rows
        or len(positions(rows)) != len(rows)
        or any(len(r["trials"]) != args.draws for r in rows)
    ):
        raise ValueError("invalid draws")
    model = load(args.checkpoint)
    roots = replay(model, args.source)
    preds = list(predict(model, [r.obs for r in roots]))
    stats = retrospective(rows, roots, preds, args.budget)
    export(args.out / "decisions.csv", rows)
    print("groups", stats, flush=True)
    report = {"groups": stats, "detection": detection(rows)}
    (args.out / "audit.json").write_text(json.dumps(report, indent=2))
    if args.confirm:
        result = confirm(model, roots, rows, preds, args.confirm)
        (args.out / "confirmation.json").write_text(json.dumps(result))
    if (args.out / "selector.json").exists():
        data = json.loads((args.out / "selector.json").read_text())
        report["autonomous"] = selector_report(data)
        report["api"] = cost(read_log(args.out / "selector-api.jsonl"))
        export(args.out / "selector.csv", data["rows"])
        (args.out / "audit.json").write_text(json.dumps(report, indent=2))
        if args.confirm:
            checked = confirm_controls(model, args.source, data["rows"], args.confirm)
            (args.out / "selector-confirmation.json").write_text(json.dumps(checked))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--budget", type=int, default=9)
    p.add_argument("--confirm", type=int, default=0)
    args = p.parse_args()
    if args.draws < 2 or args.draws % 2 or not 0 <= args.confirm <= 8192:
        p.error("need even discovery draws and valid confirmation draws")
    run(args)
