"""Compare pre-query signals with observed one-step utility, including a no-API search control."""

import argparse
import csv
import json
from math import log
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from experiments.astra_selected import read_log
from experiments.dalmuti_counterfactual import Continuation, finish, load, replay
from experiments.dalmuti_opportunity import near_ties
from experiments.dalmuti_opportunity_labels import confirm, contrasts, nominated


def index(rows):
    return {(r["deal"], r["turn"]): r for r in rows}


def score(probe, features):
    """All inputs are available without guide responses, discovery ranks or future logs."""
    if probe["choices"] != features["choices"]:
        raise ValueError("different actions")
    probs = np.asarray(probe["probabilities"])
    actions = probe["actions"]
    ranks = np.asarray(probe["ranks"])
    if (
        len(actions) < 2
        or not len(actions) == len(ranks)
        or actions[0] != probs.argmax()
    ):
        raise ValueError("expected the PPO mode and at least one alternative")
    # Paired advantage over the mode in final places. A one-SE discount is
    # a ranking heuristic only. It is not a corrected confidence interval.
    diff = ranks[0] - ranks
    delta = diff.mean(1)
    lower = delta - diff.std(1, ddof=1) / len(diff[0]) ** 0.5
    best = max(range(len(actions)), key=lambda i: (delta[i], probs[actions[i]]))
    underuse = np.array(
        [
            log((available + 2) / (used + 1))
            for available, used in features["opportunities_and_taken"]
        ]
    )
    raw_entropy = float(-sum(p * log(p) for p in probs if p > 0))
    return {
        "search": probe["choices"][actions[best]],
        "state": features["state_radius"],
        "legal_set": features["set_radius"],
        "entropy": raw_entropy / log(len(probs)),
        "raw_entropy": raw_entropy,
        "uncovered": float(sum(p for i, p in enumerate(probs) if i not in actions)),
        "near_ties": len(near_ties(probs)),
        "underuse": float(underuse.max()),
        "spread": float(delta.max() - delta.min()),
        "upside": float(max(lower[1:])),
        "upside_underuse": float(max(lower[1:] * (1 + underuse[actions[1:]]))),
        "finish": features["immediate_finish"],
    }


def search_control(model, root, move, row, offset):
    # Score the search choice on the same independent seeds used in the
    # earlier match audit, never on the eight draws used to choose it.
    for key in ("mode", "astra"):
        if move == row[key]:
            return [t[key] for t in row["trials"]]
    from experiments.dalmuti_prompt import name

    idx = [name(a) for a in root.obs.choices].index(move)
    start = 2**42 + root.deal * 2**26 + root.turn * 2**16 + offset
    paths = [Continuation(root.game, idx, start + j) for j in range(len(row["trials"]))]
    finish(model, paths)
    return [p.rank() for p in paths]


def cache_controls(model, roots, labels, probes, public, path, offset):
    control = index(read_log(path))
    with path.open("a") as f:
        for pos, probe in probes.items():
            if pos not in labels:
                continue
            move = score(probe, public[pos])["search"]
            if pos not in control:
                ranks = search_control(model, roots[pos], move, labels[pos], offset)
                record = {"deal": pos[0], "turn": pos[1], "move": move, "ranks": ranks}
                print(json.dumps(record), file=f, flush=True)
                control[pos] = record
            if control[pos]["move"] != move:
                raise ValueError("different search policy")
    return control


def choose(rows, key, budget):
    picks = {}
    for r in sorted(rows, key=lambda r: -r[key]):
        picks.setdefault(r["deal"], r)
        if len(picks) >= budget:
            break
    return list(picks.values())


def summary(rows):
    if not rows:
        return {"n": 0}

    def mean(key):
        return fmean(r[key] for r in rows)

    def count(key):
        if rows[0]["confirmed"] is None:
            return None
        return sum(r[key] is True for r in rows)

    return {
        "n": len(rows),
        "disagree": sum(r["disagree"] for r in rows),
        "nominated": sum(r["nominated"] for r in rows),
        "confirmed": count("confirmed"),
        "confirmed_over_search": count("confirmed_over_search"),
        "gain": mean("gain"),
        "mode_gain": mean("mode_gain"),
        "search_gain": mean("search_gain"),
        "over_search": mean("gain") - mean("search_gain"),
        "same_as_search": sum(r["search"] == r["astra"] for r in rows),
        "first_delta": mean("first_delta"),
    }


METRICS = (
    "state",
    "legal_set",
    "entropy",
    "raw_entropy",
    "uncovered",
    "near_ties",
    "underuse",
    "spread",
    "upside",
    "upside_underuse",
)


def assemble(model, args, group):
    c = args.out
    feat = json.loads((c / "opportunity-features.json").read_text())
    public = index(feat[group])
    if group == "astra":
        labels = index(read_log(c / "draws-0-16.jsonl"))
    else:
        labels = index(json.loads((c / "selector.json").read_text())["rows"])
    probes = index(read_log(c / f"screen-{group}-8.jsonl"))
    roots = {
        (r.deal, r.turn): r
        for r in replay(model, args.source, autonomous=group == "ppo")
    }
    controls = c / f"search-{group}.jsonl"
    control = cache_controls(
        model, roots, labels, probes, public, controls, 0 if group == "astra" else 2**14
    )
    output = []
    for pos, probe in probes.items():
        row = labels[pos]
        x = score(probe, public[pos])
        diff = contrasts(row)
        if len(control[pos]["ranks"]) != len(diff):
            raise ValueError("unequal comparisons")
        expected = fmean(t["ppo"] for t in row["trials"])
        move = row["astra"]
        exposure = public[pos]["opportunities_and_taken"][probe["choices"].index(move)]
        output.append(
            dict(
                x,
                deal=pos[0],
                turn=pos[1],
                astra=move,
                mode=row["mode"],
                p_astra=row["p_astra"],
                probed=move in [probe["choices"][i] for i in probe["actions"]],
                offered=exposure[0],
                taken=exposure[1],
                disagree=move != row["mode"],
                gain=float(diff[:, 0].mean()),
                mode_gain=float(diff[:, 1].mean()),
                nominated=nominated(row),
                confirmed=None,
                search_gain=expected - fmean(control[pos]["ranks"]),
                first_delta=fmean(
                    (t["astra"] == 1) - (t["ppo"] == 1) for t in row["trials"]
                ),
            )
        )
    if probes.keys() != labels.keys():
        raise ValueError(
            f"partial probes for {group}: {len(probes)}/{len(labels)}, resume after completion"
        )
    if group == "astra":
        validation = read_log(c / "opportunity-validation.jsonl")
        checks = confirm(validation)
        if checks.keys() != {pos for pos, r in labels.items() if nominated(r)}:
            raise ValueError("incomplete validation")
        control = cache_controls(
            model,
            roots,
            index(validation),
            probes,
            public,
            c / "search-validation.jsonl",
            2**12,
        )
        strict = confirm(validation, control)
        for x in output:
            value = checks.get((x["deal"], x["turn"]), {})
            test = strict.get((x["deal"], x["turn"]), {})
            x["confirmed"] = value.get("confirmed", False)
            x["validation_gain"] = value.get("gain")
            x["adjusted_p"] = value.get("adjusted_p")
            x["validation_over_search"] = test.get("over_search")
            x["search_adjusted_p"] = test.get("adjusted_p")
            x["confirmed_over_search"] = test.get("confirmed", False)
    return output


def export(out, group, rows):
    with (out / f"opportunity-{group}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, deal=row["deal"] + 1, turn=row["turn"] + 1))


def compare(rows):
    result = {"all": summary(rows)}
    for size in (9, 18):
        result[str(size)] = {k: summary(choose(rows, k, size)) for k in METRICS}
        active = [r for r in rows if not r["finish"]]
        result[f"no_finish_{size}"] = {
            k: summary(choose(active, k, size)) for k in METRICS
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    results = {}
    for group in ("ppo", "astra"):
        rows = assemble(model, args, group)
        export(args.out, group, rows)
        results[group] = compare(rows)
        print(group, results[group]["all"], flush=True)
    (args.out / "opportunity-summary.json").write_text(json.dumps(results, indent=2))
