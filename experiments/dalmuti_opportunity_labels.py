"""Audit beneficial disagreement, using held-out continuations on the same hidden deals."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import torch

from experiments.astra_selected import read_log
from experiments.dalmuti_counterfactual import evaluate, load, predict, replay


def contrasts(row):
    return np.array(
        [[t[k] - t["astra"] for k in ("ppo", "mode")] for t in row["trials"]]
    )


def nominated(row):
    """Discovery rule only, not a calibrated significance claim."""
    if row["astra"] == row["mode"]:
        return False
    delta = contrasts(row)
    if delta[:, 0].mean() < 0.5:
        return False
    ids = np.random.default_rng(831).integers(len(delta), size=(3000, len(delta)))
    return bool((np.quantile(delta[ids].mean(1), 0.025, axis=0) > 0).all())


def sign_pvalue(diffs):
    """One-sided P(more wins than losses), ignoring ties."""
    n = int(np.count_nonzero(diffs))
    wins = int(np.count_nonzero(diffs > 0))
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def confirm(rows, search=None):
    """Intersection test against all controls, then Holm over all nominated roots."""
    pvals = []
    for r in rows:
        columns = list(contrasts(r).T)
        if search is not None:
            ranks = search[r["deal"], r["turn"]]["ranks"]
            if len(ranks) != len(r["trials"]):
                raise ValueError("expected paired search ranks")
            columns.append(np.array(ranks) - [t["astra"] for t in r["trials"]])
        pvals.append(max(sign_pvalue(x) for x in columns))
    adj = 0.0
    results = {}
    for j, i in enumerate(sorted(range(len(rows)), key=pvals.__getitem__)):
        r = rows[i]
        adj = max(adj, min(1.0, pvals[i] * (len(rows) - j)))
        avg, vs_mode = contrasts(r).mean(0)
        extra = None
        if search is not None:
            extra = float(
                np.mean(search[r["deal"], r["turn"]]["ranks"])
                - np.mean([t["astra"] for t in r["trials"]])
            )
        results[r["deal"], r["turn"]] = {
            "gain": float(avg),
            "vs_mode": float(vs_mode),
            "adjusted_p": adj,
            "over_search": extra,
            "confirmed": bool(
                adj <= 0.05
                and avg >= 0.5
                and vs_mode > 0
                and (extra is None or extra >= 0.5)
            ),
        }
    return results


def run(args):
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    roots = replay(model, args.source)
    data = read_log(args.out / "draws-0-16.jsonl")
    selected = [r for r, rec in zip(roots, data, strict=True) if nominated(rec)]
    path = args.out / "opportunity-validation.jsonl"
    stored = read_log(path)
    preds = predict(model, [r.obs for r in selected])
    with path.open("a") as f:
        for i, (root, pred) in enumerate(zip(selected, preds, strict=True)):
            if i < len(stored):
                if (stored[i]["deal"], stored[i]["turn"]) != (root.deal, root.turn):
                    raise ValueError("mismatched validation data")
                continue
            row = evaluate(model, root, pred, 64, offset=2**12)
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            print(
                i + 1,
                len(selected),
                root.deal + 1,
                root.turn + 1,
                contrasts(row).mean(0),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
