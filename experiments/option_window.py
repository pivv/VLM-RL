"""Only public local transitions and empirical signals cross the planning boundary."""

import csv
import math

from vlm_rl.context import Window

from .astra_selected import DATA


def diagnostics():
    with (DATA / "picks.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] != "diverse_untried":
                continue
            counts = dict(x.split("=") for x in r["counts"].split())
            yield (
                (int(r["seed"]), int(r["batch"])),
                {
                    "never_taken_nearby": [a for a, n in counts.items() if int(n) == 0],
                    "neighbors": int(r["support"]),
                    "relative_entropy": round(
                        float(r["entropy"]) / math.log(len(counts)), 4
                    ),
                    "value_span_5_updates_sampled": round(float(r["v_span"]), 4),
                },
            )


def compact(s):
    state = s["state"]
    return {
        "hand": state["hands"][0],
        "dealer": state["dealer_upcard"],
        "insured": state["insured"],
        "legal_actions": state["legal_actions"],
        "played": s["action"],
        "r": s["reward"],
    }


def local(path, signals):
    trajectory = path["trajectory"]
    w = Window.around(len(trajectory), path["candidate"], before=1, after=1)
    return w, {
        "candidate": w.candidate,
        "trajectory": w.extract(trajectory, compact),
        "clipped_left": w.start > 0,
        "clipped_right": w.stop < len(trajectory),
        "signals": signals,
    }


def local_plans(advisor, paths):
    signals = dict(diagnostics())
    pairs = [local(path, signals[path["seed"], path["batch"]]) for path in paths]
    results = advisor.get("window", [data for _, data in pairs], 8)
    return [
        dict(result, b=w.absolute(result["b"]))
        for (w, _), result in zip(pairs, results, strict=True)
    ]
