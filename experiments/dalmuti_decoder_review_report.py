"""Aggregate a completed offline screen and export public planning requests only."""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from experiments.dalmuti_decoder_review import MATCH_GROUPS
from experiments.dalmuti_prompt import body


def read(folder):
    def records(file):
        return list(map(json.loads, (folder / file).read_text().splitlines()))

    rows = records("branches.jsonl")
    if len(rows) != sum(
        bool(r["groups"])
        for r in json.loads((folder / "screen.json").read_text())["rows"]
    ):
        raise ValueError("incomplete branch audit")
    for row, remixed in zip(rows, records("remixed.jsonl"), strict=True):
        if (row["deal"], row["turn"]) != (remixed["deal"], remixed["turn"]):
            raise ValueError("inconsistent branches")
        row["remixed"] = remixed
    controls = records("matched.jsonl")
    expected = sum(len(set(r["groups"]) & set(MATCH_GROUPS)) for r in rows)
    if len(controls) != expected:
        raise ValueError("incomplete matched controls")
    return [dict(row, replica=folder.name) for row in rows + controls]


def stats(rows):
    return {
        "n": len(rows),
        "leads": sum(not r["table"] for r in rows),
        "legal": fmean(len(r["actions"]) for r in rows),
        "fixed_gain": fmean(r["gain"] for r in rows),
        "fixed_hits": sum(r["gain"] >= 0.5 for r in rows),
        "remixed_gain": fmean(r["remixed"]["gain"] for r in rows),
        "remixed_hits": sum(r["remixed"]["gain"] >= 0.5 for r in rows),
        "both_hits": sum(min(r["gain"], r["remixed"]["gain"]) >= 0.5 for r in rows),
    }


def worth_reviewing(row):
    # Exploratory guardrails for the queue, not hypothesis tests. The teacher
    # may use any legal move. Never tell it the result of this search.
    def stable(test):
        gaps = [a - b for a, b in test["ranks"]]
        return (
            len(gaps) > 1
            and test["gain"] >= 0.5
            and fmean(gaps) > 1.96 * stdev(gaps) / sqrt(len(gaps))
        )

    return (
        "view" in row
        and set(row["groups"]) != {"random"}
        and row["best"] != row["played"]
        and row["p"][row["best"]] < max(row["p"])
        and row["remixed"]["layouts"] >= 8
        and stable(row)
        and stable(row["remixed"])
        and all(
            c["layouts"] >= 8
            and stable(c)
            and c["probs"][row["best"]] < max(c["probs"])
            for c in row.get("checks", {}).values()
        )
    )


def shortlist(rows, budget):
    chosen, seen = [], set()

    # Keep a single public window per deal and prioritize a move actually lost.
    def key(r):
        lost = any(a["index"] == r["best"] for a in r["lost"])
        return lost, min(r["gain"], r["remixed"]["gain"])

    for r in sorted(filter(worth_reviewing, rows), key=key, reverse=True):
        deal = r["replica"], r["deal"]
        if deal not in seen and len(chosen) < budget:
            chosen.append(r)
            seen.add(deal)
    return chosen


def report(root, budget):
    rows = [r for i in range(1, 4) for r in read(root / str(i))]
    groups = {g for r in rows for g in r["groups"]}
    results = {g: stats([r for r in rows if g in r["groups"]]) for g in sorted(groups)}
    queue = shortlist(rows, budget)
    # One public request per item. Keep the simulator's analysis in a separate file.
    requests = [body("window", [r["view"]]) for r in queue]
    local = [{k: v for k, v in r.items() if k != "view"} for r in queue]
    for file, data in (("summary", results), ("audit", local), ("queue", requests)):
        (root / f"{file}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        )
    print("eligible", sum(worth_reviewing(r) for r in rows), "queued", len(requests))
    return queue


def render(path, rows):
    template = Path(__file__).parents[1] / "scripts/dalmuti_review.html"
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    path.write_text(template.read_text().replace("REVIEW_DATA", data))


def include_checks(root, queue, steps):
    """Compare locked first moves. Later results cannot enter planning payloads."""
    for step in steps:
        checks = json.loads((root / f"refresh-{step:08d}.json").read_text())
        for row, check in zip(queue, checks, strict=True):
            if any(check[k] != row[k] for k in ("replica", "deal", "turn")) or (
                check["alternative"] != row["actions"][row["best"]]
            ):
                raise ValueError("the refresh refers to a different queue")
            row.setdefault("checks", {})[step * 10] = check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--additional", type=Path, nargs="*", default=[])
    parser.add_argument("--html", type=Path)
    parser.add_argument("--checks", type=int, nargs="+", default=[])
    parser.add_argument("--priority", type=Path)
    args = parser.parse_args()
    queue = []
    for root in [args.root, *args.additional]:
        batch = report(root, args.budget)
        include_checks(root, batch, args.checks)
        queue.extend(batch)
    if args.priority:
        if not args.checks:
            parser.error("--priority requires --checks")
        last = max(args.checks) * 10
        for r in queue:
            r["priority"] = worth_reviewing(r)
        queue.sort(
            key=lambda r: (r["priority"], r["checks"][last]["gain"]), reverse=True
        )
        requests = [body("window", [r["view"]]) for r in queue if r["priority"]]
        args.priority.write_text(json.dumps(requests, indent=2, ensure_ascii=False))
        print("priority", len(requests))
    if args.html:
        render(args.html, queue)
