"""Evaluate immutable WT snapshots against WH without touching either trainer."""

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path
from time import sleep

from experiments.mahjong_lmn_watch import locked

PREFIX = "runs/mj-ppo-public_players_forecast_critic-v3-w"
WT = Path(PREFIX + "128-WT")
WH = Path(PREFIX + "96-WH/step-0388.pt")
OUT = Path("runs/mj-wt-vs-wh")
# Five curriculum boundaries, three transfer probes and the final checkpoint.
MATCHES = (96, 192, 288, 416, 544, 672, 800, 928, 1024)


def available(folder):
    # Ignore partial writes. Checkpoints are published with atomic rename.
    metrics = folder / "metrics.jsonl"
    n = 0
    ready = {}
    if metrics.exists():
        with metrics.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["kind"] != "self_play":
                    continue
                n += row["matches"]
                if n in MATCHES and n not in ready:
                    path = folder / f"step-{row['iteration']:04d}.pt"
                    if path.is_file():
                        ready[n] = path
    return ready


def duel(weights, ref, folder, *, seed, pairs):
    cmd = [
        sys.executable,
        "-m",
        "experiments.mahjong_duel",
        str(weights),
        str(ref),
        "--start",
        str(seed),
        "--pairs",
        str(pairs),
        "--workers",
        "1",
        "--out",
        str(folder),
        "--resume",
    ]
    with folder.with_suffix(".log").open("a") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    data = json.loads((folder / "summary.json").read_text())
    lo, hi = data["pair_bootstrap_95"]["rank_diff"]
    return {
        "checkpoint": str(weights),
        "hanchan": 2 * pairs,
        "WT": data["candidate"],
        "WH": data["reference"],
        "rank_delta": data["candidate"]["avg_rank"] - data["reference"]["avg_rank"],
        "paired_95": [lo, hi],
    }


def jobs(ready, report):
    for n, weights in sorted(ready.items()):
        if n != MATCHES[-1]:
            key = f"probe-{n:04d}"
            if key not in report:
                yield key, weights, 1_000_620_000, 10
            if report[key]["rank_delta"] >= 0:
                continue
        # Each confirmation uses new wall seeds. Always test the final model.
        key = f"full-{n:04d}"
        if key not in report:
            yield key, weights, 1_000_630_000 + n * 100, 50


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    if not WH.is_file():
        raise FileNotFoundError(WH)
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    with (OUT / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = json.loads(path.read_text()) if path.exists() else {}
        while True:
            running = locked(WT.with_suffix(".log"))
            ready = available(WT)
            for key, weights, seed, pairs in jobs(ready, report):
                print(key, weights, flush=True)
                report[key] = duel(weights, WH, OUT / key, seed=seed, pairs=pairs)
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(report, indent=2) + "\n")
                temp.replace(path)
                print(
                    key, report[key]["rank_delta"], report[key]["paired_95"], flush=True
                )
            if not args.watch or MATCHES[-1] in ready:
                return
            if not running:
                raise SystemExit("WT trainer stopped before the last checkpoint")
            sleep(60)


if __name__ == "__main__":
    main()
