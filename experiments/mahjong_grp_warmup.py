"""Compare rank-only reward proxies on held-out normal self-play boundaries."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.mahjong_grp import (
    BONUS,
    ORDERS,
    SELF_GRP,
    SelfGRP,
    examples,
    fit,
    placement,
    proxy,
)
from experiments.mahjong_recipe import S_UTILITY


def compare(games, held, epochs=20, seed=1223):
    if held < 1 or len(games) <= held or len({g["seed"] for g in games}) != len(games):
        raise ValueError("need disjoint complete matches with distinct wall seeds")
    boards, order, _, _, weight = examples(games[-held:])
    target = torch.tensor(BONUS).float()[torch.tensor(ORDERS)[order] - 1]
    current, advance = proxy(boards)
    estimates = {
        "zero": torch.zeros_like(target),
        "current": current,
        "progress": advance,
    }
    for n in sorted(
        {n for n in (8, 32, 128, len(games) - held) if n <= len(games) - held}
    ):
        torch.manual_seed(seed)
        x, y, change, walls, w = examples(games[:n])
        model = fit(x, y, change, w, torch.zeros_like(walls, dtype=torch.bool), epochs)
        estimates[f"grp_{n}"] = placement(model, boards)
    out = {
        "normal_matches": len(games),
        "held_matches": held,
        "epochs": epochs,
        "seed": seed,
    }
    for key, mask in {
        "all": torch.ones_like(order, dtype=torch.bool),
        "east": boards[:, 1] < 4,
        "south_or_later": boards[:, 1] >= 4,
    }.items():
        if not mask.any():
            continue
        w = weight[mask].double()
        out[key] = {"boards": int(mask.sum()), "rmse": {}}
        for name, v in estimates.items():
            loss = (v[mask] - target[mask]).square().mean(-1)
            out[key]["rmse"][name] = float(((loss * w).sum() / w.sum()).sqrt())
    return out


def replay_s(log, matches):
    """Replay completed batches chronologically, without modifying training files."""
    iterations = []
    events = Counter()
    checks = []
    with TemporaryDirectory() as tmp, log.open() as stream:
        online = SelfGRP(Path(tmp), SELF_GRP, utility=S_UTILITY)
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["kind"] != "self_play" or row["start"] != "normal":
                continue
            online.observe(row)
            iterations.append(row["iteration"])
            events.update(
                {
                    k: v
                    for k, v in row.items()
                    if k
                    in (
                        "matches",
                        "rounds",
                        "seat_rounds",
                        "wins",
                        "dealt_in",
                        "ppo_steps",
                    )
                    or k.startswith(
                        (
                            "offers.",
                            "actions.",
                            "calls.",
                            "call_offers.",
                            "branch_kind.",
                            "settled.",
                        )
                    )
                    or (k.startswith("forecast.opponent.") and k.endswith(".hits"))
                }
            )
            result = online.refresh(row["iteration"] + 1)
            if result:
                checks.append(result)
            if online.state["seen"] >= matches:
                break
        if online.state["seen"] != matches:
            raise ValueError(
                "need complete batches with the requested normal match count"
            )
    return {
        "source": str(log),
        "utility": S_UTILITY,
        "settings": SELF_GRP,
        "iterations": iterations,
        "events": events,
        "grp_checks": checks,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--matches", type=int, default=504)
    ap.add_argument("--held", type=int, default=96)
    ap.add_argument(
        "--replay-s",
        action="store_true",
        help="test S adoption decisions on earlier normal matches",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.replay_s:
        print(json.dumps(replay_s(args.log, args.matches), indent=2, allow_nan=False))
        raise SystemExit
    games = []
    with args.log.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            if r.get("kind") == "self_play" and r.get("start") == "normal":
                games.extend(r["grp"])
            if len(games) >= args.matches:
                break
    if len(games) < args.matches:
        ap.error("not enough normal matches")
    print(
        json.dumps(compare(games[: args.matches], args.held), indent=2, allow_nan=False)
    )
