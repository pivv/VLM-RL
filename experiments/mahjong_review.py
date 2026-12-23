"""Offline opportunity audit. Only a selected, frozen branch sees the web player."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from math import log, sqrt
from pathlib import Path
from random import Random
from statistics import mean

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match, wall_id
from experiments.mahjong_wait_comparison import finish_rounds
from experiments.mahjong_yao9 import opening
from play.mahjong.model import load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong import yaku_distance as yd


def quote(rows, index):
    """Best follow-up's minimum live tsumo quote if the shape stays fixed.

    Unseen copies measure breadth. No draw probability or future reshaping.
    Count each physical wait only once within a follow-up.
    """
    offers = {}
    for row in rows:
        if row[yd.PARENT] == index + 1 and row[yd.MODE] == yd.TSUMO:
            follow = int(row[yd.FOLLOWUP])
            points = int(row[yd.POINTS]) * 100
            base, copies = offers.get(follow, (points, 0))
            offers[follow] = min(points, base), copies + int(row[yd.UNSEEN])
    return max(offers.values(), default=(0, 0))


def opportunity(kind, points, width, dealer):
    """Coarse, rotation-invariant signature independent of policy and advisor."""
    mangan = 12000 if dealer else 8000
    tier = sum(points >= p for p in (1, mangan, 2 * mangan, 4 * mangan))
    breadth = sum(width >= w for w in (1, 4, 8))
    return f"{kind}.tier{tier}.width{breadth}"


def inspect_offer(t, policy):
    """Return one record per choice set. Abstain on uncheckable calls."""
    o = t.observation
    if len(o.choices) < 2 or o.choices[0].kind != "pass":
        return
    kind = o.choices[1].kind
    abort = kind == "yao9"
    if not abort and kind not in ("chi", "pon"):
        return
    encoded = policy.encode(o)
    if abort:
        options = [0]  # continuing the hand
    else:
        labels = open_yaku.targets(t.board, o, encoded)
        options = [i for i, row in enumerate(labels) if row[1] == 1]
        if not options:
            return
    offers = {i: quote(encoded.outcomes, i) for i in options}
    points, width = max(offers.values())
    if not abort and not points:
        return
    best = [i for i in options if offers[i] == (points, width)]
    scores, _, calls, forecast = policy(
        policy._inputs([encoded]),
        call_predictions=True,
        forecast_predictions=True,
        actor_only=True,
    )
    p = scores[0].softmax(-1)
    index = max(best, key=lambda i: float(p[i]))
    own = float(forecast.features[0, index, hf.POINTS])
    chosen = int(scores[0].argmax())
    # Distinguish a genuine classification error from a structural opportunity.
    # A quoted tsumo and a future policy-dependent win are different events.
    valid = int(torch.isfinite(scores[0]).sum())
    return {
        "key": opportunity(kind, points, width, o.seat == o.dealer),
        "kind": kind,
        "points": points,
        "unseen": width,
        "forecast": own,
        "gap": max(0, points - own),
        "yaku_error": None if abort else 1 - float(calls[0, index, 1].sigmoid()),
        "go_probability": float(p[best].sum()),
        "policy": chosen,
        "declines": chosen not in best,
        "entropy": float(torch.special.entr(p).sum()) / log(max(2, valid)),
    }


def score(row, counts):
    # Hypothesis for ranking within a fixed budget. No estimate of Q or advantage.
    return (
        row["declines"]
        * (1 - row["go_probability"])
        * row["gap"]
        / sqrt(1 + counts.get(row["key"], 0))
    )


def select(rows, counts, budget, seed):
    random = Random(seed)
    indices = list(range(len(rows)))
    random.shuffle(indices)

    def top(key):
        return sorted(indices, key=lambda i: key(rows[i]), reverse=True)[:budget]

    return {
        "random": indices[:budget],
        "entropy": top(lambda r: r["entropy"]),
        "gap": top(lambda r: r["gap"]),
        "rare_declined": [
            i for i in top(lambda r: score(r, counts)) if score(rows[i], counts) > 0
        ],
    }


def replay(folder, checkpoint, policy):
    """Count opportunities once per seat-hand in the first half of normal wall seeds."""
    cfg = json.loads((folder / "config.json").read_text())
    if Path(cfg["candidate"]).resolve() != checkpoint.resolve() or cfg["pairs"] < 2:
        raise ValueError("need a paired normal-deal duel from the candidate policy")
    counts = Counter()
    hands = 0
    cases = []
    for i in range(cfg["pairs"]):
        calibration = i < cfg["pairs"] // 2
        seed = cfg["start"] + i
        for side in (0, 1):
            record = json.loads((folder / f"{seed}-{side}.json").read_text())
            seen = set()

            def inspect(t, move, seen=seen, side=side, calibration=calibration):
                if t.turn % 2 != side:
                    return
                row = inspect_offer(t, policy)
                if row is None:
                    return
                key = move["deal"], t.turn, row["key"]
                if key in seen:
                    return
                seen.add(key)
                if calibration:
                    counts[row["key"]] += 1
                else:
                    cases.append((deepcopy(t), row))

            game = play_match(
                Table((), seed, 169),
                seed,
                side,
                record["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="candidate",
            )
            if json.loads(json.dumps(game, default=int)) != record["match"]:
                raise ValueError("replay mismatch")
            if calibration:
                hands += 2 * len(game["rounds"])
    return counts, hands, cases


def compare(cases, policy, advisor, counts, budget, seed):
    rows = [r for _, r in cases]
    choices = select(rows, counts, budget, seed)
    pending = {}
    for i in sorted(set().union(*choices.values())):
        t, row = cases[i]
        row["score"] = score(row, counts)
        suggestion = advisor(deepcopy(t))
        row.update(advice=suggestion, delta=0)
        if suggestion != row["policy"]:
            pair = deepcopy(t), deepcopy(t)
            assert wall_id(pair[0]) == wall_id(pair[1])
            pair[0].play(row["policy"])
            pair[1].play(suggestion)
            pending[i] = pair
    # The two branches have identical hidden information. One conditional
    # outcome per wall. Only the root action differs, then all seats use PPO.
    finish_rounds(
        policy, [t for pair in pending.values() for t in pair if t.phase == "play"]
    )
    for i, pair in pending.items():
        seat = cases[i][0].turn
        a, b = (t.result["delta"][seat] for t in pair)
        rows[i].update(control=a, guided=b, delta=b - a)
    summary = {}
    for method, ids in choices.items():
        group = [rows[i] for i in ids]
        summary[method] = {
            "calls": len(ids),
            "changed": sum(i in pending for i in ids),
            "better": sum(r["delta"] > 0 for r in group),
            "worse": sum(r["delta"] < 0 for r in group),
            "mean_delta": mean(r["delta"] for r in group) if group else None,
            "ids": ids,
        }
    return {
        "unique_calls": sum("advice" in r for r in rows),
        "methods": summary,
        "rows": rows,
    }


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("duel", type=Path)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--seed", type=int, default=32100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.budget < 1:
        ap.error("positive budget required")
    torch.set_num_threads(1)
    path = Path(json.loads((args.duel / "config.json").read_text())["candidate"])
    policy = load(path)
    counts, hands, cases = replay(args.duel, path, policy)
    print(hands, counts, len(cases), flush=True)
    probe = []
    for seed in range(args.seed, args.seed + 2 * args.budget):
        for kinds in (9, 13):
            t = opening(seed, kinds)
            row = inspect_offer(t, policy)
            probe.append((t, row | {"kinds": kinds, "seed": seed}))
    models = load_models()

    def web(t):
        t.models = models
        return t.suggest()

    report = {"checkpoint": str(path), "normal_seat_hands": hands, "counts": counts}
    for name, data in [("normal", cases), ("constructed", probe)]:
        report[name] = compare(data, policy, web, counts, args.budget, args.seed)
        print(name, report[name]["methods"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
