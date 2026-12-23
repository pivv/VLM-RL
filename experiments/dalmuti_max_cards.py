"""Pair a frozen self-play league with the same league using one largest-set seat."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import Sampler, load, load_league
from experiments.dalmuti_match import matches
from vlm_rl.envs.dalmuti import JESTER

SIZES = (4, 5, 6)


def observe(counts, obs, action):
    """Separate seeing a large table (including forced passes) from legal choices."""
    if action.kind not in ("play", "pass"):
        return
    count = len(action.cards)
    largest = max(len(a.cards) for a in obs.choices)
    if obs.table:
        for k in SIZES:
            if len(obs.table) >= k:
                counts[f"faced_{k}"] += 1
                counts[f"can_reply_{k}"] += int(largest >= k)
                counts[f"replied_{k}"] += int(count >= k)
        return
    counts["leads"] += 1
    for k in SIZES:
        if largest >= k:
            counts[f"can_lead_{k}"] += 1
            counts[f"led_{k}"] += int(count >= k)
    if largest >= 6 and JESTER not in obs.hand:
        counts["big_no_joker"] += 1
        counts["played_max_no_joker"] += int(count == largest)
    if obs.hand.count(12) == 6 and JESTER not in obs.hand:
        counts["six_twelves"] += 1
        counts["played_six_twelves"] += int(action.cards == (12,) * 6)


@torch.inference_mode()
def measure(model, pool, deals):
    sampler = Sampler(model, "policy", [seed for seed, _, _ in deals])
    rows = [Counter() for _ in deals]

    def forced(i, obs):
        observe(rows[i], obs, obs.choices[0])

    def decide(indices, states):
        choices = sampler(indices, states)
        for i, obs, a in zip(indices, states, choices, strict=True):
            observe(rows[i], obs, obs.choices[a])
        return choices

    tables = matches(
        None,
        pool,
        deals,
        1,
        decide=decide,
        on_forced=forced,
        sample_opponent_slots=True,
    )
    for row, table in zip(rows, tables, strict=True):
        row["place"] = table.places[1]
        row["first"] = int(row["place"] == 1)
        for k in SIZES:
            row[f"faced_deals_{k}"] = int(row[f"faced_{k}"] > 0)
            row[f"lead_deals_{k}"] = int(row[f"can_lead_{k}"] > 0)
            row[f"reply_deals_{k}"] = int(row[f"can_reply_{k}"] > 0)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replica", type=int, choices=(1, 2, 3))
    p.add_argument("--source", type=Path, default=Path("runs/dalmuti-epsilon"))
    p.add_argument("--out", type=Path, default=Path("runs/dalmuti-max-cards/probe"))
    p.add_argument("--step", type=int, default=600)
    p.add_argument("--deals", type=int, default=900)
    p.add_argument("--batch", type=int, default=100)
    args = p.parse_args()
    if args.deals <= 0 or args.batch <= 0:
        p.error("counts must be positive")
    torch.set_num_threads(1)
    path = args.source / f"epsilon-{args.replica}" / f"update-{args.step:08d}.pt"
    model, pool = load(path), load_league(path)
    if pool.max_cards_opponent:
        raise ValueError("use the ordinary training league as the starting point")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"pairs-{args.replica}.json"
    results = []
    start = 2**53 + 2**24 * args.replica
    for offset in range(0, args.deals, args.batch):
        deals = [
            (start + j, 4 + j % 5, (j // 5) % (4 + j % 5))
            for j in range(offset, min(offset + args.batch, args.deals))
        ]
        pool.max_cards_opponent = False
        regular = measure(model, pool, deals)
        pool.max_cards_opponent = True
        mixed = measure(model, pool, deals)
        results.extend(
            {"deal": d, "regular": a, "mixed": b}
            for d, a, b in zip(deals, regular, mixed, strict=True)
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"checkpoint": str(path), "pairs": results}))
        tmp.replace(dest)
        print(args.replica, len(results), flush=True)


if __name__ == "__main__":
    main()
