"""Measure sampled plays in the same frozen league as the 6,000-deal comparison."""

import json
from collections import Counter
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load_league
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from experiments.dalmuti_token_probe import (
    ARCHIVE,
    MODELS,
    REFERENCE,
    FixedActor,
    calibration,
    checkpoint,
    mean_features,
)
from vlm_rl.envs.dalmuti import JESTER, plays

OUT = Path("runs/dalmuti-preferences")


@torch.inference_mode()
def replay(replica, shard, dest=OUT, *, fixed=False):
    torch.set_num_threads(1)
    reference = json.loads((REFERENCE / "summary.json").read_text())
    source = Path("runs/dalmuti-token-probe") if fixed else REFERENCE
    rows = json.loads((source / f"eval-{replica}-{shard}.json").read_text())
    deals = [(r["seed"], r["players"], r["start"] - 1) for r in rows]
    league = load_league(reference["league"])
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    models = {name: checkpoint(name, replica) for name in MODELS}
    if fixed:
        fit = calibration(ARCHIVE)
        models = {
            name: FixedActor(m, mean_features(m, fit)) for name, m in models.items()
        }
    moves = {name: [] for name in models}

    def log(name, observations, indices):
        # Single legal actions are advanced automatically in matches().
        for obs, i in zip(observations, indices, strict=True):
            a = obs.choices[i]
            if a.kind in ("play", "pass"):
                if len(obs.choices) < 2 or obs.choices != plays(obs.hand, obs.table):
                    raise ValueError("unexpected move list")
                moves[name].append((obs.hand, obs.table, a.cards))

    results = play_deals(models, league, deals, 50, on_moves=log)
    for name, result in results.items():
        for row, (score, _) in zip(rows, result["outcomes"], strict=True):
            place = row["players"] - round(score * (row["players"] - 1))
            if row["arms"][name + "_fixed" if fixed else name]["place"] != place:
                raise ValueError(f"replay mismatch for {name}, seed {row['seed']}")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"moves-{replica}-{shard}.json").write_text(json.dumps(moves))
    print(replica, shard, {k: len(v) for k, v in moves.items()})


def indicators(hand, table, cards):
    """Yield (opportunity, outcome). A joker-only lead has no numeric rank."""
    hand, table, cards = tuple(hand), tuple(table), tuple(cards)
    choices = [a.cards for a in plays(hand, table) if a.kind == "play"]
    phase = "response" if table else "lead"
    normal = {c[0] for c in choices if c[0] != JESTER}
    rank = cards[0] if cards else None
    size = len(cards)
    wild = JESTER in cards
    if table:
        yield "response.pass", not cards
    if len(normal) >= 2:
        yield f"{phase}.highest", rank == max(normal)
        if 12 in normal:
            yield f"{phase}.twelve", rank == 12
        if {10, 11} <= normal and 12 not in normal:
            yield f"{phase}.ten_over_eleven", rank == 10
            yield f"{phase}.eleven_over_ten", rank == 11
    if any(JESTER in c for c in choices):
        yield f"{phase}.joker", wild
        if table:
            if all(JESTER in c for c in choices):
                yield "response.joker_or_pass", wild
            else:
                yield "response.natural_alternative", wild
        else:
            yield "lead.joker_alone", rank == JESTER
    if not table:
        largest = max(map(len, choices))
        if largest >= 2:
            yield "lead.largest", size == largest
            if JESTER not in hand:
                yield "lead.largest_no_joker", size == largest
        if JESTER not in hand and 12 in hand and hand.count(12) < largest:
            yield "lead.small_twelve", rank == 12
            yield "lead.larger_over_twelve", size == largest
        # The game allows going out immediately in these unforced positions.
        if largest == len(hand):
            yield "lead.finish_if_possible", size == largest
        if hand.count(12) == 5 and hand.count(JESTER) == 1:
            yield "lead.five_twelves_and_joker", rank == 12 and size == 6
    if rank not in normal:
        return
    same = [c for c in choices if c[0] == rank]
    variants = [c for c in same if len(c) == size]
    if any(JESTER in c for c in variants) and any(JESTER not in c for c in variants):
        yield "any.optional_joker", wild
        yield f"{phase}.optional_joker", wild
    if not table:
        cap = max(map(len, same))
        if cap >= 2:
            yield "lead.max_for_rank", size == cap
            if cap >= 6:
                yield "lead.big_max", size == cap
                yield "lead.big_four_five", size in (4, 5)
                if JESTER not in hand:
                    yield "lead.big_max_no_joker", size == cap
                    yield "lead.big_four_five_no_joker", size in (4, 5)
        if JESTER in hand:
            yield "lead.extend_with_joker", size > hand.count(rank)
            if hand.count(JESTER) == 1:
                copies = hand.count(rank)
                bucket = str(copies) if copies < 5 else "5plus"
                yield f"lead.one_joker_copies_{bucket}", wild
                if copies <= 3:
                    yield "lead.one_joker_copies_1_to_3", wild


def aggregate(moves):
    total = Counter()
    hits = Counter()
    sizes = {}
    for hand, table, cards in moves:
        for key, flag in indicators(hand, table, cards):
            total[key] += 1
            hits[key] += int(flag)
        if not table and cards[0] != JESTER:
            cap = hand.count(cards[0]) + hand.count(JESTER)
            sizes.setdefault(cap, Counter())[len(cards)] += 1
    return {
        "decisions": len(moves),
        "rates": {
            k: {"hits": hits[k], "n": n, "rate": hits[k] / n}
            for k, n in sorted(total.items())
        },
        "size_by_max_for_selected_rank": dict(sorted(sizes.items())),
    }


def summarize(dest=OUT):
    records = {name: [] for name in MODELS}
    summary = {"by_seed": {}}
    for replica in (1, 2, 3):
        parts = [
            json.loads((dest / f"moves-{replica}-{j}.json").read_text())
            for j in range(3)
        ]
        per = {}
        for name in MODELS:
            moves = [row for part in parts for row in part[name]]
            per[name] = aggregate(moves)
            records[name].extend(moves)
        summary["by_seed"][200 + replica] = per
    summary["all"] = {name: aggregate(moves) for name, moves in records.items()}
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="recreate all nine shards before aggregation",
    )
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="use cached mean features for every decision",
    )
    args = parser.parse_args()
    dest = OUT / "fixed" if args.fixed else OUT
    if args.replay:
        for i in (1, 2, 3):
            for j in range(3):
                replay(i, j, dest, fixed=args.fixed)
    summarize(dest)
