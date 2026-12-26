"""Held-out action probes and first-hand self-play for Mahjong checkpoints."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.mahjong_call_drills import call_table
from experiments.mahjong_curriculum import deal_near_ready, defense_table, endgame_table
from experiments.mahjong_mixed import load
from experiments.mahjong_parallel import infer
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import encode
from vlm_rl.envs.mahjong.safety import tile_safety
from vlm_rl.envs.mahjong.wt_batch import encode_batch

STAGES = ("normal", "one_away", "tenpai")


def opening(seed, stage, *, shuffle=False):
    transform = (
        None
        if stage == "normal"
        else partial(
            deal_near_ready,
            one_away=stage == "one_away",
            shuffle_from=0 if shuffle else None,
        )
    )
    return Table((), seed, 169, wall_transform=transform)


def standing_play(t):
    """Collect real offers, passing every response and discarding each new draw."""
    while t.phase == "play":
        if t.choices[0].kind == "pass":
            yield t.choices[1].kind, t.observation
            t.play(0)
        else:
            drawn = t.observation.hand[-1]
            t.play(
                next(
                    i
                    for i, c in enumerate(t.choices)
                    if c.kind == "discard" and c.tiles == (drawn,)
                )
            )


def opening_discard(t):
    while t.choices[0].kind == "pass":
        t.play(0)
    ob = t.observation
    shape = encode(ob, hand_shape=True).shape
    best = [bool(shape[ob.hand.index(c.tiles[0]), 1] == 0) for c in ob.choices]
    return ob, best


def probe_cases(seeds):
    """At most one decision of each type per seed. No policy selects the probes."""
    for seed in seeds:
        for stage in STAGES:
            t = opening(seed, stage)
            ob, best = opening_discard(t)
            if not all(best):
                yield stage, ob, best
            if stage == "normal":
                # Compare acceptance of wins to acceptance of unrelated calls.
                pending = {"chi", "pon"}
                for kind, offer in standing_play(t):
                    if kind in pending:
                        yield kind, offer, [False] + [True] * (len(offer.choices) - 1)
                        pending.remove(kind)
                    if not pending:
                        break
            if stage == "tenpai":
                for kind, offer in standing_play(t):
                    if kind in ("tsumo", "ron"):
                        yield kind, offer, [False, True]
                        break
        # Preserve the 14 tiles, but make discarding the new draw insufficient.
        ob, best = opening_discard(opening(seed, "tenpai", shuffle=True))
        if not any(
            ok and c.tiles == (ob.hand[-1],)
            for c, ok in zip(ob.choices, best, strict=True)
        ):
            yield "tenpai_from_hand", ob, best
        t, _ = defense_table(seed, 169)
        for _ in range(30):
            if t.phase != "play":
                break
            ob = t.observation
            if t.choices[0].kind == "discard" and ob.seat != t.dealer:
                safety = tile_safety(ob)
                j = (t.dealer - ob.seat - 1) % 4
                safe = [safety[ob.hand.index(c.tiles[0]), j] > 0 for c in t.choices]
                if any(safe) and not all(safe):
                    yield "defense", ob, safe
                    break
            t.play(0)


@torch.inference_mode()
def fixed(policy, cases):
    counts = Counter()
    chosen = Counter()
    mass = Counter()
    for lo in range(0, len(cases), 32):
        batch = cases[lo : lo + 32]
        logits = policy.action_logits([ob for _, ob, _ in batch]).cpu()
        for (name, ob, targets), scores in zip(batch, logits, strict=True):
            row = scores[: len(targets)]
            i = choose_greedy(ob.choices, row, policy)
            counts[name] += 1
            chosen[name] += int(targets[i])
            mass[name] += float(
                row.softmax(-1)[torch.tensor(targets, dtype=torch.bool)].sum()
            )
    return {
        name: {"count": n, "selected": chosen[name], "prob": mass[name] / n}
        for name, n in counts.items()
    }


def call_cases(seeds):
    """Measure the probability of calling in each stratum, not correctness."""
    for index, seed in enumerate(seeds):
        t, name, _ = call_table(seed, 169, index)
        yield name, t.observation, [c.kind != "pass" for c in t.choices]


def endgame_cases(seeds):
    """Same public history and tiles, only scores change. Measure ron, not accuracy."""
    for seed in seeds:
        for name in ("close", "jump", "far", "protect"):
            t, _ = endgame_table(seed, 169, False, seed % 3, scenario=name)
            yield name, t.observation, (False, True)


@torch.inference_mode()
def first_hands(policy, seeds, stage):
    """All four seats use the same greedy checkpoint. Count each seat once per hand."""
    stats = Counter()
    ready = set()
    tables = [opening(s, stage) for s in seeds]
    active = tables[:]
    while active:
        for lo in range(0, len(active), 32):
            batch = active[lo : lo + 32]
            obs = encode_batch(policy, (t.observation for t in batch))
            logits = policy.action_logits(obs).cpu()
            for t, x, scores in zip(batch, obs, logits, strict=True):
                i = choose_greedy(t.choices, scores[: len(t.choices)], policy)
                if t.choices[0].kind == "discard":
                    if x.shape is None:
                        x = encode(t.observation, hand_shape=True)
                    pos = t.observation.hand.index(t.choices[i].tiles[0])
                    if x.shape[pos, 2]:
                        ready.add((t, t.turn))
                    stats["discards"] += 1
                    stats["min_shanten"] += int(x.shape[pos, 1] == 0)
                else:
                    kind = t.choices[1].kind
                    stats["offer_" + kind] += 1
                    stats["take_" + kind] += int(i > 0)
                t.play(i)
        active = [t for t in active if t.phase == "play"]
    # Distinguish an already-ready start from tenpai after a real discard.
    stats["hands"] = len(tables)
    stats["seat_hands"] = 4 * len(tables)
    stats["ready_after_discard"] = len(ready)
    stats["wins"] = sum(len(t.result["wins"]) for t in tables)
    stats["winning_hands"] = sum(bool(t.result["wins"]) for t in tables)
    return dict(stats)


@torch.inference_mode()
def against_initial(policy, initial, seeds, *, sample=False):
    """Two copies each, swapping all seats on the same unmodified opening wall.

    Compare raw first-hand settlements, including unclaimed riichi deposits.
    Both lineups use the same per-seat random streams for stochastic evaluation.
    """
    stats = [Counter(points=0, wins=0, deal_ins=0) for _ in range(2)]
    gaps = []
    for lo in range(0, len(seeds), 32):
        tables = [
            (opening(s, "normal"), side, [Random(4 * s + j) for j in range(4)])
            for s in seeds[lo : lo + 32]
            for side in (0, 1)
        ]
        active = tables[:]
        while active:
            groups = [[], []]
            for t, side, streams in active:
                if len(t.choices) == 1:
                    t.play(0)
                else:
                    groups[(t.turn + side) % 2].append((t, streams[t.turn]))
            for model, group in zip((policy, initial), groups, strict=True):
                if not group:
                    continue
                obs = encode_batch(model, (t.observation for t, _ in group))
                if sample:
                    batch = infer(
                        model,
                        obs,
                        [r.random() for _, r in group],
                        False,
                        actor_only=True,
                    )
                    actions = [a for (a,) in batch]
                else:
                    logits = model.action_logits(obs).cpu()
                    actions = [
                        choose_greedy(t.choices, scores[: len(t.choices)], model)
                        for (t, _), scores in zip(group, logits, strict=True)
                    ]
                for (t, _), action in zip(group, actions, strict=True):
                    t.play(action)
            active = [entry for entry in active if entry[0].phase == "play"]
        for i in range(0, len(tables), 2):
            gap = 0
            for t, side, _ in tables[i : i + 2]:
                for seat, delta in enumerate(t.result["delta"]):
                    team = (seat + side) % 2
                    stats[team]["points"] += delta
                    gap += delta if team == 0 else -delta
                for w in t.result["wins"]:
                    stats[(w["seat"] + side) % 2]["wins"] += 1
                for seat in {w["from"] for w in t.result["wins"] if "from" in w}:
                    stats[(seat + side) % 2]["deal_ins"] += 1
            gaps.append(gap / 4)
    for row in stats:
        row["points_per_seat"] = row["points"] / (4 * len(seeds))
    # The resampling unit is a wall with both seat assignments, never a seat.
    rng = np.random.default_rng(1222)
    means = rng.choice(gaps, (5000, len(gaps))).mean(axis=1)
    return {
        "pairs": len(seeds),
        "start": seeds[0],
        "sample": sample,
        "seat_hands_each": 4 * len(seeds),
        "policy": dict(stats[0]),
        "initial": dict(stats[1]),
        "gap": float(np.mean(gaps)),
        "bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoints", type=Path, nargs="+")
    ap.add_argument("--start", type=int, default=1000300000)
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--hands", type=int, default=32)
    ap.add_argument("--call-cases", type=int, default=0)
    ap.add_argument(
        "--endgames", type=int, default=0, help="matched walls per endgame scenario"
    )
    ap.add_argument(
        "--pairs",
        type=int,
        default=0,
        help="additional pairs of normal hands vs own step 0",
    )
    ap.add_argument(
        "--sample-pairs",
        action="store_true",
        help="sample instead of playing greedily in the paired test only",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    counts = (args.seeds, args.hands, args.pairs, args.endgames, args.call_cases)
    if min(counts) < 0 or not any(counts):
        ap.error("use nonnegative counts and at least one evaluation")
    if args.pairs and not any(path.name != "step-0000.pt" for path in args.checkpoints):
        ap.error("paired evaluation requires a trained checkpoint")
    if args.sample_pairs and not args.pairs:
        ap.error("--sample-pairs requires --pairs")
    torch.set_num_threads(1)
    seeds = range(args.start, args.start + args.seeds)
    hands = range(seeds.stop, seeds.stop + args.hands)
    pairs = range(hands.stop, hands.stop + args.pairs)
    late = range(pairs.stop, pairs.stop + args.endgames)
    calls = range(late.stop, late.stop + args.call_cases)
    for path in args.checkpoints:
        cfg = json.loads((path.parent / "config.json").read_text())
        if max(cfg["seed"], seeds.start) < min(
            cfg["seed"] + cfg["updates"] * max(cfg["batch"], cfg.get("drill_batch", 0)),
            calls.stop,
        ):
            ap.error("overlap with training seeds")
    cases = list(probe_cases(seeds))
    offers = list(endgame_cases(late))
    call_offers = list(call_cases(calls))
    report = {
        "call_start": calls.start,
        "call_cases": args.call_cases,
        "start": seeds.start,
        "seeds": args.seeds,
        "hands": args.hands,
        "results": {},
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    for path in args.checkpoints:
        row = report["results"][str(path)] = {}
        if cases or offers or call_offers:
            policy = load(path)
            if call_offers:
                row["call_acceptance"] = fixed(policy, call_offers)
                print(path, row["call_acceptance"], flush=True)
            if cases:
                row["fixed"] = fixed(policy, cases)
                print(path, row["fixed"], flush=True)
            if offers:
                row["endgame_ron"] = fixed(policy, offers)
                print(path, row["endgame_ron"], flush=True)
            save()
    if hands:
        for path in args.checkpoints:
            policy = load(path)
            row = report["results"][str(path)]
            for stage in STAGES:
                row[stage] = first_hands(policy, hands, stage)
                print(path, stage, row[stage], flush=True)
                save()
    if pairs:
        for path in args.checkpoints:
            if path.name == "step-0000.pt":
                continue
            row = report["results"][str(path)]
            row["vs_initial"] = against_initial(
                load(path),
                load(path.parent / "step-0000.pt"),
                pairs,
                sample=args.sample_pairs,
            )
            print(path, row["vs_initial"], flush=True)
            save()


if __name__ == "__main__":
    main()
