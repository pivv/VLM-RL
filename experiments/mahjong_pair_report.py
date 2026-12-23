"""Summarise complete seat-swapped pairs only. Replay requires no checkpoints."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS


def pair_results(pairs, *, candidate="mcts", baseline="greedy"):
    """One observation per wall seed, including both seat assignments."""
    totals = {candidate: Counter(), baseline: Counter()}
    differences = []
    matched = same_round = hands = 0
    for a, b in pairs:
        if a["seed"] != b["seed"] or (a[candidate], b[candidate]) != ([0, 2], [1, 3]):
            raise ValueError("mismatched seat swap")
        for x, y in zip(a["rounds"], b["rounds"]):
            if x["wall"] != y["wall"]:
                raise ValueError(f"wall mismatch for seed {a['seed']}")
            matched += 1
            same_round += (x["round"], x["honba"]) == (y["round"], y["honba"])
        wins = rank_diff = score_diff = 0
        for match in (a, b):
            if sorted(match["ranks"]) != [1, 2, 3, 4]:
                raise ValueError("invalid ranks")
            hands += len(match["rounds"])
            for seat, rank in enumerate(match["ranks"]):
                challenger = seat in match[candidate]
                stats = totals[candidate if challenger else baseline]
                stats[rank] += 1
                stats["score"] += match["scores"][seat]
                stats["points"] += match["points"][seat]
                wins += challenger and rank == 1
                sign = 1 if challenger else -1
                rank_diff += sign * rank
                score_diff += sign * match["scores"][seat]
                for hand in match["rounds"]:
                    if hand.get("draw") in ("exhaustive", "nm"):
                        stats["draw_seats"] += 1
                        stats["tenpai"] += seat in hand["tenpai"]
                    stats["agari"] += any(w["seat"] == seat for w in hand["wins"])
                    # One deal-in for a single discard even in a double ron.
                    stats["deal_in"] += any(w.get("from") == seat for w in hand["wins"])
                    stats["riichi"] += any(
                        e["seat"] == seat and e["kind"] == "riichi"
                        for e in hand["actions"]
                    )
            # Each player competes for individual rank, no team scoring.
        differences.append((wins / 2, rank_diff / 4, score_diff / 4))

    n = len(pairs)
    results = {}
    for name, stats in totals.items():
        results[name] = {
            "ranks": [stats[i] for i in range(1, 5)],
            "first_per_table": stats[1] / (2 * n),
            "first_per_seat": stats[1] / (4 * n),
            "last_per_seat": stats[4] / (4 * n),
            "avg_rank": sum(i * stats[i] for i in range(1, 5)) / (4 * n),
            "avg_score": stats["score"] / (4 * n),
            "tenpai": stats["tenpai"],
            "draw_seats": stats["draw_seats"],
            "avg_points": stats["points"] / (4 * n),
        }
        for stat in ("agari", "deal_in", "riichi"):
            results[name][stat] = stats[stat]
            results[name][stat + "_per_seat_hand"] = stats[stat] / (2 * hands)

    freq = Counter(row[0] for row in differences)
    decisive = freq[0] + freq[1]
    # Exact two-sided sign test conditional on non-split pairs.
    tail = sum(comb(decisive, i) for i in range(min(freq[0], freq[1]) + 1))
    results.update(
        hands=hands,
        matched_walls=matched,
        matched_round_and_honba=same_round,
        sweeps={candidate: freq[1], "split": freq[0.5], baseline: freq[0]},
        sign_test_p=min(1.0, 2 * tail / 2**decisive),
    )
    if n > 1:
        # Resample whole pairs, never individual seats, hands or games.
        ix = np.random.default_rng(701).integers(n, size=(20000, n))
        sample = np.array(differences)[ix].mean(axis=1)
        results["pair_bootstrap_95"] = {
            key: np.quantile(sample[:, j], [0.025, 0.975]).tolist()
            for j, key in enumerate(
                (f"{candidate}_first_per_table", "rank_diff", "score_diff")
            )
        }
    return results


def replay(config, match, moves):
    table = Table((), match["seed"], config["game_type"], rules=config["rules"])
    counts = Counter()

    def face(tile):
        return tile // 4, tile in AKADORAS

    def inspect(t, row):
        for search in row["searches"]:
            visits, prior = search["visits"], search["prior"]
            if (
                sum(visits) > config["simulations"]
                or sum(v > 0 for v in visits) > config["width"]
                or search["greedy"] != np.argmax(prior)
                or search["chosen"] != np.argmax(visits if any(visits) else prior)
            ):
                raise ValueError("inconsistent search record")
            if search["kind"] != "defg":
                continue
            player = t.board.players[t.turn]
            before = player.hand[search["greedy"]]
            after = player.hand[search["chosen"]]
            if row["action"][1] != after:
                raise ValueError("search and played discard differ")
            counts["discards"] += 1
            counts["physical_id_changed"] += int(before != after)
            faces = {face(player.hand[i]) for i, n in enumerate(visits) if n}
            counts["multiple_faces_visited"] += len(faces) >= 2
            if face(before) != face(after):
                counts["face_changed"] += 1
            elif player.last_tsumoed and (before == player.hand[-1]) != (
                after == player.hand[-1]
            ):
                counts["same_face_tsumogiri_changed"] += 1

    def missing(*_):
        raise ValueError("missing moves in finalised game")

    result = play_match(
        table,
        match["seed"],
        match["mcts"][0],
        moves,
        missing,
        missing,
        inspect_move=inspect,
    )
    if json.loads(json.dumps(result, default=int)) != match:
        raise ValueError(f"replay mismatch for {match['seed']}, {match['mcts']}")
    return counts


def report(out, verify=False):
    config = json.loads((out / "config.json").read_text())
    pairs = []
    timings = []
    searches = defaultdict(list)
    changes = Counter()
    completed = moves = 0
    for seed in range(config["start"], config["start"] + config["pairs"]):
        paths = [out / f"{seed}-{side}.json" for side in (0, 1)]
        ready = sum(path.exists() for path in paths)
        completed += ready
        if ready != 2:
            continue
        pair = [json.loads(path.read_text()) for path in paths]
        pairs.append(pair)
        for path, match in zip(paths, pair, strict=True):
            if match["seed"] != seed:
                raise ValueError("seed mismatch")
            with path.with_suffix(".jsonl").open() as f:
                rows = [json.loads(line) for line in f]
            if verify:
                changes.update(replay(config, match, rows))
            moves += len(rows)
            for row in rows:
                if row["seat"] in match["mcts"] and not row["forced"]:
                    timings.append(row["seconds"])
                elif row["searches"]:
                    raise ValueError("search on forced move or greedy seat")
                for s in row["searches"]:
                    searches[s["kind"]].append(s)
    summary = {
        "complete_games": completed,
        "pairs": len(pairs),
        "included_moves": moves,
    }
    if pairs:
        summary.update(pair_results(pairs))
    if verify:
        summary["verified_games"] = len(pairs) * 2
        summary["verified_discards"] = dict(changes)
    if timings:
        summary["search_seat_nonforced"] = {
            "decisions": len(timings),
            "mean_seconds": mean(timings),
            "max_seconds": max(timings),
            "over_budget": sum(t > config["seconds"] for t in timings),
        }
    summary["search"] = {}
    for kind, records in searches.items():
        visits = [sum(r["visits"]) for r in records]
        summary["search"][kind] = {
            "count": len(records),
            "total_rollouts": sum(visits),
            "median_rollouts": median(visits),
            "no_rollouts": visits.count(0),
            "one_positive_prior": sum(
                sum(p > 0 for p in r["prior"]) == 1 for r in records
            ),
            "multiple_visited": sum(
                sum(v > 0 for v in r["visits"]) >= 2 for r in records
            ),
            "changed_from_prior": sum(r["chosen"] != r["greedy"] for r in records),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = report(args.out, args.verify)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
