"""Does personal history improve prediction more in specific situations? Diagnostic only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.mahjong_history_archive import read_game
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_compare import compare, read, summaries
from experiments.mahjong_style_targets import match_labels
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.yaku_distance import _preview


def standing_value(table, s, hand, melds):
    """Before the draw, classify noten, tenpai, and possible mangan+ ordinary ron."""
    standing = waits(np.bincount([t // 4 for t in hand], minlength=34))
    if not standing:
        return 0
    if table.river[s].intersection(standing):
        return 1
    obs = SimpleNamespace(
        game_type=169,
        rules="tenhou",
        dealer=table.dealer,
        round_index=table.index,
        indicators=table.indicators,
        seat=s,
    )
    board = _preview(obs, melds, False)
    hidden = table.exposed.union(hand)
    for face in standing:
        for tile in range(face * 4, face * 4 + 4):
            if tile in hidden:
                continue
            board.players[s].hand = [*hand, tile]
            value, fu, *_ = board.compute_best_agari(s, tile, "ron")
            # Scoring stores the basic 2,000-point mangan in hundreds of points.
            if value > 0 and board.compute_basic_score(value, fu)[0] >= 20:
                return 2
    return 1


def classify(path, test):
    rows = []
    with (path / "games.bin").open("rb") as src:
        for g, key in enumerate(test["keys"]):

            def observe(table, s, hand, melds, choice, game=g):
                rows.append(
                    (game * 4 + s, choice, standing_value(table, s, hand, melds))
                )

            match_labels(read_game(src, int(key)), on_pressure=observe)
    rows = np.array(rows)
    if not np.array_equal(rows[:, :2], test["push"][:, :2]):
        raise ValueError("pressure labels do not match")
    return rows[:, 2]


def contrast(errors, chosen, people):
    """Person-cluster paired bootstrap. Positive gap means more benefit inside."""
    if not chosen.any() or chosen.all():
        raise ValueError("need examples on both sides of each comparison")
    _, ids = np.unique(people, return_inverse=True)
    rng = np.random.default_rng(1222)
    samples = rng.integers(ids.max() + 1, size=(4000, ids.max() + 1))
    gains = []
    for mask in (chosen, ~chosen):
        counts = np.bincount(ids, weights=mask)
        sums = np.bincount(ids, weights=errors * mask)
        denom = counts[samples].sum(1)
        gains.append(
            np.divide(
                sums[samples].sum(1),
                denom,
                out=np.full(len(denom), np.nan),
                where=denom > 0,
            )
        )
    return {
        "inside_ci": np.nanquantile(gains[0], [0.025, 0.975]).tolist(),
        "outside_ci": np.nanquantile(gains[1], [0.025, 0.975]).tolist(),
        "extra_gain": float(errors[chosen].mean() - errors[~chosen].mean()),
        "extra_ci": np.nanquantile(gains[0] - gains[1], [0.025, 0.975]).tolist(),
        "extra_ci_three_tests": np.nanquantile(
            gains[0] - gains[1], [0.025 / 3, 1 - 0.025 / 3]
        ).tolist(),
    }


def summary(y, ids, pred, mask):
    target = y[mask]
    ref = (pred["base"][mask] - target) ** 2
    out = {
        "trials": len(target),
        "people": len(np.unique(ids[mask])),
        "positive": int(target.sum()),
    }
    for key, p in pred.items():
        p = p[mask]
        loss = (p - target) ** 2
        out[key] = {
            "auc": auc(target, p) if 0 < target.sum() < len(target) else None,
            "brier": float(loss.mean()),
            "gain": float((ref - loss).mean()),
        }
    return out


def run(directory, data, output):
    train, test = [read(data, d) for d in ("fit", "test")]
    if np.intersect1d(train["people"], test["people"]).size:
        raise ValueError("overlapping players")
    stats = summaries(train["totals"], test["totals"])
    # The ONLY hidden information used for a subset is reconstructed after prediction.
    result = {}
    for key in ("declare", "accept", "push"):
        y, people, pred = compare(train, test, stats, key, return_predictions=True)
        subsets = {}
        if key == "push":
            tags = classify(directory, test)
            selected = tags == 2
            subsets = {"noten": tags == 0, "other_tenpai": tags == 1}
        else:
            # First two columns are row index and label, then context features.
            selected = test[key][:, 18:21].any(1)
        subsets.update(inside=selected, outside=~selected, all=np.ones(len(y), bool))
        results = {name: summary(y, people, pred, s) for name, s in subsets.items()}
        for k in ("stats", "one", "z", "combined"):
            err = (y - pred["base"]) ** 2 - (y - pred[k]) ** 2
            results[k + "_contrast"] = contrast(err, selected, people)
        result[key] = results
        print(key, results["inside"]["trials"], results["stats_contrast"], flush=True)
    output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "data", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
