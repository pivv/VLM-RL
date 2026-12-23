"""Does a randomly chosen or nearby example distinguish the cost of using a joker?"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_shards(path, prefix):
    rows = []
    for offset in range(0, 256, 64):
        with (path / f"joker-{prefix}{offset}.jsonl").open() as f:
            rows.extend(map(json.loads, f))
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("repeated deal")
    return sorted(rows, key=lambda r: r["seed"])


def differences(rows):
    return np.array([np.mean(r["keep"]) - np.mean(r["spend"]) for r in rows])


def distance(rows, field):
    z = np.array([r[field] for r in rows])
    z = z / np.maximum(z.std(0, ddof=1), 0.01)
    d = np.sqrt(((z[:, None] - z[None, :]) ** 2).mean(-1))
    np.fill_diagonal(d, np.inf)
    return d


def select(pool, initial):
    # Each row is an anchor. Select only from its proposed comparison pool,
    # using the first 32 pairs and no held-out information.
    sign = np.where(initial >= 0, 1, -1)
    slot = np.argmin(initial[pool] * sign[:, None], axis=-1)
    return np.take_along_axis(pool, slot[..., None], axis=-1)[..., 0]


def compare(rows, test):
    if [r["seed"] for r in rows] != [r["seed"] for r in test] or len(rows) < 6:
        raise ValueError("expected complete paired shards")
    for r, t in zip(rows, test, strict=True):
        if r["hand"] != t["hand"] or t["offset"] < r.get("offset", 0) + len(r["keep"]):
            raise ValueError("different root or overlapping random streams")
    initial, held = differences(rows), differences(test)
    count = np.array([r["hand"].count(12) for r in rows])
    size = np.array([len(r["hand"]) for r in rows])

    def evaluate(indices):
        opposite = held * held[indices] < 0
        material = (abs(held) >= 0.5) & (abs(held[indices]) >= 0.5)
        similar = (count == count[indices]) & (abs(size - size[indices]) <= 2)
        return {
            "opposite": float(np.mean(opposite)),
            "opposite_half_place": float(np.mean(opposite & material)),
            "same_count": float(np.mean(count == count[indices])),
            "same_count_and_size_within_two": float(np.mean(similar)),
            "similar_and_opposite_half_place": float(
                np.mean(similar & opposite & material)
            ),
        }

    n = len(rows)
    state = distance(rows, "state")
    joint = np.hypot(state, distance(rows, "actions"))
    random = np.random.default_rng(435).random((500, n, n))
    ids = np.arange(n)
    random[:, ids, ids] = np.inf
    result = {}
    # Simple game-specific control. Match the number of natural twelves first,
    # then break ties randomly. Total hand size is not used in this rule.
    by_count = random + np.abs(count[:, None] - count[None, :])
    for label, d in (
        ("random", random),
        ("state", state),
        ("joint", joint),
        ("by_count", by_count),
    ):
        pool = d.argsort(axis=-1)[..., :5]
        result[label] = {
            "first": evaluate(pool[..., 0]),
            "screened": evaluate(select(pool, initial)),
        }
    valid = (initial >= 0.5)[:, None] & (initial <= -0.5)[None, :]
    if valid.any():
        pair = np.unravel_index(np.where(valid, joint, np.inf).argmin(), joint.shape)
        result["closest_opposite"] = [rows[i]["seed"] for i in pair]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    rows = read_shards(folder, "")
    test = read_shards(folder, "test-")
    result = {"n": len(rows), "comparison": compare(rows, test)}
    if (folder / "joker-hidden-0.jsonl").exists():
        hidden = read_shards(folder, "hidden-")
        fixed = {
            r["seed"]: delta for r, delta in zip(rows, differences(rows), strict=True)
        }
        result["openings"] = [
            {
                "seed": r["seed"],
                "count": r["hand"].count(12),
                "initial": fixed[r["seed"]],
                "redrawn": delta,
            }
            for r, delta in zip(hidden, differences(hidden), strict=True)
        ]
    print(json.dumps(result, indent=2))
    (folder / "joker-comparison.json").write_text(json.dumps(result, indent=2))
