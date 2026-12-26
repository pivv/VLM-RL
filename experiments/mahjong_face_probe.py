"""Wall-held-out linear probe for the incremental signal in per-face event timing."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mahjong_belief_probe import replay
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.prospects import visible_tiles


def features(o):
    """Return order-independent inputs and extra recency features, from visible data only."""
    unseen = 4 - np.bincount([t // 4 for t in visible_tiles(o)], minlength=34)
    base = np.zeros((3, 34, 11))
    ordered = np.zeros((3, 34, 6))
    base[:, :, 0] = 1
    base[:, :, 1] = unseen / 4
    base[:, :, 2] = np.arange(34) >= 27
    base[:, :, 3] = (np.arange(34) < 27) & np.isin(np.arange(34) % 9, [0, 8])
    for seat in range(3):
        s = o.seats[(o.seat + 1 + seat) % 4]
        base[seat, :, 4] = len(s.discards) / 24
        base[seat, :, 5] = len(s.melds) / 4
        base[seat, :, 6] = s.reached
    for i, move in enumerate(o.history):
        if move.kind not in (
            "discard",
            "riichi",
            "pon",
            "chi",
            "ankan",
            "daiminkan",
            "chakan",
        ):
            continue
        age = len(o.history) - 1 - i
        seat = (move.seat - o.seat - 1) % 4
        for face in {t // 4 for t in move.tiles}:
            base[:, face, 7] += 1
            if seat < 3:
                channel = (
                    0 if move.kind not in ("discard", "riichi") else 1 + int(move.drawn)
                )
                base[seat, face, 8 + channel] += 1
                ordered[seat, face, channel] = 1 / (1 + age / 8)
                ordered[seat, face, 3] = age / 80
            ordered[:, face, 4] = age / 80
            ordered[:, face, 5] = np.arange(3) == seat
    return base, ordered


def probe(folder, pairs=10, stride=2):
    cfg = json.loads((folder / "config.json").read_text())
    end = cfg["start"] + cfg["pairs"]
    rows = []
    for seed in range(end - pairs, end):
        for side in (0, 1):
            obs, y, *_ = replay(folder, seed, side, stride)
            for o, target in zip(obs, y, strict=True):
                base, time = features(o)
                held = target[:3, opponents.CALL_START : opponents.CALL_START + 34] > 0
                rows.append((seed, np.concatenate((base, time), -1), held))
    seeds, x, y = map(np.stack, zip(*rows, strict=True))
    results = {"pairs": pairs, "stride": stride, "decisions": len(y)}
    for name, width in [("counts", 11), ("timing", 17)]:
        pred = np.zeros_like(y, dtype=float)
        for j in range(5):
            valid = seeds % 5 == j
            train = x[~valid, :, :, :width].reshape(-1, width)
            w = np.linalg.solve(
                train.T @ train + np.eye(width),
                train.T @ y[~valid].reshape(-1).astype(float),
            )
            pred[valid] = (x[valid, :, :, :width] @ w).clip(0, 1)
        order = pred.argsort(axis=-1)[..., -5:]
        error = ((pred - y) ** 2).mean((1, 2))
        results[name] = {
            "brier": float(error.mean()),
            "precision5": float(np.take_along_axis(y, order, -1).mean()),
            "by_wall": [float(error[seeds == s].mean()) for s in np.unique(seeds)],
        }
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    print(json.dumps(probe(ap.parse_args().folder), indent=2))
