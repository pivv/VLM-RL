"""Factorial East-1 pon test. Change the wind tile and seat independently."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from experiments.mahjong_mixed import load
from play.mahjong.model import load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong.policy import encode


def wind_offer(seed, seat, wind, models=()):
    """Two runs, an incomplete run, a dragon pair and a spare dragon.

    All three suits are required. An open 123 blocks tanyao and the middle
    run blocks chanta. Only the wind pon can give a regular yaku now.
    """
    rng = Random(seed)
    a, b, c = rng.sample([0, 9, 18], 3)
    b += rng.randint(1, 5)
    c += rng.randint(1, 6)
    faces = [wind, wind, a, a + 1, a + 2, b, b + 1, b + 2, c, c + 1, 33, 33, 32]

    def arrange(wall, _rng):
        pools = [[int(t) for t in wall if t // 4 == i] for i in range(34)]
        indicator = pools[31].pop()
        draw = pools[wind].pop()
        hand = [pools[x].pop() for x in faces]
        reserved = {indicator, draw, *hand}
        rest = [t for t in wall if t not in reserved]
        pos = 13 * seat
        wall[:] = [indicator, *rest[:pos], *hand, *rest[pos:39], draw, *rest[39:]]

    t = Table(models, seed, 169, wall_transform=arrange)
    while t.choices[0].kind == "pass":
        t.play(0)
    tile = t.observation.hand[-1]
    assert t.turn == 0 and tile // 4 == wind
    t.play(
        next(
            i
            for i, c in enumerate(t.choices)
            if c.kind == "discard" and c.tiles == (tile,)
        )
    )
    while t.choices[0].kind == "pass" and t.turn != seat:
        t.play(0)
    assert t.turn == seat and [c.kind for c in t.choices] == ["pass", "pon"]
    ob = t.observation
    actual = open_yaku.targets(t.board, ob, encode(ob))[1]
    assert actual.tolist() == [1, int(wind == 27 + seat)]
    return t


@torch.inference_mode()
def probe(policy, start, count, models=()):
    cells = {}
    for seat in range(1, 4):
        for wind in range(28, 31):
            row = Counter()
            for seed in range(start, start + count):
                t = wind_offer(seed, seat, wind, models)
                logits, _, pred = policy(
                    policy._inputs([t.observation]), call_predictions=True
                )
                row["takes"] += int(logits[0].argmax())
                row["call_probability"] += logits[0].softmax(-1)[1].item() / count
                row["yaku_probability"] += pred[0, 1, 1].sigmoid().item() / count
                if models:
                    row["sl_takes"] += int(t.suggest())
            cells["SWN"[seat - 1] + "SWN"[wind - 28]] = dict(row)
    return {"start": start, "count_per_cell": count, "seat_then_tile": cells}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--start", type=int, default=1000100000)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--legacy", action="store_true")
    args = ap.parse_args()
    if args.count <= 0:
        ap.error("positive sample count required")
    torch.set_num_threads(1)
    print(
        json.dumps(
            probe(
                load(args.checkpoint),
                args.start,
                args.count,
                load_models() if args.legacy else (),
            ),
            indent=2,
        )
    )
