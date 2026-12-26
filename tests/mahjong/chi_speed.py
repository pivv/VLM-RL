"""WU CPU or CUDA time on identical seat views. No policy updates or wall reads."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import call_preview, wt_batch
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE

from .chi_probe import offers


def replay(folder):
    totals = Counter()
    views = defaultdict(list)
    post = []

    def record(table, row):
        obs = table.observation
        if post:
            assert post.pop() == obs, "preview differed from engine"
            totals["matched_post_call_views"] += 1
        if row["forced"]:
            return
        totals["decisions"] += 1
        kind = obs.choices[1].kind if obs.choices[0].kind == "pass" else "discard"
        if kind == "discard" and any(c.kind == "riichi" for c in obs.choices):
            kind = "riichi"
        if kind in ("chi", "pon", "daiminkan", "ankan", "chakan"):
            faces = PLAIN_FACE if obs.game_type & 2 else FACE
            unique = {tuple(sorted(faces[t] for t in c.tiles)) for c in obs.choices[1:]}
            if kind in ("chi", "pon") and row["index"]:
                post.append(call_preview.after_meld(obs, obs.choices[row["index"]]))
            if len(unique) > 1:
                totals["multi"] += 1
            kind += f"_{len(unique)}"
        totals[kind] += 1
        if len(views[kind]) < 64:
            views[kind].append(obs)
        if len(views["mix"]) < 512:
            views["mix"].append(obs)

    for f in sorted(folder.glob("*-[01].json")):
        data = json.loads(f.read_bytes())
        if not data.get("match"):
            continue
        seed, parity = map(int, f.stem.split("-"))
        play_match(
            Table((), seed, 169),
            seed,
            parity,
            data["moves"],
            None,
            None,
            inspect_move=record,
        )
        assert not post
        totals["matches"] += 1
    return views, dict(totals)


def all_cuts(model, views, encode):
    """Cost control for reading every continuation without actor lookahead."""
    return [encode(o, {}) for o in views]


@torch.no_grad()
def bench(model, views, size, repeats, device):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    times = defaultdict(list)
    counts = Counter()
    group = [views[i : i + size] for i in range(0, len(views) - size + 1, size)]
    for i in range(repeats + 1):
        for name, fn in [("actor", call_preview.resolve), ("all_cuts", all_cuts)][
            :: 1 if i % 2 else -1
        ]:
            with patch.object(call_preview, "resolve", fn):
                for rows in group:
                    sync()
                    start = perf_counter()
                    encoded = wt_batch.encode_batch(model, rows)
                    inputs = model._inputs(encoded)
                    sync()
                    mid = perf_counter()
                    model(inputs)
                    sync()
                    end = perf_counter()
                    if i:
                        times[name].append(
                            tuple(
                                t * 1000 / size
                                for t in (mid - start, end - mid, end - start)
                            )
                        )
                        counts[name] += sum(len(row.choice_draws) for row in encoded)
    return {
        key: dict(
            zip(
                ("input_ms", "forward_ms", "total_ms"),
                map(median, zip(*values, strict=True)),
                strict=True,
            )
        )
        | {
            "mean_total_ms": sum(x[2] for x in values) / len(values),
            "plans": counts[key] / (len(values) * size),
        }
        for key, values in times.items()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tables", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1222)
    p = policy_from_config(wk_config("WU")).eval().to(args.device)
    groups = {"three_chi": list(islice(offers(), 24))}
    if args.logs:
        items, totals = replay(args.logs)
        print(json.dumps(totals), flush=True)
        for k in ("discard", "chi_1", "pon_1", "chi_2", "ankan_1", "riichi", "mix"):
            groups[k] = items[k]
    with wt_batch.feature_backend(args.device):
        for name, rows in groups.items():
            if len(rows) >= args.tables:
                print(
                    json.dumps(
                        {
                            "device": args.device,
                            "tables": args.tables,
                            "group": name,
                            **bench(p, rows, args.tables, args.repeats, args.device),
                        }
                    ),
                    flush=True,
                )
