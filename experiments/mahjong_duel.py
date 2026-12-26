"""Greedy, seat-swapped evaluation of two frozen PPO checkpoints on normal walls."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pair_report import pair_results
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table


def _init(candidate, reference):
    global policies
    policies = candidate, reference


@torch.inference_mode()
def _play(job):
    seed, side, out = job

    def choose(table, candidate, step):
        model = policies[0 if candidate else 1]
        logits = model.action_logits([table.observation])[0]
        return choose_greedy(table.choices, logits, model), []

    moves = []
    match = play_match(
        Table((), seed, 169),
        seed,
        side,
        [],
        choose,
        moves.append,
        candidate="candidate",
    )
    record = {"match": match, "moves": moves}
    path = out / f"{seed}-{side}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, default=int, allow_nan=False))
    temp.replace(path)
    return path


def verify(path, seed, side):
    record = json.loads(path.read_text())
    replay = play_match(
        Table((), seed, 169),
        seed,
        side,
        record["moves"],
        None,
        None,
        candidate="candidate",
    )
    if json.loads(json.dumps(replay, default=int)) != record["match"]:
        raise ValueError(f"replay mismatch for {path}")
    return record["match"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1000080000)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed games with matching inputs",
    )
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1:
        parser.error("pairs and workers must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for path in (args.candidate, args.reference):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        end = cfg["seed"] + saved["iteration"] * max(
            cfg["batch"], cfg.get("drill_batch", 0)
        )
        if max(cfg["seed"], args.start) < min(end, args.start + args.pairs):
            parser.error("evaluation and training seeds overlap")
        del saved
    models = load(args.candidate), load(args.reference)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    cfg = {k: v for k, v in vars(args).items() if k != "resume"}
    if args.resume:
        cfg["weights"] = [
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.candidate, args.reference)
        ]
    config = args.out / "config.json"
    encoded = json.dumps(cfg, default=str, indent=2)
    if config.exists() and config.read_text() != encoded:
        parser.error("duel settings or checkpoint contents changed")
    if not config.exists():
        if any(args.out.iterdir()):
            parser.error("cannot resume unverified results without a config")
        config.write_text(encoded)
    seeds = range(args.start, args.start + args.pairs)
    jobs = [
        (seed, side, args.out)
        for seed in seeds
        for side in (0, 1)
        if not (args.out / f"{seed}-{side}.json").exists()
    ]
    with mp.get_context("fork").Pool(
        max(1, min(len(jobs), args.workers)),
        initializer=_init,
        initargs=models,
    ) as pool:
        for i, path in enumerate(pool.imap_unordered(_play, jobs), 1):
            print(f"{i}/{len(jobs)} {path.name}", flush=True)

    pairs = [
        [verify(args.out / f"{s}-{side}.json", s, side) for side in (0, 1)]
        for s in seeds
    ]
    summary = pair_results(pairs, candidate="candidate", baseline="reference")
    output = json.dumps(summary, indent=2, allow_nan=False)
    tmp = args.out / "summary.tmp"
    tmp.write_text(output + "\n")
    tmp.replace(args.out / "summary.json")
    print(output)


if __name__ == "__main__":
    main()
