"""Paired Tenhou hanchan. All seats play for their own placement.

Run only in a standalone Linux process. Workers fork after loading one set of
read-only weights. No connection to live tables, network services or Astra.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_mcts import TimedSearch
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table

_MODELS = None


def wall_id(table):
    tiles = bytes(map(int, table._state.game.mahjong_tiles))
    if sorted(tiles) != list(range(136)):
        raise ValueError("invalid physical wall")
    return hashlib.sha256(tiles).hexdigest()


def read_moves(path):
    if not path.exists():
        return []
    with path.open("rb+") as f:
        moves = []
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                break
            moves.append(json.loads(line))
    return moves


def finish(table, seed, parity, rounds, candidate="mcts"):
    scores = table.scores()
    ranking = sorted(range(4), key=lambda i: (-scores[i], i))
    return {
        "seed": seed,
        candidate: [parity, parity + 2],
        "rounds": rounds,
        "scores": scores,
        "ranks": [ranking.index(s) + 1 for s in range(4)],
        "points": table.result["points"],
    }


def play_match(
    table,
    seed,
    parity,
    moves,
    choose,
    save,
    *,
    inspect_move=None,
    candidate="mcts",
    single_round=False,
):
    """Replay committed moves after interruption. Never sample the same decision twice."""
    rounds = []
    step = 0
    while True:
        wall = wall_id(table)
        while table.phase == "play":
            seat = table.turn
            if step < len(moves):
                row = moves[step]
                index = row["index"]
                if (row["seat"], row["deal"], row["wall"]) != (seat, len(rounds), wall):
                    raise ValueError(f"resume mismatch at step {step}")
                if row["forced"] != (len(table.choices) == 1):
                    raise ValueError(f"changed options at step {step}")
                if inspect_move is not None:
                    inspect_move(table, row)
            else:
                start = perf_counter()
                if len(table.choices) == 1:
                    index, searches = 0, []
                else:
                    index, searches = choose(table, seat % 2 == parity, step)
                elapsed = perf_counter() - start
                row = {
                    "seat": seat,
                    "index": index,
                    "deal": len(rounds),
                    "wall": wall,
                    "forced": len(table.choices) == 1,
                    "seconds": elapsed,
                    "searches": searches,
                }
            choice = table.choices[index]
            action = [choice.kind, *map(int, choice.tiles)]
            if step < len(moves) and action != row["action"]:
                raise ValueError(f"changed legal action at step {step}")
            table.play(index)
            if step >= len(moves):
                save(row | {"action": action})
            step += 1
        rounds.append(
            dict(
                wall=wall,
                round=table.round,
                honba=table.honba,
                scores=table.scores(),
                actions=table.log,
                **table.result,
            )
        )
        if table.phase == "end" or single_round:
            if step < len(moves):
                raise ValueError("unexpected actions after game end")
            return finish(table, seed, parity, rounds, candidate)
        table.deal()


@torch.inference_mode()
def run_one(job):
    output, seed, parity, seconds, simulations = job
    stem = output / f"{seed}-{parity}"
    final = stem.with_suffix(".json")
    if final.exists():
        return final.name
    moves_path = stem.with_suffix(".jsonl")
    moves = read_moves(moves_path)
    player = TimedSearch(_MODELS, seconds=seconds, simulations=simulations)
    table = Table(_MODELS, seed, 169, rules="tenhou")

    def choose(t, search, step):
        # The engine draws from its own isolated RandomState. Use a separate
        # stream per decision so variable simulation counts do not shift it.
        np.random.seed([32107, seed, parity, step])
        return player.decide(t) if search else (t.suggest(), [])

    def save(row):
        stream.write(
            json.dumps(row, default=int, allow_nan=False, separators=(",", ":")) + "\n"
        )
        stream.flush()

    print(f"start {stem.name} resume at {len(moves)}", flush=True)
    with moves_path.open("a") as stream:
        result = play_match(table, seed, parity, moves, choose, save)
    temp = stem.with_suffix(".tmp")
    temp.write_text(json.dumps(result, default=int, allow_nan=False))
    temp.replace(final)
    print(
        f"end {stem.name} {len(result['rounds'])} {result['ranks']} {result['scores']}",
        flush=True,
    )
    return final.name


def main():
    global _MODELS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=1000040000)
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--simulations", type=int, default=100)
    args = p.parse_args()
    if min(args.seconds, args.pairs, args.workers, args.simulations) <= 0:
        p.error("positive budgets required")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "start": args.start,
        "pairs": args.pairs,
        "seconds": args.seconds,
        "simulations": args.simulations,
        "rules": "tenhou",
        "game_type": 169,
        "models": list(CHECKPOINTS),
        "width": 5,
        "depth": 3,
    }
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("different run configuration")
    if not path.exists():
        path.write_text(json.dumps(config, indent=2))
    jobs = [
        (args.out, seed, side, args.seconds, args.simulations)
        for seed in range(args.start, args.start + args.pairs)
        for side in (0, 1)
        if not (args.out / f"{seed}-{side}.json").exists()
    ]
    if not jobs:
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _MODELS = load_models(check_rank=True)
    with mp.get_context("fork").Pool(min(len(jobs), args.workers)) as pool:
        for _ in pool.imap_unordered(run_one, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
