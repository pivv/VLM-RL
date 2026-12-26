"""Strictly prior public hands and future outcomes for Tenhou player pretraining."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.mahjong_history_data import game_data
from vlm_rl.envs.mahjong.player_history import BOARD, END, MOVE

CHUNK = 32


def prior_for_seat(src, key, previous, window):
    """Return newest first. The anchor match is never part of its own history."""
    rows = []
    for earlier, seat in previous:
        if earlier >= key:
            raise ValueError("current or future game in history")
        game = [h[seat] for h, _ in game_data(src, earlier, (seat,))]
        rows.extend(reversed(game))
        if len(rows) >= window:
            break
    return rows[:window]


def extract(args):
    directory, cohort, number, entries, window = args
    path = directory / f"prior-{cohort}-{number:04d}.npz"
    lengths, rounds, ids, keys = [], [], [], []
    with (directory / "games.bin").open("rb") as src:
        for split, players, key, previous in entries:
            if cohort != split or len(players) != 4 or len(set(players)) != 4:
                raise ValueError("unexpected table")
            keys.append(key)
            for person, h in zip(players, previous, strict=True):
                prior = prior_for_seat(src, key, h, window)
                lengths.append(len(prior))
                rounds.extend(prior)
                ids.append(person)
    sizes = np.array([len(r.actions) for r in rounds], np.int32)
    moves = (
        np.concatenate([h.actions for h in rounds])
        if rounds
        else np.zeros((0, MOVE), np.uint8)
    )
    np.savez(
        path,
        probe_only=True,
        keys=keys,
        ids=ids,
        lengths=lengths,
        board=np.asarray([h.board for h in rounds], np.float32).reshape(-1, BOARD),
        result=np.asarray([h.result for h in rounds], np.float32).reshape(-1, END),
        actions=moves,
        sizes=sizes,
        window=window,
    )
    return len(rounds)


def groups(directory):
    meta = json.loads((directory / "index.json").read_text())
    entries = [
        json.loads(s) for s in (directory / "index.jsonl").read_text().splitlines()
    ]
    result = {s: [r for r in entries if r[0] == s] for s in ("fit", "test")}
    if any(len(rows) != meta[s] for s, rows in result.items()):
        raise ValueError("incomplete roster")
    if len({r[2] for r in entries}) != len(entries):
        raise ValueError("duplicate anchor")
    if max(row[2] for row in result["fit"]) >= min(row[2] for row in result["test"]):
        raise ValueError("nonchronological split")
    a, b = ({p for r in rows for p in r[1]} for rows in result.values())
    if a & b:
        raise ValueError("player shared between splits")
    return result, meta


def jobs(directory, cohort, rows, window):
    for start in range(0, len(rows), CHUNK):
        yield directory, cohort, start // CHUNK, rows[start : start + CHUNK], window


def build(directory, workers):
    splits, meta = groups(directory)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cohort, rows in splits.items():
            count = sum(
                pool.map(extract, jobs(directory, cohort, rows, meta["window"]))
            )
            print(cohort, len(rows), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=4)
    build(**vars(p.parse_args()))
