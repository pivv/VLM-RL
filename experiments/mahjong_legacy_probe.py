"""Replay only held-out PPO decisions through the original Thrown 0 checkpoint."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_pairs import play_match
from play.mahjong.model import CHECKPOINTS, load_models, make_player, model_dir
from play.mahjong.table import Table


def setup(models):
    global _bot
    _bot = make_player(models)


def paths(folder, seed, side):
    name = f"{seed}-{side}"
    return folder / (name + ".json"), folder / "thrown" / (name + ".npz")


@torch.inference_mode()
def predict(job):
    folder, seed, side = job
    game, out = paths(folder, seed, side)
    record = json.loads(game.read_bytes())
    for step, move in enumerate(record["moves"]):
        move["step"] = step
    rows = []
    held = []
    steps = []

    def inspect(table, row):
        if (
            table.turn % 2 != side
            or row["forced"]
            or table.choices[0].kind != "discard"
        ):
            return
        _bot.predict_thrown(table.turn, table.board)
        # Index zero is the observer. Following indices run clockwise.
        pred = torch.cat(
            (_bot.prob_tenpai_all.reshape(4, 1), _bot.probs_waiting_all), dim=1
        )
        rows.append(pred[1:].numpy())
        held.append(_bot.ypred_my_hand_all[1:].numpy())
        steps.append(row["step"])

    replay = play_match(
        Table((), seed, 169),
        seed,
        side,
        record["moves"],
        None,
        None,
        inspect_move=inspect,
        candidate="ppo",
    )
    if json.loads(json.dumps(replay, default=int)) != record["match"]:
        raise ValueError("replay mismatch")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        steps=steps,
        pred=np.stack(rows),
        held=np.stack(held),
        game=hashlib.sha256(game.read_bytes()).hexdigest(),
    )
    tmp.replace(out)
    return out.name, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-pairs", type=int, default=35)
    args = parser.parse_args()
    folder = args.folder
    cfg = json.loads((folder / "config.json").read_text())
    if not 0 < args.train_pairs < cfg["pairs"] or args.workers < 1:
        parser.error("need held out games and at least one worker")
    if cfg["web"] != list(CHECKPOINTS[:3]):
        parser.error("web models differ")
    (folder / "thrown").mkdir(exist_ok=True)
    header = folder / "thrown" / "checkpoint.json"
    weights = model_dir() / CHECKPOINTS[1]
    with weights.open("rb") as f:
        meta = {
            "name": CHECKPOINTS[1],
            "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
        }
    if header.exists() and json.loads(header.read_text()) != meta:
        parser.error("cached predictions from another checkpoint")
    header.write_text(json.dumps(meta))
    jobs = [
        (folder, seed, side)
        for seed in range(cfg["start"] + args.train_pairs, cfg["start"] + cfg["pairs"])
        for side in (0, 1)
        if not paths(folder, seed, side)[1].exists()
    ]
    if not jobs:
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = load_models()
    with mp.get_context("fork").Pool(
        min(args.workers, len(jobs)), initializer=setup, initargs=(models,)
    ) as pool:
        for i, (name, n) in enumerate(pool.imap_unordered(predict, jobs), 1):
            print(f"{i}/{len(jobs)} {name} {n}", flush=True)


if __name__ == "__main__":
    main()
