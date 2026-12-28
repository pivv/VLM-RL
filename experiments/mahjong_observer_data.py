"""Rebuild WK supervision from paired games, without policy sampling or PPO."""

import argparse
import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_aux_replay import Example, compress, expand
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_pairs import play_match
from experiments.mahjong_parallel import View
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import discard_calls
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE


def wk_config(experiment="WK"):
    command = mahjong_recipe.command(
        "public_players_forecast_critic", "train", experiment=experiment
    )
    return mahjong_ppo.training_config(mahjong_ppo.parse_args(command[4:])[1])


def recorded_action(view, obs, index):
    """Match the policy mask while keeping red fives and tsumogiri distinct."""
    if obs.choices[index, 0]:
        return index
    choice = view.choices[index]
    faces = PLAIN_FACE if view.game_type & 2 else FACE
    drawn = view.hand[-1] if view.drawn else None
    tile = choice.tiles[0]
    return next(
        i
        for i, c in enumerate(view.choices)
        if obs.choices[i, 0]
        and c.kind == choice.kind
        and faces[c.tiles[0]] == faces[tile]
        and (c.tiles[0] == drawn) == (tile == drawn)
    )


class LabeledTable(Table):
    """Subsample voluntary discards. Keep all intervening events for targets."""

    def __init__(self, seed, encoder, stride, side):
        self.encoder = encoder
        self.stride = stride
        self.rng = Random(177 * seed + side)
        self.rows = []
        self.side = side
        self.deal_id = -1
        super().__init__((), seed, 169)

    def deal(self):
        super().deal()
        self.deal_id += 1
        self.labels = hf.RoundLabels(turn_forecasts=True)
        self.labels.timeline.start(self.board)
        self.active = []
        self.supervision = {}
        self.previous_discard = None

    def play(self, index):
        choice = self.choices[index]
        seat = self.turn
        view = self.observation
        discard = choice.kind in ("discard", "riichi")
        selected = (
            discard and len(self.choices) > 1 and self.rng.randrange(self.stride) == 0
        )
        self.previous_discard = discard_calls.observe(
            self.previous_discard, seat, choice.kind
        )
        if choice.kind in discard_calls.CALLS:
            self.labels.note_call(seat)
        if selected:
            obs = self.encoder.encode(view)
            index2 = recorded_action(view, obs, index)
            self.labels.record(obs, index2, self)
            y = op.discard_targets(
                self.board,
                view,
                points=True,
                public_players=True,
                calls=True,
                opponent_tiles=True,
                rank_changes=True,
                turn_forecasts=True,
            )
            self.supervision[id(obs)] = y
            self.previous_discard = discard_calls.begin(
                y, seat, view.hand.index(choice.tiles[0])
            )
            self.active.append((obs, index2, seat))
        super().play(index)
        if discard:
            p = self.board.players[seat]
            waits = tuple(int(f) for f in p.waiting_type)
            declared = choice.kind == "riichi"
            self.labels.timeline.advance(
                seat, waits, declared=declared, reached=p.is_reached
            )
            if not selected:
                # Only the selected decisions enter the loss. The remaining
                # discards still determine when a wait appears and its shape.
                f = choice.tiles[0] // 4
                if waits:
                    me = view.seats[seat]
                    call = (
                        f
                        if declared
                        else next(
                            (
                                i // 4
                                for i, flag in zip(
                                    me.discards, me.reach_discards, strict=True
                                )
                                if flag
                            ),
                            -1,
                        )
                    )
                    pos = wp.river_codes(
                        frozenset([f, *(i // 4 for i in me.discards)]), call
                    )
                    group = tuple(
                        np.bincount(
                            [i // 4 for i in view.hand if i != choice.tiles[0]],
                            minlength=34,
                        )
                    )
                    self.labels.wait_profiles[len(self.labels.pending)] = tuple(
                        wp.shape_code(group, j) | pos[j] if j in waits else 0
                        for j in range(34)
                    )
                self.labels.pending.append((None, seat, view.remaining, f, waits, ()))
        if self.phase != "play":
            self.labels.settle(
                self.result["wins"],
                self.board.remain_tile_num,
                self.supervision,
                final_scores=self.board.player_scores,
                board=self.board,
            )
            for obs, a, who in self.active:
                target = self.supervision["forecast", id(obs)]
                blob = compress(Example(obs, self.supervision[id(obs)], None))
                self.rows.append(
                    (blob.hex(), a, target, self.deal_id, who, who % 2 == self.side)
                )


def worker_init(whole_waits=False):
    global encoder
    torch.set_num_threads(1)
    encoder = View(policy_from_config(wk_config("WN" if whole_waits else "WK")))


def arena_source(folder):
    """Track both sides. Rows for a learner still include labels for the rival."""
    config = folder / "config.json"
    cfg = json.loads(config.read_text()) if config.is_file() else {}
    paths = [
        str(cfg[key])
        for key in ("candidate", "reference", "checkpoint", "previous")
        if key in cfg
    ]
    # Arena output names and checkpoint directories use a separate experiment token.
    testing = any(
        re.search(r"(?:^|[-_/])L(?:$|[-_/.])", name) for name in [folder.name, *paths]
    )
    return {"arena": folder.name, "checkpoints": paths, "evaluation_only": testing}


def build(job):
    path, dest, stride = job
    game = json.loads(path.read_bytes())
    match = game["match"]
    key = "ppo" if "ppo" in match else "candidate"
    seed, side = match["seed"], match[key][0]
    if path.stem != f"{seed}-{side}":
        raise ValueError(f"filename does not match recorded wall and side in {path}")
    t = LabeledTable(seed, encoder, stride, side)
    result = play_match(t, seed, side, game["moves"], None, None, candidate=key)
    if json.loads(json.dumps(result, default=int)) != match:
        raise ValueError(f"mismatch in {path}")
    output = dest / (path.stem + ".json.gz")
    with gzip.open(output.with_suffix(".tmp"), "wt", compresslevel=1) as f:
        json.dump(
            {
                "seed": seed,
                "side": side,
                "stride": stride,
                "rows": t.rows,
                "source": arena_source(path.parent),
            },
            f,
            default=int,
        )
    output.with_suffix(".tmp").replace(output)
    return len(t.rows)


def read(path, *, training=False):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    # Some diagnostic caches predate the per-game source field.
    legacy_l = "source" not in data and re.search(
        r"(?:^|[-_])(?:wh|vs)[-_]l(?:$|[-_])", path.parent.name.lower()
    )
    if training and (legacy_l or data.get("source", {}).get("evaluation_only")):
        raise ValueError(
            "L is evaluation-only. Refusing to fit observers on this match."
        )
    key = data["seed"], data["side"]
    if path.name != f"{key[0]}-{key[1]}.json.gz":
        raise ValueError(f"invalid wall group in {path}")
    for blob, a, target, deal, who, learner in data["rows"]:
        row = expand(bytes.fromhex(blob))
        yield row.obs, a, hf.Target(*target), row.defense, (*key, deal, who), learner


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--whole-waits", action="store_true")
    args = ap.parse_args()
    files = sorted(args.folder.glob("*-[01].json"))
    if not files or args.stride < 1:
        ap.error("need paired games and positive stride")
    args.dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        args.workers, initializer=worker_init, initargs=(args.whole_waits,)
    ) as pool:
        total = 0
        for i, n in enumerate(
            pool.map(build, [(path, args.dest, args.stride) for path in files]), 1
        ):
            total += n
            if i % 5 == 0 or i == len(files):
                print(i, total, flush=True)
