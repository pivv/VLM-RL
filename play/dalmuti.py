"""Record a standalone learner-view replay without exposing opponents' hands."""

import json
from pathlib import Path
from random import Random

import torch

from vlm_rl.envs.dalmuti import DECLINE, DalmutiGame, random_opponent

TEMPLATE = Path(__file__).resolve().parents[1] / "web/dalmuti/replay.html"


@torch.no_grad()
def record(policy, *, seed, **config):
    game = DalmutiGame(seed=seed, **config)
    rng = Random(seed ^ 0xDA1)
    frames = []
    while True:
        obs = game.observe(0)
        frame = {
            "deal": obs.hand_number,
            "order": obs.order,
            "scores": obs.scores,
            "hand": obs.hand,
            "counts": obs.sizes,
            "table": obs.table,
            "finished": obs.finished,
            "turn": game.turn,
        }
        if game.turn is None:
            frames.append(frame)
            return frames
        if game.turn == 0:
            index = policy.act(obs)[0]
        else:
            index = random_opponent(game.observe(game.turn), rng)
        action = game.choices[index]
        if game.turn == 0 or action != DECLINE:
            frame["kind"] = action.kind
            frame["cards"] = (
                () if action.kind == "tax" and game.turn != 0 else action.cards
            )
            frames.append(frame)
        game.play(index)


def write_replay(path: Path, policy, *, seed, **config):
    frames = record(policy, seed=seed, **config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__FRAMES__", json.dumps(frames)),
        encoding="utf-8",
    )
