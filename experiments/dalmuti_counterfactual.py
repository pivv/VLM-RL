"""Replay a six-seat Astra match and compare first actions with frozen PPO suffixes."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from experiments.astra_options import Advisor
from experiments.dalmuti_astra_match import Player, build
from experiments.dalmuti_goal_eval import Sampler, load
from experiments.dalmuti_match import matches
from experiments.dalmuti_prompt import name


@dataclass
class Root:
    deal: int
    turn: int
    game: object
    action: int

    @property
    def obs(self):
        return self.game.observe(self.game.turn)


def replay(model, source, *, autonomous=False):
    """Use only recorded decisions. The API budget is zero even if replay fails."""
    saved = json.loads((source / "games.json").read_text())
    lineup = [(g["seed"], 6, g["start"] - 1) for g in saved]
    player = (
        Sampler(model, "policy", [s for s, _, _ in lineup])
        if autonomous
        else Player(Advisor(source / "api.jsonl", 0, build=build), 9)
    )
    roots = defaultdict(list)
    pending = {}

    def capture(i, game):
        pending[i] = deepcopy(game)

    def choose(indices, obs):
        choices = player(indices, obs)
        for i, o, a in zip(indices, obs, choices, strict=True):
            root = Root(i, len(roots[i]), pending.pop(i), a)
            if root.obs != o:
                raise ValueError("snapshot mismatch")
            roots[i].append(root)
        return choices

    tables = matches(None, model, lineup, 1, decide=choose, on_decision=capture)
    for i, (t, game) in enumerate(zip(tables, saved, strict=True)):
        if t.places[1] != game["ppo" if autonomous else "astra"]:
            raise ValueError("replay changed the final rank")
        if not autonomous and player.history.get(i, []) != game["moves"]:
            raise ValueError("replay changed an Astra choice")
    return [r for i in range(len(saved)) for r in roots[i]]


@torch.inference_mode()
def predict(model, states):
    for j in range(0, len(states), 96):
        batch = states[j : j + 96]
        logits, values = model(model._inputs(batch))
        for obs, p, v in zip(
            batch, logits.softmax(-1).tolist(), values.tolist(), strict=True
        ):
            yield p[: len(obs.choices)], v / (len(obs.order) - 1)


class Continuation:
    def __init__(self, game, action, seed):
        self.game = deepcopy(game)
        self.seat = game.turn
        self.random = [Random(seed * 8 + i) for i in range(game.players)]
        self.values = []
        self.game.play(action)

    def next_obs(self):
        # A finishing seat's rank is final even when other players keep going.
        g = self.game
        while self.seat not in g.finished and len(g.choices) == 1:
            g.play(0)
        if self.seat in g.finished:
            return None
        return g.observe(g.turn)

    def step(self, probs, value):
        seat = self.game.turn
        if seat == self.seat:
            self.values.append(value)
        self.game.play(self.random[seat].choices(range(len(probs)), probs)[0])

    def rank(self):
        return self.game.finished.index(self.seat) + 1


def finish(model, paths):
    """Share inference for identical observations, never random action draws."""
    active = paths
    while active:
        by_state = defaultdict(list)
        for path in active:
            o = path.next_obs()
            if o is not None:
                by_state[o].append(path)
        active = []
        for group, pred in zip(
            by_state.values(), predict(model, list(by_state)), strict=True
        ):
            for path in group:
                path.step(*pred)
                active.append(path)


def evaluate(model, root, prediction, draws, offset=0):
    probs, value = prediction
    mode = max(range(len(probs)), key=probs.__getitem__)
    # Sample a fresh PPO first action independently of all continuation draws.
    # Reuse the same trajectory if two arms make the same first choice.
    trials = []
    for j in range(offset, offset + draws):
        seed = 2**42 + root.deal * 2**26 + root.turn * 2**16 + j
        ppo = Random(seed ^ 2**57).choices(range(len(probs)), probs)[0]
        paths = {
            a: Continuation(root.game, a, seed)
            for a in dict.fromkeys([root.action, mode, ppo])
        }
        trials.append((paths, ppo))
    finish(model, [path for paths, _ in trials for path in paths.values()])
    return {
        "deal": root.deal,
        "turn": root.turn,
        "astra": name(root.obs.choices[root.action]),
        "mode": name(root.obs.choices[mode]),
        "p_astra": probs[root.action],
        "p_mode": probs[mode],
        "value": value,
        "trials": [
            {
                "astra": paths[root.action].rank(),
                "mode": paths[mode].rank(),
                "ppo": paths[a].rank(),
                "ppo_action": name(root.obs.choices[a]),
                "values": [value, *paths[a].values],
            }
            for paths, a in trials
        ],
    }


def run(args):
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    roots = replay(model, args.source)
    predictions = list(predict(model, [r.obs for r in roots]))
    print(
        "decisions",
        len(roots),
        "different from mode",
        sum(
            r.action != p.index(max(p))
            for r, (p, _) in zip(roots, predictions, strict=True)
        ),
        flush=True,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f"draws-{args.offset}-{args.draws}.jsonl"
    done = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    with path.open("a") as f:
        for j, (root, pred) in enumerate(zip(roots, predictions, strict=True)):
            if j < len(done):
                r = done[j]
                if (r["deal"], r["turn"], r["astra"], r["value"]) != (
                    root.deal,
                    root.turn,
                    name(root.obs.choices[root.action]),
                    pred[1],
                ):
                    raise ValueError("cannot resume a mismatched replay")
                continue
            row = evaluate(model, root, pred, args.draws, args.offset)
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if (j + 1) % 10 == 0 or j + 1 == len(roots):
                print("evaluated", j + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.draws < 1 or args.offset < 0 or args.offset + args.draws > 2**16:
        parser.error("invalid draw range")
    run(args)
