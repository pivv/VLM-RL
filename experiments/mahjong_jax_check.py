"""Replay independent native hands in the local Tenhou engine. No policy needed."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from experiments.mahjong_mahjax import (
    ABORT,
    PASS,
    RIICHI,
    RON,
    TSUMO,
    discard_id,
    meld,
    tile,
)
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.game import MahjongGame


def physical(deck):
    """Allocate interchangeable copy numbers. Keep exact red fives."""
    by_face = [[] for _ in range(37)]
    for t in range(136):
        by_face[tile(t)].append(t)
    if len(deck) != 136 or any(not 0 <= t < 37 for t in deck):
        raise ValueError("invalid wall")
    if list(map(len, by_face)) != np.bincount(deck, minlength=37).tolist():
        raise ValueError("wall lost a tile or red five")
    return [by_face[f].pop() for f in deck]


class WallGame(MahjongGame):
    """Same rules, explicit physical dead wall from a native MahJax deal."""

    def __init__(self, deck, dealer):
        super().__init__(169, seed=0)
        self.mahjong_tiles = np.asarray(physical(deck))
        self.hidden = set(range(84)) - {9}
        self.dealer = dealer
        self.position = 83

    def post_process_event(self, board, event):
        wall = self.mahjong_tiles
        if event[0] == "init":
            hands = np.array(wall[84:]).reshape(4, 13)
            return (
                "init",
                False,
                [int(wall[9])],
                np.roll(hands, -self.dealer, 0).tolist(),
                *(None,) * 7,
            )
        if event[0] == "tuvw":
            if board.players[event[1]].last_rinshan:
                index = 9 + board.num_kan
                self.hidden.remove(index)
                return (*event, int(wall[index]))
            self.hidden.remove(self.position)
            tile_id = int(wall[self.position])
            self.position -= 1
            return (*event, tile_id)
        if event[0] == "dora":
            index = 9 - 2 * len(board.dora_indicators)
            self.hidden.remove(index)
            return (*event, int(wall[index]))
        if event[0] == "agari":
            return (*event, wall[8::-2][: len(board.dora_indicators)].tolist())
        return super().post_process_event(board, event)

    def shuffle_future(self, wall, rng):
        # Draws go backwards. A contiguous suffix would shuffle known tiles.
        indices = sorted(self.hidden)
        tiles = wall[indices].copy()
        rng.shuffle(tiles)
        wall[indices] = tiles


def new_table(deck, dealer):
    class Replay(Table):
        def deal(self):
            if self._state.game.__class__ is MahjongGame:
                self._state.game = WallGame(deck, dealer)
            super().deal()

    return Replay((), 0, 169)


def code(ob, choice):
    if choice.kind == "discard":
        return discard_id(ob, choice.tiles[0])
    special = {"ron": RON, "tsumo": TSUMO, "yao9": ABORT, "riichi": RIICHI}
    if choice.kind in special:
        return special[choice.kind]
    called = next((x for x in choice.tiles if x not in ob.hand), None)
    return meld(choice.kind, choice.tiles, called)


def options(t, declaring=False):
    """Translate the local sequence of optional offers into one native mask.

    Each value is the number of local passes followed by the chosen index.
    Riichi itself doesn't step the local engine until its discard is known.
    """
    result = {}
    seat = t.turn
    if t.choices[0].kind == "pass" and t.choices[1].kind == "ron":
        return {RON: (0, 1), PASS: (1, None)}
    probe = t
    passes = 0
    # Passing chi can give the same seat the next draw. That starts a new
    # decision even though the acting seat has not changed.
    while (
        probe.phase == "play"
        and probe.turn == seat
        and probe.observation.remaining == t.observation.remaining
    ):
        if probe.choices[0].kind == "discard":
            for i, c in enumerate(probe.choices):
                if declaring:
                    if c.kind == "riichi":
                        result[discard_id(probe.observation, c.tiles[0])] = (passes, i)
                else:
                    result[code(probe.observation, c)] = (passes, i)
            return result
        if not declaring:
            for i, c in enumerate(probe.choices[1:], 1):
                result[code(probe.observation, c)] = (passes, i)
        if not passes:
            probe = deepcopy(t)
        probe.play(0)
        passes += 1
    result[PASS] = (passes, None)
    return result


def compare(data, lane, counts):
    full = str(data.get("mode", "single")) == "half"
    dealer = int(data["dealer"][lane])
    t = new_table(data["deck"][lane], dealer)
    declared = False
    for i in range(len(data["seat"])):

        def get(k, i=i):
            return data[k][i, lane]

        def difference(key, local, other, i=i):
            return {
                "lane": lane,
                "step": i,
                "kind": key,
                "local": local,
                "native": other,
            }

        if t.phase == "round":
            t._state.game = WallGame(get("wall"), dealer)
            t.deal()
        if "round" in data:
            local = [t.round, t.honba, t.observation.sticks]
            state = [int(get(k)) for k in ("round", "honba", "sticks")]
            if local[:2] != state[:2]:
                return difference("round", local, state)
            # Riichi deposits can be pending while a player answers ron.
            if t.choices[0].kind == "discard" and not declared and local[2] != state[2]:
                return difference("sticks", local, state)
        seat = (int(get("seat")) - dealer) % 4
        if t.phase != "play" or seat != t.turn:
            return difference("turn", t.turn, seat)
        for s, player in enumerate(t.board.players):
            local = np.bincount([tile(x) for x in player.hand], minlength=37)
            other = get("hand")[(s + dealer) % 4]
            if not np.array_equal(local, other):
                return difference("hand", local.tolist(), other.tolist())
        if t.observation.remaining != get("remaining"):
            return difference(
                "remaining", t.observation.remaining, int(get("remaining"))
            )
        dora = [tile(x) for x in t.observation.indicators]
        native = [int(x) for x in get("dora") if x >= 0]
        if dora != native:
            return difference("dora", dora, native)
        available = options(t, declared)
        expected = np.flatnonzero(get("legal")).tolist()
        if sorted(available) != expected:
            return difference("legal", sorted(available), expected)
        a = int(get("action"))
        counts["decisions"] += 1
        counts[str(a)] += 1
        if a == RIICHI:
            declared = True
            continue
        passes, index = available[a]
        for _ in range(passes):
            t.play(0)
        if index is not None:
            t.play(index)
        declared = False
        if bool(get("done")) != (t.phase == "end" if full else t.phase != "play"):
            return difference("termination", t.phase, bool(get("done")))
        if t.phase != "play":
            delta = ((np.roll(get("scores"), -dealer).astype(int) - 250) * 100).tolist()
            if full and get("done"):
                local_delta = [round(x * 1000) for x in t.result["points"]]
            else:
                local_delta = [score - 25000 for score in t.scores()]
            if delta != local_delta:
                return difference("settlement", local_delta, delta)
            total = np.roll(data["rewards"][: i + 1, lane].sum(0), -dealer) * 100
            if not np.allclose(total, delta):
                return difference("reward", delta, total.tolist())
            counts["outcome." + (t.result["draw"] or t.result["wins"][0]["kind"])] += 1
        if get("done"):
            return None
    return difference("incomplete", t.phase, False)


def audit(data):
    counts = Counter()
    errors = []
    for lane in range(len(data["dealer"])):
        error = compare(data, lane, counts)
        if error:
            errors.append(error)
    return {
        "seed": int(data["seed"]),
        "mode": str(data.get("mode", "single")),
        "games": len(data["dealer"]),
        "matched": len(data["dealer"]) - len(errors),
        "first_errors": errors,
        "counts": dict(counts),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    with np.load(args.traces, allow_pickle=False) as file:
        report = audit(dict(file))
    args.out.write_text(json.dumps(report, indent=2, default=int) + "\n")
    print(
        report["matched"],
        "/",
        report["games"],
        Counter(r["kind"] for r in report["first_errors"]),
    )
    if report["first_errors"]:
        raise SystemExit(1)
