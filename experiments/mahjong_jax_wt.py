"""Checked, batched native hanchans for the PyTorch WT collector.

MahJax owns the deal and the batch of rule states. The local event projection
preserves WT's physical tile identities, per-offer log probabilities, hidden
training labels and PRISM snapshots. Never turn a mismatch into a PPO example.
"""

from collections import Counter
from contextlib import contextmanager
from multiprocessing import Pipe
from subprocess import Popen
from time import perf_counter

import numpy as np

from experiments.mahjong_jax_check import WallGame, code, new_table
from experiments.mahjong_mahjax import PASS, RIICHI, discard_id, tile


@contextmanager
def native_tables(platform):
    if platform not in ("cpu", "gpu"):
        raise ValueError("Expected cpu or gpu")
    parent, child = Pipe()
    with (
        parent,
        child,
        Popen(
            [
                "bash",
                "scripts/mahjong_jax.sh",
                platform,
                "wt-worker",
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
        ) as process,
    ):
        child.close()
        try:
            print("MahJax device", parent.recv(), flush=True)
            yield Batch(parent)
        except EOFError as exc:
            raise RuntimeError(
                "MahJax worker exited. Check its device and stderr."
            ) from exc
        finally:
            if process.poll() is None:
                try:
                    parent.send(None)
                except BrokenPipeError:
                    pass
            parent.close()


def exchange(value):
    """Exchange man/pin for both red-five actions, ordinary discards and kans."""
    if 0 <= value < 18:
        return (value + 9) % 18
    if value in (34, 35):
        return 69 - value
    if 37 <= value < 55:
        return 37 + (value - 37 + 9) % 18
    return value


class Batch:
    def __init__(self, pipe):
        self.pipe = pipe

    def _request(self, kind, data):
        start = perf_counter()
        self.pipe.send((kind, data))
        self.frame = self.pipe.recv()
        self.stats["jax_seconds"] += perf_counter() - start

    def reset(self, seeds, mirror):
        self.lanes = {seed: i for i, seed in enumerate(seeds)}
        self.swap = [mirror(seed) for seed in seeds]
        self.stats = Counter()
        self.pending = {}
        self._request("reset", list(seeds))
        self.dealer = self.frame["seat"].astype(int)
        self.tables = {
            seed: new_table(self.deck(i), int(self.dealer[i]))
            for seed, i in self.lanes.items()
        }
        for seed, t in self.tables.items():
            self.check(seed, t)

    def deck(self, i):
        deck = self.frame["deck"][i].tolist()
        return [exchange(t) for t in deck] if self.swap[i] else deck

    def check(self, seed, t):
        i, f = self.lanes[seed], self.frame
        dealer = int(self.dealer[i])

        def require(ok, name):
            if not ok:
                raise ValueError(
                    f"MahJax mismatch seed={seed} round={t.round} field={name}"
                )

        require(bool(f["done"][i]) == (t.phase == "end"), "termination")
        if t.phase != "play":
            delta = (np.roll(f["scores"][i], -dealer).astype(int) - 250) * 100
            expected = (
                [round(x * 1000) for x in t.result["points"]]
                if t.phase == "end"
                else [x - 25000 for x in t.scores()]
            )
            require(delta.tolist() == expected, "settlement")
            self.stats["jax_rounds"] += 1
            if t.phase == "end":
                return
            t._state.game = WallGame(self.deck(i), dealer)
            t.deal()
        o = t.observation
        require((int(f["seat"][i]) - dealer) % 4 == t.turn, "seat")
        require((t.round, t.honba) == (f["round"][i], f["honba"][i]), "round")
        require(o.remaining == f["remaining"][i], "remaining")
        convert = exchange if self.swap[i] else int
        require(
            [convert(tile(x)) for x in o.indicators]
            == [int(x) for x in f["dora"][i] if x >= 0],
            "indicators",
        )
        hand = np.bincount([convert(tile(x)) for x in o.hand], minlength=37)
        require(np.array_equal(hand, f["hand"][i]), "hand")

    def play(self, seed, t, index):
        """Accumulate one local decision per live lane before a batched step."""
        i = self.lanes[seed]
        if i in self.pending or self.tables[seed] is not t:
            raise ValueError("Unexpected table or duplicate decision")
        o = t.observation
        choice = t.choices[index]
        next_id = -1
        if choice.kind == "pass":
            native = PASS
        else:
            native = code(o, choice)
            if native == RIICHI:
                next_id = discard_id(o, choice.tiles[0])
        t.play(index)
        # MahJax combines optional offers with the following discard. A ron
        # response is always a separate decision, even if a pon follows it.
        if (
            native == PASS
            and o.choices[1].kind != "ron"
            and t.phase == "play"
            and t.turn == o.seat
            and o.remaining == t.observation.remaining
        ):
            native = -1
        if self.swap[i]:
            native, next_id = exchange(native), exchange(next_id)
        self.pending[i] = (seed, t, native, next_id)

    def advance(self):
        """Idle lanes retain state and RNG through local passes and riichi."""
        if not self.pending:
            return
        deal = any(t.phase == "round" for _, t, _, _ in self.pending.values())
        for column in (2, 3):
            actions = [-1] * len(self.lanes)
            for i, row in self.pending.items():
                a = row[column]
                if a != -1 and not self.frame["legal"][i, a]:
                    raise ValueError(
                        f"Illegal action {a} on native table seed={row[0]}"
                    )
                actions[i] = a
            size = sum(a >= 0 for a in actions)
            if not size:
                continue
            self._request("step", (actions, deal))
            self.stats["jax_steps"] += size
            self.stats["jax_batches"] += 1
        for seed, t, action, _ in self.pending.values():
            if action != -1:
                self.check(seed, t)
        self.pending.clear()
