"""Measure three-discard labels on verified, recorded PPO vs web matches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong.action_tokens import hit_within
from vlm_rl.envs.mahjong.prospects import visible_tiles
from vlm_rl.envs.mahjong.safety import face_safety
from vlm_rl.envs.mahjong.shape import distance


class Recorded(Table):
    def deal(self):
        super().deal()
        self.timeline = tf.Timeline()
        self.timeline.start(self.board)
        self.calls = [0] * 4
        self.paths = [[] for _ in range(4)]

    def play(self, index):
        seat = self.turn
        kind = self.choices[index].kind
        super().play(index)
        if kind in ("chi", "pon", "daiminkan"):
            self.calls[seat] += 1
        if kind in ("discard", "riichi"):
            p = self.board.players[seat]
            self.paths[seat].append((self.calls[seat], frozenset(p.waiting_type)))
            self.timeline.advance(
                seat, p.waiting_type, declared=kind == "riichi", reached=p.is_reached
            )


def current_draws(view, tile):
    """Measure only what the player can count, with the actual discard fixed."""
    counts = np.bincount([t // 4 for t in view.hand], minlength=34)
    counts[tile // 4] -= 1
    shanten, useful = distance(counts)
    seen = visible_tiles(view)
    copies = np.bincount([t // 4 for t in seen], minlength=34)
    live = sum(4 - int(v) for f, v in enumerate(copies) if useful & (1 << f))
    return shanten, live, 136 - len(seen)


def exposure(files):
    totals = Counter()
    rows = []
    baseline = []
    via_call = []
    for path in files:
        game = json.loads(path.read_bytes())
        match = game["match"]
        side = match["ppo"][0]
        seed = match["seed"]
        table = Recorded((), seed, 169)
        pending = []

        def inspect(t, move, side=side, pending=pending):
            if t.turn % 2 != side or move["forced"] or t.choices[0].kind != "discard":
                return
            key = len(pending)
            t.timeline.record(key, t.turn, True)
            safe = face_safety(t.observation)
            for i, p in enumerate(t.board.players):
                if i != t.turn:
                    totals["structural_faces"] += len(p.waiting_type)
                    totals["removed_faces"] += sum(
                        int(safe[i, f] != 0) for f in p.waiting_type
                    )
            counts = current_draws(t.observation, move["action"][1])
            pending.append((t.timeline, key, t.turn, counts, t.paths[t.turn]))

        result = play_match(
            table,
            seed,
            side,
            game["moves"],
            None,
            None,
            inspect_move=inspect,
            candidate="ppo",
        )
        if json.loads(json.dumps(result, default=int)) != match:
            raise ValueError(f"settlement mismatch in {path}")
        totals.update(matches=1, hands=len(match["rounds"]), decisions=len(pending))
        for timeline, key, seat, counts, history in pending:
            baseline.append(counts)
            pos = timeline.offsets[key][0][seat]
            calls, waits = history[pos - 1]
            later = history[pos : pos + tf.HORIZON]
            via_call.append(
                [
                    (int(n > calls), int(bool(waits) and bool(w) and w != waits))
                    for n, w in later
                ]
                + [(0, 0)] * (tf.HORIZON - len(later))
            )
            for j in range(4):
                i = (seat + j) % 4
                offset = timeline.offsets[key][0][i]
                if offset:
                    ready = timeline.history[i][offset - 1]
                else:
                    ready = timeline.offsets[key][1][i] == tf.STAGES.index("first")
                rows.append((j, ready, *timeline.future(key, i)))

    labels = np.asarray(rows)
    output = {"counts": dict(totals)}
    for group, mask in (
        ("own_after_discard", labels[:, 0] == 0),
        ("opponents", labels[:, 0] != 0),
        ("web_opponents", labels[:, 0] % 2 == 1),
    ):
        output[group] = []
        for h in range(tf.HORIZON):
            x = labels[mask, 2 + h]
            observed = x != tf.ENDED
            prior = labels[mask, 1].astype(bool)
            ready = x == 1
            output[group].append(
                {
                    "horizon": h + 1,
                    "observed": int(observed.sum()),
                    "ended": int((~observed).sum()),
                    "ready": int(ready.sum()),
                    "ready_from_ready": int((prior & ready).sum()),
                    "ready_from_noten": int((~prior & ready).sum()),
                    "stayed_or_regained": float(ready[prior & observed].mean())
                    if (prior & observed).any()
                    else None,
                    "became_ready": float(ready[~prior & observed].mean())
                    if (~prior & observed).any()
                    else None,
                }
            )
    # This is a proxy comparison, not a test that the wall is actually
    # exchangeable. Calls, opponents, changing waits and tactics all matter.
    steps, copies, unseen = torch.tensor(baseline).T
    fixed = hit_within(copies, unseen).numpy()
    selected = labels[labels[:, 0] == 0]
    if not np.array_equal(selected[:, 1], (steps == 0).numpy()):
        raise ValueError("post-discard readiness disagrees with structural distance")
    check = []
    called, changed = np.asarray(via_call).transpose(2, 0, 1).astype(bool)
    for h in range(tf.HORIZON):
        y = selected[:, h + 2]
        mask = (steps.numpy() == 1) & (y != tf.ENDED)
        if mask.any():
            actual = y[mask] == 1
            via = called[:, h]
            ready = (steps.numpy() == 0) & (y == 1)
            after = mask & via
            closed = mask & ~via
            q = fixed[mask, h].astype(float)
            check.append(
                {
                    "horizon": h + 1,
                    "observed": int(mask.sum()),
                    "with_call": int(after.sum()),
                    "ready_with_call": int((y[after] == 1).sum()),
                    "ready_without_call": int((y[closed] == 1).sum()),
                    "ready_both_ends": int(ready.sum()),
                    "changed_wait": int((ready & changed[:, h]).sum()),
                    "changed_wait_with_call": int((ready & changed[:, h] & via).sum()),
                    "fixed_draw_hit": float(q.mean()),
                    "actual_ready": float(actual.mean()),
                    "proxy_brier": float(((q - actual) ** 2).mean()),
                    "constant_brier": float(actual.var()),
                }
            )
    output["one_shanten"] = check
    return output


def training_totals(path):
    """Metrics are per learner decision. Only normal deals are counted."""
    totals = Counter()
    for line in path.read_text().splitlines():
        step = json.loads(line)
        if step.get("kind") != "self_play" or step.get("start") != "normal":
            continue
        for k, v in step.items():
            if k in ("matches", "rounds") or k.startswith(
                ("actions.", "offers.", "calls.", "call_offers.")
            ):
                totals[k] += v
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--training-log", type=Path)
    args = parser.parse_args()
    files = sorted(args.folder.glob("*-[01].json"))
    if not files:
        parser.error("no paired game records")
    report = exposure(files)
    if args.training_log:
        report["training"] = training_totals(args.training_log)
    print(json.dumps(report, indent=2))
