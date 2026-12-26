"""Compare initial and continued waits on identical held-out web AI decisions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_aux_replay import expand
from experiments.mahjong_belief_probe import replay
from experiments.mahjong_mixed import load
from experiments.mahjong_replay_pages import packed_state
from play.mahjong.model import CHECKPOINTS
from vlm_rl.envs.mahjong.policy import KINDS


def replay_exposure(buffer):
    """Count labelled observations in the saved FIFO, before replay sampling."""
    data = buffer["packed"].numpy()
    counts = Counter()
    offset = 0
    for length in buffer["packed_lengths"].tolist():
        row = expand(data[offset : offset + length].tobytes())
        offset += length
        counts["rows"] += 1
        if row.defense is None:
            continue
        counts["discard_decisions"] += 1
        ready = row.defense[:3, 0] == 1
        labelled = row.defense[:3, 1:35] >= 0
        if (labelled != ready[:, None]).any():
            raise ValueError("wait mask does not match current tenpai")
        counts["ready_seats"] += int(ready.sum())
        for j in np.flatnonzero(row.obs.state[5:8]):
            t = row.obs.tokens
            actions = t[t[:, 5] == j + 1, 0]
            declared = np.flatnonzero(actions == KINDS.index("riichi"))
            if len(declared) != 1 or not ready[j]:
                raise ValueError("inconsistent riichi history")
            n = (actions[declared[0] + 1 :] == KINDS.index("discard")).sum()
            counts["riichi_seats"] += 1
            counts["after_" + str(min(int(n), 5))] += 1
    return counts


class Timeline:
    """Record wait runs by hand and target, with a separate view per observer."""

    def __init__(self, side):
        self.side = side
        self.latest = {}
        self.samples = []

    def advance(self, deal, seat, turn, waits):
        key = deal, seat
        previous, old, start, _ = self.latest.get(key, (-1, (), -1, None))
        if turn == previous:
            return
        if turn != previous + 1:
            raise ValueError("missing discard")
        if not waits:
            stage = "noten"
        elif not old:
            stage = "first" if start < 0 else "regained"
        else:
            stage = "held" if waits == old else "changed"
        if waits and stage != "held":
            start = turn
        self.latest[key] = turn, waits, start, stage

    def observe(self, table, move):
        deal = move["deal"]
        for seat, player in enumerate(table.board.players):
            self.advance(
                deal, seat, len(player.thrown), tuple(sorted(player.waiting_type))
            )
        viewer = table.turn
        if (
            viewer % 2 != self.side
            or move["forced"]
            or table.choices[0].kind != "discard"
        ):
            return
        for offset in (1, 2, 3):
            target = (viewer + offset) % 4
            turn, waits, start, stage = self.latest[deal, target]
            safe = table.board.acquire_player_furiten_info(
                target, use_temp_furiten=True
            )
            self.samples.append(
                ((deal, viewer, target, start), stage, turn, waits, safe)
            )

    def groups(self, labels, active):
        groups = defaultdict(list)
        runs = defaultdict(list)
        for i, ((deal, viewer, target, start), stage, turn, waits, _) in enumerate(
            self.samples
        ):
            if tuple(np.flatnonzero(labels[i, 1:] == 1)) != waits:
                raise ValueError("timeline and structural wait labels disagree")
            if not waits:
                continue
            status = "unannounced" if active[i] else "riichi"
            groups[status + "_" + stage].append(i)
            runs[deal, viewer, target, start, status].append(i)
        # Require the same wait, observer and riichi status throughout a pair.
        for (*_, status), run in runs.items():
            a, b = run[0], run[-1]
            if (
                self.samples[a][1] == "first"
                and self.samples[a][2] < self.samples[b][2]
            ):
                groups[status + "_paired_first"].append(a)
                groups[status + "_paired_last"].append(b)
        return groups


def hits(waits, probabilities, safe):
    """Top-k inclusion. A publicly safe face can still be a structural wait."""
    raw = np.argsort(-probabilities, axis=1)
    filtered = np.argsort(-np.where(safe, -1.0, probabilities), axis=1)
    result = {}
    for name, order in (("raw", raw), ("safe_filtered", filtered)):
        match = np.take_along_axis(waits, order, axis=1)
        for k in (1, 5):
            result[f"{name}_top{k}"] = int(match[:, :k].any(1).sum())
    return result


@torch.inference_mode()
def measure(folder, checkpoint, pairs):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["web"] != list(CHECKPOINTS[:3]) or not 1 <= pairs <= cfg["pairs"]:
        raise ValueError("expected paired web matches and a valid sample size")
    model = load(checkpoint)
    total = defaultdict(Counter)
    end = cfg["start"] + cfg["pairs"]
    for seed in range(end - pairs, end):
        for side in (0, 1):
            timeline = Timeline(side)
            obs, y, active, _, web, _, _ = replay(
                folder, seed, side, 1, inspect_move=timeline.observe
            )
            labels = y[:, :3, :35].reshape(-1, 35)
            groups = timeline.groups(labels, active[:, 1:].ravel())
            safe = np.array([s[-1] for s in timeline.samples], dtype=bool)
            parts = []
            for i in range(0, len(obs), 64):
                x = model._inputs(obs[i : i + 64])
                pred = model(x, actor_only=True, predictions=True)[2]
                parts.append(pred[:, :, :35].sigmoid().cpu().numpy())
            for name, values in (("ppo", np.concatenate(parts)), ("web", web)):
                p = values.reshape(-1, 35)[:, 1:]
                for group, ix in groups.items():
                    stats = total[group]
                    if name == "ppo":
                        stats["n"] += len(ix)
                    counts = hits(labels[ix, 1:] == 1, p[ix], safe[ix])
                    stats.update({name + "_" + k: v for k, v in counts.items()})
    return {
        g: {k: n if k == "n" else n / c["n"] for k, n in c.items()}
        for g, c in total.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pairs", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {"pairs": args.pairs, "checkpoint": str(args.checkpoint)}
    replay_state = torch.load(
        args.checkpoint, weights_only=True, map_location="cpu"
    ).get("aux_replay", {})
    replay_state = packed_state(replay_state, args.checkpoint.parent)
    if "packed" in replay_state:
        result["final_replay"] = replay_exposure(replay_state)
    result["waits"] = measure(args.folder, args.checkpoint, args.pairs)
    print(json.dumps(result, indent=2, allow_nan=False))
