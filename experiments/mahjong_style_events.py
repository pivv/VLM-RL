"""Recover comparable response opportunities and conditional means. Offline labels only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.mahjong_history_archive import read_game
from experiments.mahjong_style_prior import groups
from experiments.mahjong_style_targets import INDEX, TASKS, match_labels


class Opportunities:
    def __init__(self):
        self.points = np.zeros(4)
        self.first = np.zeros(4)
        self.rows = {"accept": [], "push": [], "declare": []}

    def first_ready(self, table, seat, turn, declared):
        self.first[seat] += turn
        # This is the first structural tenpai reached *by the chosen discard*.
        # Riichi on that tile requires menzen, a deposit and four remaining draws.
        if not table.open[seat] and table.wall >= 4 and table.scores[seat] >= 10:
            self.choice("declare", table, seat, declared)

    def choice(self, name, table, seat, label, offer=None):
        # Exclude the focal seat's riichi flag, tile, river and ippatsu. Its own
        # discard has already been observed when checking the tenpai condition.
        others = [(seat + i) % 4 for i in range(1, 4)]
        diffs = [(table.scores[seat] - table.scores[o]) / 100 for o in others]
        row = [
            seat,
            label,
            table.index,
            table.index >= 7,
            table.honba,
            table.sticks,
            table.dealer == seat,
            table.scores[seat] / 100,
            *diffs,
            sum(d < 0 for d in diffs),
            table.wall,
            table.wall**2,
            table.open[seat],
            *(table.open[o] for o in others),
            *(table.ready[o] >= 0 for o in others),
        ]
        if offer is not None:
            source, face = offer
            row.extend(
                (
                    (seat - source) % 4 == 1,
                    table.remaining[face],
                    table.dora.count(face),
                )
            )
            row.extend(face == i for i in range(34))
        self.rows[name].append(row)


def chunk(args):
    path, entries = args
    with path.open("rb") as src:
        out = []
        for i, key in entries:
            audit = Opportunities()
            counts = match_labels(read_game(src, key), audit=audit)
            out.append((i, counts, audit))
        return out


def extract(directory, workers, size, output):
    from experiments.mahjong_style_pretrain import select_games

    splits, _ = groups(directory)
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, entries in splits.items():
            indices = select_games(len(entries), size if split == "fit" else 0)
            keys = [entries[i // 4][2] for i in indices[::4]]
            jobs = [
                (directory / "games.bin", list(enumerate(keys[i : i + 16], i)))
                for i in range(0, len(keys), 16)
            ]
            rows = {k: [] for k in Opportunities().rows}
            means = []
            with np.load(directory / f"outcomes-{split}.npz", allow_pickle=False) as d:
                if not d["probe_only"] or tuple(d["tasks"]) != TASKS:
                    raise ValueError("unexpected labels")
                expected = d["counts"][indices[::4] // 4]
            for block in pool.map(chunk, jobs):
                for i, counts, a in block:
                    if not np.array_equal(counts, expected[i]):
                        raise ValueError(f"changed match labels in {split} {i}")
                    means.extend(zip(a.points, a.first, strict=True))
                    for name, group in a.rows.items():
                        rows[name].extend([[4 * i + s, *row] for s, *row in group])
                if len(means) % 1024 == 0:
                    print(split, len(means) // 4, flush=True)
            values = {k: np.asarray(v, np.float32) for k, v in rows.items()}
            for name in ("accept", "push"):
                ids, y = values[name].T[:2]
                for side, weights in enumerate((y, None)):
                    observed = np.bincount(
                        ids.astype(int), weights=weights, minlength=len(indices)
                    )
                    if not np.array_equal(
                        observed, expected[:, side, :, INDEX[name]].flatten()
                    ):
                        raise ValueError("event totals not aligned")
            np.savez(
                output / f"events-{split}.npz",
                **values,
                means=means,
                indices=indices,
                keys=keys,
                probe_only=True,
            )
            print(split, {k: v.shape for k, v in values.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--size", type=int, default=1171)
    extract(**vars(p.parse_args()))
