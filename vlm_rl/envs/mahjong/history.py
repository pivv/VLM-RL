"""Bounded public evidence from completed hands, indexed by player, not wind."""

import numpy as np

WINDOW = 16
FEATURES = 12
SeatHistory = tuple[tuple[int, ...], ...]
Histories = tuple[SeatHistory, ...]
EMPTY: Histories = ((), (), (), ())


def finish_hand(previous: Histories, moves) -> Histories:
    """Summarize once on settlement. Only the public event stream is available."""
    if not moves:
        return previous
    rows = [[0] * FEATURES for _ in range(4)]
    rivers = [set() for _ in rows]
    declared = set()
    for m in moves:
        s = m.seat
        row = rows[s]
        if m.kind in ("discard", "riichi"):
            face = m.tiles[0] // 4
            row[0] += 1
            if s not in declared:
                # Exclude forced discards after one's own declaration.
                row[1] += 1
                row[2] += m.drawn
                row[3] += face >= 27
                row[4] += face < 27 and face % 9 in (0, 8)
                if declared:
                    row[5] += 1
                    row[6] += all(face in rivers[p] for p in declared)
            rivers[s].add(face)
            if m.kind == "riichi":
                declared.add(s)
                row[7] = row[0]
        elif m.kind in ("chi", "pon", "daiminkan", "ankan", "chakan"):
            row[8 if m.kind == "chi" else 9 if m.kind == "pon" else 10] += 1
            if m.kind in ("chi", "pon", "daiminkan") and not row[11]:
                row[11] = row[0] + 1
    # Newest first. Empty rounds for a player carry no behavioral evidence.
    return tuple(
        (tuple(row), *past[: WINDOW - 1]) if any(row) else past
        for row, past in zip(rows, previous, strict=True)
    )


def relative_history(obs, *, include_self=False):
    seats = range(0 if include_self else 1, 4)
    rows = np.zeros((len(seats), WINDOW, FEATURES), np.uint8)
    for i, offset in enumerate(seats):
        past = obs.previous[(obs.seat + offset) % 4]
        if past:
            rows[i, : len(past)] = past
    return rows
