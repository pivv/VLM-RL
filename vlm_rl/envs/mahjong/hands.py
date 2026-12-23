"""Exact waits for concealed tile counts, including hands shortened by calls."""

from functools import lru_cache

ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
OFFSETS = (0, 9, 18, 27)


def _change(group, index, delta):
    return group[:index] + (group[index] + delta,) + group[index + 1 :]


@lru_cache(maxsize=65536)
def _melds(group):
    """Remove the lowest remaining tile as a triplet or the start of a run."""
    for i, n in enumerate(group):
        if not n:
            continue
        if n >= 3 and _melds(_change(group, i, -3)):
            return True
        if i > 6 or not (group[i + 1] and group[i + 2]):
            return False
        return _melds(
            group[:i] + (n - 1, group[i + 1] - 1, group[i + 2] - 1) + group[i + 3 :]
        )
    return True


@lru_cache(maxsize=65536)
def _pairs(group):
    """Return number of pairs in a legal block (0 or 1), or -1 if incomplete."""
    if len(group) == 7:  # Honors have no sequences.
        pairs = group.count(2)
        if pairs > 1 or 1 in group or 4 in group:
            return -1
        return pairs
    residue = sum(group) % 3
    if residue == 0 and _melds(group):
        return 0
    if residue == 2 and any(
        n >= 2 and _melds(_change(group, i, -2)) for i, n in enumerate(group)
    ):
        return 1
    return -1


def _blocks(counts):
    return tuple(counts[i : i + 9] for i in OFFSETS)


def is_win(counts):
    """Input is the 34 counts of a legal 2, 5, 8, 11 or 14 tile hand."""
    counts = tuple(map(int, counts))
    if sum(counts) == 14 and (
        counts.count(2) == 7
        or all(counts[i] for i in ORPHANS)
        and sum(counts[i] for i in ORPHANS) == 14
    ):
        return True
    pairs = tuple(map(_pairs, _blocks(counts)))
    return -1 not in pairs and sum(pairs) == 1


@lru_cache(maxsize=32768)
def _completions(group, required):
    return tuple(
        i
        for i, n in enumerate(group)
        if n < 4 and _pairs(_change(group, i, 1)) == required
    )


def waits(counts, multiple_return=True):
    """Only change one suit. Cache per-suit completions across unrelated hands."""
    counts = tuple(map(int, counts))
    if sum(counts) == 13 and sum(counts[i] for i in ORPHANS) == 13:
        missing = [i for i in ORPHANS if not counts[i]]
        if not missing:
            # The reference returns all thirteen even for a first-wait query.
            return list(ORPHANS)
        if len(missing) == 1:
            return missing
    found = set()
    if counts.count(2) == 6 and counts.count(1) == 1:
        found.add(counts.index(1))

    blocks = _blocks(counts)
    pairs = tuple(map(_pairs, blocks))
    for i, group in enumerate(blocks):
        other = pairs[:i] + pairs[i + 1 :]
        if -1 in other or sum(other) > 1:
            continue
        found.update(OFFSETS[i] + j for j in _completions(group, 1 - sum(other)))
    result = sorted(found)
    return result if multiple_return else result[:1]
