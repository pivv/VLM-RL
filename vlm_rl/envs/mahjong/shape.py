"""Visible hand distances. No hand recommendations, wall samples or learned labels."""

from functools import cache, lru_cache

import numpy as np

from .constants import PAD_HAND
from .hands import ORPHANS
from .wt_batch import prepared

# Index 2*m+p denotes a target with m concealed melds and p pairs (0 or 1).
# Splitting a target over two disjoint groups cannot create two pairs.
SPLITS = tuple(
    tuple((j, i - j) for j in range(i + 1) if i % 2 or not j % 2) for i in range(10)
)
FEATURES = 6


@cache
def _targets(width):
    """Generate the legal local histogram shapes from runs, triplets and pairs."""
    eye = np.eye(width, dtype=np.int8)
    melds = list(3 * eye)
    if width == 9:
        melds += [eye[i : i + 3].sum(axis=0, dtype=np.int8) for i in range(7)]
    groups = [np.zeros((1, width), dtype=np.int8), 2 * eye]
    for i in range(2, 10):
        candidates = np.concatenate([groups[i - 2] + meld for meld in melds])
        groups.append(np.unique(candidates[(candidates <= 4).all(axis=1)], axis=0))
    return groups


@lru_cache(maxsize=65536)
def _local(group):
    """Minimum missing tiles, and union of useful draws for all tied shapes."""
    counts = np.asarray(group, dtype=np.int8)
    out = []
    for shapes in _targets(len(group)):
        missing = np.maximum(shapes - counts, 0)
        distance = missing.sum(axis=1, dtype=np.int16)
        best = distance.min()
        useful = (missing[distance == best] > 0).any(axis=0)
        out.append((int(best), sum(1 << i for i, ok in enumerate(useful) if ok)))
    return tuple(out)


def _join(left, right, shift, index):
    best, mask = 99, 0
    for i, j in SPLITS[index]:
        a, b = left[i], right[j]
        distance = a[0] + b[0]
        if distance < best:
            best, mask = distance, 0
        if distance == best:
            mask |= a[1] | (b[1] << shift)
    return best, mask


@lru_cache(maxsize=65536)
def _half(first, second):
    left, right = _local(first), _local(second)
    return tuple(_join(left, right, 9, i) for i in range(10))


def distance(counts, *, standard_only=False):
    """Return shanten and a 34-bit improving-draw mask after a discard.

    counts covers only the concealed 1, 4, 7, 10 or 13 tiles. Like structural
    waits, this ignores yaku, furiten and availability in other hands.
    """
    counts = tuple(counts)
    batch = prepared()
    if batch is not None and counts in batch.shape:
        value = int(batch.results[batch.shape[counts], 0 if standard_only else 1])
        return (
            ((value >> 34) - 1, value & ((1 << 34) - 1))
            if value >> 34 < 99
            else (-1, 0)
        )
    n = sum(counts)
    if len(counts) != 34 or n not in (1, 4, 7, 10, 13):
        raise ValueError("expected 34 face counts after discard")
    left = _half(counts[:9], counts[9:18])
    right = _half(counts[18:27], counts[27:])
    missing, mask = _join(left, right, 18, 2 * (n // 3) + 1)
    best = missing - 1
    if n == 13 and not standard_only:
        distinct = 34 - counts.count(0)
        pairs = 6 - (distinct - counts.count(1)) + max(0, 7 - distinct)
        if pairs <= best:
            if pairs < best:
                best, mask = pairs, 0
            mask |= sum(
                1 << i
                for i, c in enumerate(counts)
                if c == 1 or (c == 0 and distinct < 7)
            )
        duplicate = any(counts[i] >= 2 for i in ORPHANS)
        orphans = sum(counts[i] == 0 for i in ORPHANS) - duplicate
        if orphans <= best:
            if orphans < best:
                best, mask = orphans, 0
            mask |= sum(1 << i for i in ORPHANS if not duplicate or not counts[i])
    return best, mask


def _available(mask, seen):
    kinds = copies = 0
    while mask:
        bit = mask & -mask
        mask ^= bit
        left = 4 - seen[bit.bit_length() - 1]
        kinds += left > 0
        copies += left
    return kinds, copies


def hand_features(obs, state):
    """Per physical hand token. The discarded tile stays visible in the river."""
    result = np.zeros((PAD_HAND, FEATURES), np.float32)
    counts = (state[20:54] * 4).astype(int).tolist()
    seen = (state[54:88] * 4).astype(int).tolist()
    if obs.choices[0].kind != "discard":
        return result
    by_face = {}
    batch = prepared()
    if (
        batch is not None
        and id(obs) in batch.discard_rows
        and batch.visible[id(obs)] == tuple(seen)
    ):
        # Synthetic views can omit public events. Only reuse the reduction
        # when the hand token and the structural preview see identical copies.
        from .yaku_distance import IMPROVING, SHANTEN

        for face, i in batch.discard_rows[id(obs)].items():
            row = batch.outcomes[i]
            by_face[face] = (
                int(row[SHANTEN]),
                int(row[IMPROVING]),
                int(row[IMPROVING + 1]),
            )
    else:
        for choice in obs.choices:
            face = choice.tiles[0] // 4
            if face not in by_face:
                counts[face] -= 1
                shanten, mask = distance(counts)
                counts[face] += 1
                by_face[face] = shanten, *_available(mask, seen)
    best = min(s for s, _, _ in by_face.values())
    most = max(c for s, _, c in by_face.values() if s == best)
    for i, tile in enumerate(obs.hand):
        if tile // 4 in by_face:
            s, k, c = by_face[tile // 4]
            result[i] = (
                s / 3,
                s - best,
                s == 0,
                k / 10,
                c / 32,
                (c - most) / max(1, most) if s == best else 0,
            )
    return result
