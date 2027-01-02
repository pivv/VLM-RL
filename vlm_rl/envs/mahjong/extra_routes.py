"""T's extra structural routes. No weights, wall simulation or opponent tiles.

Extended MIT source from https://github.com/nanomena/mikiri/tree/v2613/src/mikiri/riichi. Build in a private temporary directory once per encoding process.
"""

import ctypes
import os
import subprocess
import tempfile
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from .hands import ORPHANS
from .wt_batch import prepared

# Mikiri's other families already have dedicated inputs in S.
FAMILIES = (
    "pinfu",
    "outside",
    "ittsu",
    "sanshoku_doujun",
    "sanshoku_doukou",
    "peikou",
    "sanankou",
    "shousangen",
    "yakuman",
)
COLUMNS = (4, 8, 9, 10, 11, 12, 13, 14, 15)
OUTSIDE = FAMILIES.index("outside")
# Shousangen is already in FAMILIES. The first eight packed flags follow
# these subtypes, then three flush families in physical suit order.
SUBTYPES = (
    "chanta",
    "junchan",
    "honroutou_or_chinroutou",
    "iipeiko",
    "ryanpeikou",
    "daisangen",
    "shousuushi",
    "daisuushi",
)
DETAILS = (*SUBTYPES, "flush_m", "flush_p", "flush_s")
RAW_WIDTH = 16 + len(SUBTYPES)


def _outside_pairs(counts):
    """Honroutou via seven pairs, outside of the native four-set DP."""
    # A seven-pair hand needs seven distinct faces. Keep at most six
    # honors so that an all-honor yakuman is not our only completion.
    tiles = [counts[i] for i in ORPHANS]
    tiles.remove(min(tiles[6:]))
    return 13 - min(7, sum(n > 0 for n in tiles)) - min(7, sum(n > 1 for n in tiles))


@cache
def _bridge():
    root = Path(__file__).with_name("native")
    with tempfile.TemporaryDirectory(prefix="mahjong-dp-") as tmp:
        target = Path(tmp) / "routes.so"
        try:
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-I",
                    root,
                    root / "distance_bridge.cpp",
                    root / "mikiri/riichi/dp_distance.cpp",
                    "-o",
                    target,
                ],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError(
                "Mahjong T requires a C++17 compiler (CXX or c++)"
            ) from e
        lib = ctypes.CDLL(str(target))
        fn = lib.hand_distances
    array = np.ctypeslib.ndpointer
    fn.argtypes = [
        array(np.int32, shape=(34,), flags="C_CONTIGUOUS"),
        array(np.uint16, shape=(4,), flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        array(np.int8, shape=(35, RAW_WIDTH), flags="C_CONTIGUOUS"),
    ]
    fn.restype = ctypes.c_int
    lib.switch_waits.argtypes = [
        array(np.int32, shape=(34,), flags="C_CONTIGUOUS"),
        ctypes.c_uint64,
        array(np.uint64, shape=(34, 34), flags="C_CONTIGUOUS"),
    ]
    lib.switch_waits.restype = None
    return lib


def switch_waits(hand, draws):
    """Index by possible next draw and next discard. Used only during encoding."""
    out = np.zeros((34, 34), np.uint64)
    _bridge().switch_waits(np.asarray(hand, dtype=np.int32), draws, out)
    return out


def pack_melds(melds):
    # The structural calculation only needs the low end of a chi and whether
    # a kan is closed. A kakan replaces the previously recorded pon.
    packed = []
    for kind, tiles in melds:
        face = min(tiles) // 4
        if kind == "chakan":
            packed = [v for v in packed if v != (75 | face << 7 | 1 << 13)]
        action = {
            "chi": 78,
            "pon": 75,
            "ankan": 37 + face,
            "chakan": 37 + face,
            "daiminkan": 77,
        }[kind]
        packed.append(action | face << 7 | int(kind != "ankan") << 13)
    return tuple(sorted(packed))


def routes(before, packed, seat_wind, round_wind):
    return extended(before, packed, seat_wind, round_wind)[:, : len(FAMILIES)]


def extended(before, packed, seat_wind, round_wind):
    batch = prepared()
    if batch is not None:
        return batch.extra[before, packed, seat_wind, round_wind]
    return _routes(before, packed, seat_wind, round_wind)


@lru_cache(maxsize=8192)
def _routes(before, packed, seat_wind, round_wind):
    """Rows 0..33 describe each discard at 14 tiles, each draw at 13.
    Row 34 describes the unchanged hand (count each set as three).

    0 is one missing tile, 7 includes farther shapes. -1 means incompatible.
    Structural proximity does not guarantee the yaku on a specific winning tile.
    """
    if len(packed) > 4 or sum(before) + 3 * len(packed) not in (13, 14):
        raise ValueError("invalid effective hand size")
    melds = np.full(4, 65535, np.uint16)
    melds[: len(packed)] = packed
    raw = np.empty((35, RAW_WIDTH), np.int8)
    if _bridge().hand_distances(
        np.asarray(before, np.int32), melds, len(packed), seat_wind, round_wind, raw
    ):
        raise ValueError("invalid visible hand or meld")
    return decode(before, packed, raw)


def decode(before, packed, raw):
    cols = raw[:, COLUMNS]
    result = np.where((cols < 0) | (cols == 18), -1, cols % 9 - 1)
    sub = raw[:, 16:]
    detail = np.where((sub <= 0) | (sub == 18), -1, sub - 1)
    if not packed:
        for t in range(35):
            delta = 1 if sum(before) == 13 else -1
            if t != 34 and not 0 <= before[t] + delta <= 4:
                continue
            counts = list(before)
            if t < 34:
                counts[t] += delta
            detail[t, 2] = min(detail[t, 2], _outside_pairs(counts))
        # The target for "outside" includes honroutou. It is the one
        # family here where the native path omits an eligible pairs hand.
        counts = list(before)
        if sum(before) == 13:
            result[34, OUTSIDE] = min(result[34, OUTSIDE], _outside_pairs(counts))
            if result[34, OUTSIDE] > 0:
                for face in ORPHANS:
                    if counts[face] < 4:
                        counts[face] += 1
                        result[face, OUTSIDE] = min(
                            result[face, OUTSIDE], _outside_pairs(counts)
                        )
                        counts[face] -= 1
        else:
            for face, n in enumerate(before):
                if n:
                    counts[face] -= 1
                    result[face, OUTSIDE] = min(
                        result[face, OUTSIDE], _outside_pairs(counts)
                    )
                    counts[face] += 1
    return np.concatenate((result, detail), axis=1)


def pack_details(counts, melds, winds, visible, flushes, *, draws):
    """Companion to wt::tokens. Bit zero stays available for immediate waits."""
    edit = extended(counts, melds, *winds)[:, len(FAMILIES) :]
    packed = np.zeros(34, np.int16)
    packed[: len(SUBTYPES)] = (edit[34].astype(np.int16) + 1) << 12
    if not draws:
        return packed
    closer = (edit[:34] >= 0) & (edit[:34] < edit[34])
    packed |= (closer @ (2 << np.arange(len(SUBTYPES)))).astype(np.int16)
    for s in range(3):
        pair = flushes[2 * s : 2 * s + 2]
        best = min((p.shanten for p in pair if p.shanten >= 0), default=-1)
        if best > 0:
            for p in pair:
                if p.shanten == best:
                    packed |= (((p.improving >> np.arange(34)) & 1) << (9 + s)).astype(
                        np.int16
                    )
    packed[np.asarray(visible) >= 4] &= np.int16(-4096)
    return packed
