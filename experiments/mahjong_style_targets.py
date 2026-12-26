"""Future match aggregates. Oracle tile and legality data are labels only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.mahjong_history_archive import read_game
from experiments.mahjong_history_data import push_label, results
from experiments.mahjong_style_prior import groups
from experiments.mahjong_tenhou_archive import hands, ints, public_events
from vlm_rl.envs.mahjong import rank_risk
from vlm_rl.envs.mahjong.calls import Calls
from vlm_rl.envs.mahjong.constants import YAKUS
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.player_history import PublicRound
from vlm_rl.envs.mahjong.wait_profiles import POSITIONS, SHAPES, shape_code

# Conditional denominators matter: a short hand is not evidence of noten at turn 12.
CORE = (
    "open",
    "chi",
    "pon",
    "daiminkan",
    "riichi",
    "early_open",
    "accept",
    "push",
    "win",
    "deal_in",
    "ron",
    "tsumo",
    "win_8000",
    "han_3",
    "fu_40",
    "flush_win",
    "ron_paid_8000",
    "ron_passed",
    "ron_drop",
    "tsumo_passed",
    "tsumo_drop",
    "ever_ready",
    "dama",
    "later_open",
    "deal_8000",
)
POINT = 9
TIMING = tuple(f"{t}_{n}" for n in range(4) for t in ("active", "ready"))
WAITS = tuple(f"wait_{k}" for k in (*SHAPES, *POSITIONS))
YAKU = tuple(f"yaku_{i}_{name}" for i, name in enumerate(YAKUS))
FACES = tuple(
    f"{field}_{i}"
    for field in (
        "hold",
        "pair",
        "triple",
        "quad",
        "wait",
        "discard",
        "later_discard",
        "call",
    )
    for i in range(34)
)
TASKS = CORE + TIMING + WAITS + YAKU + FACES
INDEX = {key: i for i, key in enumerate(TASKS)}
FACE_START = INDEX[FACES[0]]
BLOCKS = (
    *(slice(i, i + 1) for i in range(len(CORE))),
    slice(len(CORE), INDEX[WAITS[0]]),
    slice(INDEX[WAITS[0]], INDEX[YAKU[0]]),
    slice(INDEX[YAKU[0]], FACE_START),
    *(slice(i, i + 34) for i in range(FACE_START, len(TASKS), 34)),
)


def label_hand(events, tags, positive, total, *, audit=None, on_pressure=None):
    """Accumulate counts for all four players. Nothing here feeds the past encoder."""
    _, _, dora, raw, _, _, dealer, index, honba, sticks, scores = events[0]
    public = PublicRound(index, dealer, honba, sticks, scores, dora)
    rules = Calls()
    rules.players = [SimpleNamespace(hand=list(h)) for h in raw]
    final = results(tags)
    discards = [[] for _ in range(4)]
    sets = [[] for _ in range(4)]
    melds = [[] for _ in range(4)]
    declared_at = [None] * 4
    seen_ready = [False] * 4
    drawn = [False] * 4
    offers = [None] * 4

    def put(s, key, value):
        positive[s, INDEX[key]] += int(value)
        total[s, INDEX[key]] += 1

    def vector(s, offset, values):
        part = slice(offset, offset + len(values))
        positive[s, part] += values
        total[s, part] += 1

    def resolve(caller=None):
        # A call from a different seat censors the opportunity. Terminal
        # discards without another draw/call are never resolved as passes.
        for other, f in enumerate(offers):
            if f is not None and (caller is None or other == caller):
                accepted = caller == other
                put(other, "accept", accepted)
                put(other, f"call_{f}", accepted)
                if audit is not None:
                    audit.choice("accept", public, other, accepted, (source, f))
            offers[other] = None

    source = None
    for event, move in public_events(events):
        if event[0] == "reach" and event[2] == 2:
            public.deposit(event[1])
        if event[0] == "dora":
            public.indicator(event[1])
        if event[0] == "tuvw":
            resolve()
            _, s, tile = event
            rules.players[s].hand.append(tile)
            public.wall -= 1
            drawn[s] = True
        if move is None:
            continue
        s = move.seat
        hand = rules.players[s].hand
        if move.kind not in ("discard", "riichi"):
            if on_pressure is not None:
                melds[s].append((move.kind, move.tiles))
            if move.kind in ("chi", "pon", "daiminkan"):
                resolve(s)
                sets[s].append((move.kind, len(discards[s])))
            tiles = (
                move.tiles[-1:]
                if move.kind == "chakan"
                else [t for i, t in enumerate(move.tiles) if i != move.called]
            )
            for tile in tiles:
                hand.remove(tile)
            drawn[s] = False
            public.observe(move, record=False)
            continue
        tile = move.tiles[0]
        if drawn[s] and any(f >= 0 for f in public.ready):
            decision = push_label(public, s, hand, tile)
            if decision >= 0:
                put(s, "push", decision)
                if on_pressure is not None:
                    # The hidden standing hand is for evaluation slices only.
                    # Each draw was appended last. Do not condition on the chosen discard.
                    on_pressure(public, s, hand[:-1], melds[s], decision)
                if audit is not None:
                    audit.choice("push", public, s, decision)
        drawn[s] = False
        hand.remove(tile)
        public.observe(move, record=False)
        turn = len(discards[s]) + 1
        if move.kind == "riichi":
            declared_at[s] = turn
        check = not seen_ready[s] or POINT <= turn <= POINT + 3
        if check:
            counts = [0] * 34
            for t in hand:
                counts[t // 4] += 1
            waiting = waits(counts)
            if waiting and not seen_ready[s]:
                seen_ready[s] = True
                if audit is not None:
                    audit.first_ready(public, s, turn, move.kind == "riichi")
                if not public.open[s]:
                    put(s, "dama", public.ready[s] < 0)
                codes = public.relations(s)
                flags = 0
                for face in waiting:
                    flags |= shape_code(tuple(counts), face) | codes[face]
                vector(
                    s, INDEX[WAITS[0]], [(flags >> i) & 1 for i in range(len(WAITS))]
                )
                vector(s, INDEX["wait_0"], [int(i in waiting) for i in range(34)])
            if turn == POINT:
                for k in range(1, 5):
                    vector(s, FACE_START + 34 * (k - 1), [int(c >= k) for c in counts])
            if POINT <= turn <= POINT + 3:
                put(s, f"ready_{turn - POINT}", bool(waiting))
        discards[s].append(tile // 4)
        source = s
        if public.wall > 0:
            for rel in (1, 2, 3):
                o = (s + rel) % 4
                if public.ready[o] < 0 and (
                    rules.compute_pon_availables(o, s, tile)
                    or (rel == 1 and rules.compute_chi_availables(o, s, tile))
                ):
                    offers[o] = tile // 4

    for s, r in enumerate(final):
        put(s, "open", bool(sets[s]))
        for kind in ("chi", "pon", "daiminkan"):
            put(s, kind, any(k == kind for k, _ in sets[s]))
        put(s, "early_open", any(n < 6 for _, n in sets[s]))
        put(s, "riichi", public.ready[s] >= 0)
        put(s, "ever_ready", seen_ready[s])
        for k in range(4):
            put(s, f"active_{k}", len(discards[s]) >= POINT + k)
        if (
            len(discards[s]) >= POINT
            and not any(n < POINT for _, n in sets[s])
            and (declared_at[s] is None or declared_at[s] > POINT)
        ):
            put(s, "later_open", bool(sets[s]))
        if len(discards[s]) > POINT:
            future = discards[s][POINT:]
            vector(s, INDEX["discard_0"], [int(i == future[0]) for i in range(34)])
            vector(s, INDEX["later_discard_0"], [int(i in future) for i in range(34)])
        put(s, "win", r.win)
        put(s, "deal_in", r.dealt_in)
        put(s, "ron", r.win and not r.tsumo)
        put(s, "tsumo", r.tsumo)
        if r.dealt_in:
            put(s, "deal_8000", r.delta <= -80)
        if r.win:
            if audit is not None:
                audit.points[s] += r.points
            put(s, "win_8000", r.points >= 8000)
            put(s, "han_3", r.han >= 3 or r.yakuman)
            if r.fu and not r.yakuman:
                put(s, "fu_40", r.fu >= 40)
            put(s, "flush_win", bool({34, 35}.intersection(r.yaku)))
            vector(s, INDEX[YAKU[0]], [int(i in r.yaku) for i in range(len(YAKU))])
    # Only observed single-winner settlements. No fabricated counterfactual ron.
    if len(tags) == 1 and tags[0].tag == "agari" and "sc" in tags[0].attrib:
        a = tags[0].attrib
        winner, source = int(a["who"]), int(a["fromwho"])
        before = ints(a["sc"])[::2]
        after = [base + r.delta for base, r in zip(before, final, strict=True)]
        kind = "tsumo" if source == winner else "ron"
        for payer, r in enumerate(final):
            if payer == winner or r.delta >= 0 or (kind == "ron" and payer != source):
                continue
            crossed, drop = rank_risk.changes(
                before, after, payer, winner, (dealer - index) % 4
            )
            put(winner, kind + "_passed", crossed)
            put(winner, kind + "_drop", drop)
            if kind == "ron":
                put(winner, "ron_paid_8000", r.delta <= -80)


def match_labels(game, *, audit=None, on_pressure=None):
    tags = []
    for tag in game:
        if tag.tag == "init":
            tags.append([])
        elif tag.tag in ("agari", "ryuukyoku"):
            tags[-1].append(tag)
    counts = np.zeros((2, 4, len(TASKS)), np.int32)
    for events, end in zip(hands(game), tags, strict=True):
        if not end:
            raise ValueError("incomplete hand")
        label_hand(events, end, *counts, audit=audit, on_pressure=on_pressure)
    return counts


def block(args):
    directory, keys = args
    with (directory / "games.bin").open("rb") as src:
        return np.stack([match_labels(read_game(src, key)) for key in keys])


def build(directory, workers):
    splits, _ = groups(directory)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, entries in splits.items():
            keys = [r[2] for r in entries]
            jobs = [(directory, keys[i : i + 16]) for i in range(0, len(keys), 16)]
            values = np.concatenate(list(pool.map(block, jobs)))
            if (values[:, 0] > values[:, 1]).any():
                raise ValueError("bad denominator")
            np.savez(
                directory / f"outcomes-{split}.npz",
                keys=keys,
                tasks=TASKS,
                counts=values,
                probe_only=True,
            )
            print(split, values.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=3)
    build(**vars(p.parse_args()))
