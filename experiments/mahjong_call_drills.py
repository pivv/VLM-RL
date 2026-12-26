"""Rejection-sampled call decisions. Only the exercise mix is prescribed."""

from collections import Counter
from random import Random

from experiments.mahjong_curriculum import RUNS, TRIPLETS
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.policy import encode

# Three WC batches of 32 starts per pass through the call curriculum.
# Repeat the two difficulty levels on larger sweeps and held-out probes.
CALL_PHASE = 96


def _proposal(rng, kind, ready):
    # Work backwards from a random complete open hand. Remove one tile
    # from the concealed part, then undo the meld and any required discard.
    meld = list(rng.choice(RUNS if kind == "chi" else TRIPLETS))
    offered = meld.pop(rng.randrange(3))
    tiles = [rng.randrange(34)] * 2
    for _ in range(3):
        tiles.extend(rng.choice(RUNS if rng.random() < 0.65 else TRIPLETS))
    tiles.pop(rng.randrange(len(tiles)))
    tiles.extend(meld)
    if kind == "daiminkan":
        tiles.append(offered)
    counts = [tiles.count(i) for i in range(34)]
    if max(counts) > 4 or counts[offered] >= 4:
        return None
    # For a kan the concealed tenpai shape already exists before calling.
    # Never condition on the replacement tile or the new indicator.
    extras = [None] if kind == "daiminkan" else rng.sample(range(34), 34)
    for extra in extras:
        if extra is not None:
            if counts[extra] == 4 or extra == offered:
                continue
            counts[extra] += 1
        waiting = waits(counts)
        if extra is not None:
            counts[extra] -= 1
        if bool(waiting) == ready and offered not in waiting:
            hand = tiles if extra is None else tiles + [extra]
            rng.shuffle(hand)
            return hand, offered
    return None


def _offer(seed, game_type, hand, offered, kind, seat):
    def opening(wall, rng):
        pool = list(wall)

        def take(face):
            return pool.pop(next(i for i, t in enumerate(pool) if t // 4 == face))

        owned = [take(face) for face in hand]
        draw = take(offered)
        offset = 1 + 13 * seat
        wall[:] = [*pool[:offset], *owned, *pool[offset:40], draw, *pool[40:]]

    table = Table((), seed, game_type, wall_transform=opening)
    table._state.game.wall_transform = None
    while table.choices[0].kind == "pass":
        table.play(0)
    drawn = table.observation.hand[-1]
    table.play(
        next(
            i
            for i, c in enumerate(table.choices)
            if c.tiles == (drawn,) and c.kind == "discard"
        )
    )
    # Passing this offer should not simply reveal another call on the same
    # discard for the learner. A pon before the targeted kan is setup only.
    if (
        seat == 1
        and kind != "chi"
        and table.board.compute_chi_availables(seat, 0, drawn)
    ):
        return None
    if kind != "daiminkan" and table.board.compute_daiminkan_availables(seat, 0, drawn):
        return None
    while table.choices[0].kind == "pass":
        if table.turn == seat and table.choices[1].kind == kind:
            return table
        if table.turn == seat and not (
            kind == "daiminkan" and table.choices[1].kind == "pon"
        ):
            return None
        table.play(0)
    return None


def _ron_width(rows):
    # Sum physical unseen copies within one discard, never across alternatives.
    widths = Counter()
    for row in rows:
        if row[yd.MODE] == yd.RON:
            widths[int(row[yd.FOLLOWUP])] += int(row[yd.UNSEEN])
    return max(widths.values(), default=0)


def call_table(seed, game_type, index):
    """Balance each type and yaku status over six consecutive call starts.

    The global index survives worker sharding and resume. These strata describe
    possibilities, not the sign of the return. The learner chooses freely.
    """
    kind = open_yaku.CALLS[index // 2 % len(open_yaku.CALLS)]
    # Reverse pair order on alternating cycles to avoid confounding the
    # yaku condition with seed parity (worker and historical opponent seats).
    yaku = index % 2 == (index // 6) % 2
    ready = kind == "daiminkan" or (index // CALL_PHASE) % 2 == 1
    rng = Random(f"call-v1:{seed}")
    seat = 1 if kind == "chi" else rng.randrange(1, 4)
    for _ in range(512):
        proposal = _proposal(rng, kind, ready)
        if proposal is None:
            continue
        table = _offer(seed, game_type, *proposal, kind, seat)
        if table is None:
            continue
        obs = table.observation
        encoded = encode(obs)
        # Exclude competing sequences or red-five variants so both arms
        # cover the full choice. Duplicate physical copies are masked.
        if encoded.choices[2:, 0].any():
            continue
        labels = open_yaku.targets(table.board, obs, encoded)
        if labels[1].tolist() != [1, int(yaku)]:
            continue
        rows = encode(obs, yaku_features=True).outcomes
        before = rows[rows[:, yd.PARENT] == 1]
        after = rows[rows[:, yd.PARENT] == 2]
        if before[0, yd.SHANTEN] != int(not ready):
            continue
        if ready and yd.TSUMO not in before[:, yd.MODE]:
            continue
        if yaku:
            # Kan already has a triplet. It can keep a live wait and earn
            # a replacement draw without widening the ordinary ron wait.
            previous = _ron_width(before) if kind != "daiminkan" else 0
            if _ron_width(after) <= previous:
                continue
        name = (
            f"{kind}_{'ready' if ready else 'one_away'}_{'yaku' if yaku else 'no_yaku'}"
        )
        return table, name, (0, 1)
    raise RuntimeError(f"no verified {kind} drill for seed={seed}, index={index}")
