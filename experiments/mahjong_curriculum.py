"""Training-only starts. Preserve all physical tile IDs and shuffle the unseen wall."""

from random import Random

from vlm_rl.envs.mahjong.hands import waits

RUNS = [(t, t + 1, t + 2) for t in range(27) if t % 9 < 7]
TRIPLETS = [(t, t, t) for t in range(34)]


# One entry per update. Keep all tables within an update on the same task.
# These are hypotheses for the next controlled comparison, not tuned weights.
MIX = (
    ("yaku", "tenpai", "tenpai", "mixed", "yaku", "tenpai", "yaku", "normal"),
    ("mixed", "yaku", "one_away", "tenpai", "one_away", "mixed", "yaku", "normal"),
    ("mixed", "normal", "one_away", "normal", "yaku", "normal", "one_away", "normal"),
)


def stage(update, updates, *, version="v1"):
    """v1 uses consecutive blocks. v2 interleaves batches before a normal-deal finish."""
    if not 1 <= update <= updates:
        raise ValueError("expected a one-based update")
    fraction = (update - 1) / updates
    if version == "v2":
        if fraction >= 5 / 8:
            return "normal"
        schedule = MIX[int(fraction >= 1 / 8) + int(fraction >= 3 / 8)]
        return schedule[(update - 1) % len(schedule)]
    if version != "v1":
        raise ValueError("unknown curriculum version")
    return (
        "tenpai" if fraction < 3 / 8 else "one_away" if fraction < 6 / 8 else "normal"
    )


def _hand(rng, stock, one_away):
    # Removing a tile from a complete hand guarantees tenpai. Swapping
    # one more tile and rejecting tenpai guarantees exactly one shanten.
    for _ in range(1000):
        pair = rng.randrange(34)
        tiles = [pair, pair]
        for _ in range(4):
            tiles.extend(rng.choice(RUNS if rng.random() < 0.72 else TRIPLETS))
        if any(tiles.count(t) > len(stock[t]) for t in set(tiles)):
            continue
        tiles.pop(rng.randrange(14))
        if one_away:
            tiles.pop(rng.randrange(13))
            tiles.append(rng.randrange(34))
            if tiles.count(tiles[-1]) > len(stock[tiles[-1]]):
                continue
            if waits([tiles.count(i) for i in range(34)]):
                continue
        return [stock[t].pop() for t in tiles]
    raise RuntimeError("could not sample a valid starting hand")


def deal_near_ready(wall, rng, *, one_away, shuffle_from=None, mixed=False):
    """Mixed starts fix one ready seat and one one-away seat, rotating each hand."""
    rand = Random(int(rng.randint(2**31)))
    stock = [[] for _ in range(34)]
    for tile in wall:
        stock[tile // 4].append(int(tile))
    if mixed:
        hands = [_hand(rand, stock, False), _hand(rand, stock, True)]
    else:
        hands = [_hand(rand, stock, one_away) for _ in range(4)]
        rand.shuffle(hands)
    unseen = [tile for group in stock for tile in group]
    rand.shuffle(unseen)
    if mixed:
        # The other two hands are unconditional draws from the remaining stock.
        hands.extend((unseen[-26:-13], unseen[-13:]))
        del unseen[-26:]
        rand.shuffle(hands)
    wall[:] = [unseen[0], *(t for hand in hands for t in hand), *unseen[1:]]
    if shuffle_from is not None:
        # Randomize which of the same 14 tiles arrives as the first draw.
        # Calls or kans can still change who gets each tile during actual play.
        for offset in range(4):
            seat = (shuffle_from + offset) % 4
            index = rand.randrange(14)
            if index < 13:
                i, j = 1 + seat * 13 + index, 53 + offset
                wall[i], wall[j] = wall[j], wall[i]
