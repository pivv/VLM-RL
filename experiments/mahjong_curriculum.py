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
    if version in ("v2", "v3"):
        if fraction >= 5 / 8:
            return "normal"
        if version == "v3" and update % 4 == 3:
            return "defense"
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


def swap_suits(wall):
    """Permute the entire physical wall. Sou is special for all-green."""
    for i, tile in enumerate(wall):
        if tile < 72:
            wall[i] = (int(tile) + 36) % 72


def transform_wall(transform, swap):
    if not swap:
        return transform

    def mirrored(wall, rng):
        if transform is not None:
            transform(wall, rng)
        swap_suits(wall)

    return mirrored


DEFENSE = ("three_away", "mangan", "leader", "last", "honitsu", "chinitsu")


def defense_table(seed, game_type, swap=False):
    """One legal preparation lap and a dealer riichi. Only subsequent play trains."""
    from experiments.mahjong_yaku_starts import starting_faces
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong.shape import distance

    scenario = DEFENSE[seed % len(DEFENSE)]
    late = scenario in ("leader", "last")
    dealer = 3 if late else 0
    defender = (dealer + 1) % 4

    def opening(wall, rng):
        stock = [[] for _ in range(34)]
        for t in wall:
            stock[t // 4].append(int(t))
        rand = Random(int(rng.randint(2**31)))

        def take(faces):
            return [stock[f].pop() for f in faces]

        hands = [None] * 4
        if scenario == "mangan":
            # Closed full flush tenpai, non-furiten if the scripted discard
            # misses its waits. No assumption that the agent will push.
            hands[defender] = take(starting_faces(rand, "chinitsu"))
        if scenario in ("honitsu", "chinitsu"):
            hands[dealer] = take(starting_faces(rand, scenario))
        else:
            hands[dealer] = _hand(rand, stock, False)
        rest = [t for group in stock for t in group]
        rand.shuffle(rest)
        if scenario == "three_away":
            for _ in range(500):
                faces = [x // 4 for x in rest[-13:]]
                if distance([faces.count(i) for i in range(34)])[0] == 3:
                    hands[defender] = rest[-13:]
                    del rest[-13:]
                    break
                rand.shuffle(rest)
            else:
                raise RuntimeError("no three-shanten hand")
        for i, h in enumerate(hands):
            if h is None:
                hands[i] = rest[-13:]
                del rest[-13:]
        # Never script a declined win for either constructed ready seat.
        forbidden = set()
        for h in hands:
            faces = [x // 4 for x in h]
            forbidden.update(waits([faces.count(i) for i in range(34)]))
        safe = [i for i, t in enumerate(rest) if t // 4 not in forbidden]
        draws = [rest.pop(i) for i in reversed(safe[:5])]
        wall[:] = [rest[0], *(t for h in hands for t in h), *draws, *rest[1:]]

    class PreparedTable(Table):
        def deal(self):
            if self._state.game.wall_transform is not None and late:
                self.board.current_round = self.board.num_round - 1
                self.board.oya = dealer
                scores = [410, 250, 200, 140]
                if scenario == "last":
                    scores.reverse()
                self.board.player_scores[:] = scores
            super().deal()

    t = PreparedTable((), seed, game_type, wall_transform=transform_wall(opening, swap))
    t._state.game.wall_transform = None
    # Pass optional calls and discard only actual draws, then declare on
    # the second draw so the threat is ordinary riichi, not double riichi.
    for n in range(5):
        while t.choices[0].kind == "pass":
            t.play(0)
        kind = "riichi" if n == 4 else "discard"
        t.play(
            next(
                i
                for i, c in enumerate(t.choices)
                if c.kind == kind and c.tiles == (t.observation.hand[-1],)
            )
        )
    return t, scenario
