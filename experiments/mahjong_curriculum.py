"""Training-only starts. Preserve all physical tile IDs and shuffle the unseen wall."""

from random import Random

RUNS = [(t, t + 1, t + 2) for t in range(27) if t % 9 < 7]
TRIPLETS = [(t, t, t) for t in range(34)]


# One entry per update. Keep all tables within an update on the same task.
# These are hypotheses for the next controlled comparison, not tuned weights.
MIX = (
    ("yaku", "tenpai", "tenpai", "mixed", "yaku", "tenpai", "yaku", "normal"),
    ("mixed", "yaku", "one_away", "tenpai", "one_away", "mixed", "yaku", "normal"),
    ("mixed", "normal", "one_away", "normal", "yaku", "normal", "one_away", "normal"),
)

# S spirals from winning shapes to decisions in the presence of other players.
# Repeat each row twice, then finish with ordinary deals.
DECISIONS = (
    ("yaku", "tenpai", "yaku", "normal", "tenpai", "yaku", "tenpai", "normal"),
    (
        "one_away",
        "wait_drill",
        "mixed",
        "normal",
        "wait_drill",
        "one_away",
        "yaku",
        "normal",
    ),
    (
        "call_drill",
        "yaku",
        "call_drill",
        "normal",
        "wait_drill",
        "call_drill",
        "mixed",
        "normal",
    ),
    (
        "endgame",
        "normal",
        "pressure_drill",
        "normal",
        "endgame",
        "normal",
        "endgame",
        "normal",
    ),
    (
        "defense",
        "normal",
        "pressure_drill",
        "normal",
        "defense",
        "normal",
        "pressure_drill",
        "normal",
    ),
)

# W and W0 share the same on-policy starts. Keep all normal updates, yaku,
# tenpai, one-away, call and wait drills. Index by phase and slot within
# the repeated eight-update row. No changes to the opening phase.
SITUATIONS = {
    (1, 2): "kokushi_drill",
    (2, 6): "yao9_drill",
    (3, 4): "extension_drill",
    (4, 4): "tsumo_drill",
    (4, 6): "dora_drill",
}


def _expanded_phases():
    # Repeat the two original drill passes five times. Interleave a separate
    # budget of 128 normal updates, keeping the last 60 for transfer.
    for phase, row in enumerate(DECISIONS):
        drills = [
            SITUATIONS.get((phase, slot), task)
            for slot, task in enumerate(row)
            if task != "normal"
        ] * 10
        normal = 12 if phase < 3 else 16
        total = len(drills) + normal
        tasks = iter(drills)
        yield tuple(
            "normal"
            if i * normal // total != (i - 1) * normal // total
            else next(tasks)
            for i in range(1, total + 1)
        )
    yield ("normal",) * 60


WC_PHASES = tuple(_expanded_phases())
WC_SCHEDULE = sum(WC_PHASES, ())
WC_ENDS = tuple(sum(map(len, WC_PHASES[:i])) for i in range(1, len(WC_PHASES) + 1))
# Seed the pool of real hand boundaries before any shape drills. Only the
# first block changes order. Phase budgets and later normal slots stay fixed.
_first = WC_SCHEDULE.index("normal")
WH_SCHEDULE = ("normal",) + WC_SCHEDULE[:_first] + WC_SCHEDULE[_first + 1 :]
SHAPE_DRILLS = ("tenpai", "one_away", "yaku")

# Additional shanten above the original start. Always retain some easy
# examples. Sample independently of seat, turn band and collector count.
SPIRAL_GAPS = (
    (0, 0, 0, 0),
    (0, 0, 0, 1),
    (0, 0, 1, 1),
    (0, 1, 1, 2),
    (0, 1, 2, 2),
)


def practice_gap(seed, pass_number):
    if not pass_number:
        return 0
    return Random(f"shanten:{seed}").choice(SPIRAL_GAPS[pass_number - 1])


def shanten(faces):
    from vlm_rl.envs.mahjong.shape import distance

    return distance([faces.count(i) for i in range(34)])[0]


def earlier_faces(rand, faces, steps):
    """Back up a tenpai template by exactly steps exchanges, keeping its route.

    Draw distinct replacements outside the template. Check the minimum across
    regular hands, seven pairs and orphans, since a swap can open another wait.
    """
    unused = [f for f in range(34) if f not in faces]
    for _ in range(32):
        candidate = list(faces)
        for i, face in zip(rand.sample(range(13), steps), rand.sample(unused, steps)):
            candidate[i] = face
        if shanten(candidate) == steps:
            return candidate
    # A highly connected template may have no such substitution. Keep the
    # original legal start and report its actual distance.
    return faces


def training_stage(
    update,
    schedule_updates,
    version,
    practice_updates=0,
    *,
    endgame=False,
    decision_drills=False,
    situational_drills=False,
    expanded_drills=False,
    practice_from_matches=False,
):
    """Keep the original curriculum fixed when extending an existing run."""
    if update <= schedule_updates:
        if expanded_drills:
            return (WH_SCHEDULE if practice_from_matches else WC_SCHEDULE)[update - 1]
        fraction = (update - 1) / schedule_updates
        if decision_drills and fraction < 5 / 8:
            phase, slot = int(fraction * 8), (update - 1) % 8
            if situational_drills and (phase, slot) in SITUATIONS:
                return SITUATIONS[phase, slot]
            return DECISIONS[phase][slot]
        # Replace six practice batches in v3. Keep every normal deal,
        # including the entire final 3/8 of the training schedule.
        if (
            endgame
            and version == "v3"
            and update % 8 == 5
            and (update - 1) / schedule_updates < 3 / 8
        ):
            return "endgame"
        return stage(update, schedule_updates, version=version)
    extra = update - schedule_updates
    if extra <= practice_updates and extra % 4 == 0:
        return ("mixed", "defense", "one_away", "yaku")[(extra // 4 - 1) % 4]
    return "normal"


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
    from vlm_rl.envs.mahjong.hands import waits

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


def practice_contexts(games, first, size):
    """Sample joint public starts only, never the original tiles or final ranks."""
    # Each match has East 1 plus every nonterminal settlement in the GRP log.
    # A recent window and proportional sampling across rounds are trial choices.
    if not games:
        raise ValueError("shape drills need normal hand boundaries")
    pool = []
    for game in games[-64:]:
        pool.append((0, 0, 25000, 25000, 25000, 25000))
        pool.extend(map(tuple, game["boundaries"]))
    rng = Random(f"practice:{first}")
    rng.shuffle(pool)
    pool.sort(key=lambda row: row[0])
    # One random offset in each interval covers short and long matches. Assign
    # in random order before splitting across workers, independently of shape.
    chosen = [pool[int((i + rng.random()) * len(pool) / size)] for i in range(size)]
    rng.shuffle(chosen)
    return dict(enumerate(chosen, first))


def _setup_discard(table, protected, rng):
    """Sample a legal discard, tending to keep pairs and connected tiles."""
    hand = table.observation.hand
    # Avoid a four-winds abort during setup. No opponent hands are consulted.
    forbidden = None
    if len(table.log) == 3:
        first = {row["tiles"][0] // 4 for row in table.log}
        if len(first) == 1 and next(iter(first)) in range(27, 31):
            forbidden = first.pop()
    candidates, weights = [], []
    counts = [0] * 34
    for tile in hand:
        counts[tile // 4] += 1
    for i, choice in enumerate(table.choices):
        if choice.kind != "discard" or choice.tiles[0] in protected:
            continue
        tile = choice.tiles[0]
        face = tile // 4
        if face == forbidden:
            continue
        support = 2 * (counts[face] - 1)
        if face < 27:
            suit = face // 9 * 9
            support += (
                sum(counts[max(suit, face - 2) : min(suit + 9, face + 3)])
                - counts[face]
            )
        candidates.append(i)
        weights.append(1 / (1 + support) ** 2)
    return rng.choices(candidates, weights)[0] if candidates else None


def practice_table(seed, game_type, context, transform, seat, laps):
    """Reach a selected closed hand through actual draws and discards.

    Only permute the focus seat's initial tiles and its past draws. Both the
    decision draw and the whole future wall remain untouched.
    """
    from play.mahjong.table import Table

    index, honba, *scores = context
    pot = 100000 - sum(scores)
    if (
        len(scores) != 4
        or any(s < 0 or s % 100 for s in scores)
        or pot < 0
        or pot % 1000
    ):
        raise ValueError("inconsistent hand boundary")
    dealer = index % 4
    offset = (seat - dealer) % 4
    plies = 4 * laps + offset
    rng = Random(f"prefix:{seed}")
    target = set()

    def opening(wall, wall_rng):
        transform(wall, wall_rng)
        start = 1 + 13 * seat
        target.update(map(int, wall[start : start + 13]))
        # Reverse the construction. At each earlier turn one loose tile will
        # be discarded and a reserved tile can be drawn to complete the shape.
        held = list(range(start, start + 13))
        for draw in range(53 + offset, 53 + plies, 4):
            i = rng.choice(held)
            wall[i], wall[draw] = wall[draw], wall[i]
            held.append(draw)

    class PracticeTable(Table):
        def _decision_view(self, board, seat, offer, history, previous, *, ready):
            # The scripted prefix never declares riichi. Skip enumerating
            # 14 hypothetical waits, but expose every option at the first
            # learned decision (also on a zero-length prefix).
            if len(self.log) < plies and offer[0] == "defg":
                ready = (False,) * 14
            return super()._decision_view(
                board, seat, offer, history, previous, ready=ready
            )

        def deal(self):
            self.board.current_round = index
            self.board.oya = index % 4
            self.board.combo = honba
            self.board.reach_stick = pot // 1000
            self.board.player_scores[:] = [s // 100 for s in scores]
            super().deal()

    table = PracticeTable((), seed, game_type, wall_transform=opening)
    table._state.game.wall_transform = None
    while len(table.log) < plies or not table.observation.drawn:
        if table.choices[0].kind == "pass":
            table.play(0)
        else:
            keep = target if table.turn == seat else ()
            discard = _setup_discard(table, keep, rng)
            if discard is None:
                # If the only loose tile is the fourth matching wind, keep
                # the same shape and deal, but begin on the first turn.
                return practice_table(seed, game_type, context, transform, seat, 0)
            table.play(discard)
    if table.turn != seat or set(table.observation.hand[:-1]) != target:
        raise RuntimeError("invalid practice prefix")
    return table


def deal_near_ready(
    wall, rng, *, one_away, shuffle_from=None, mixed=False, focus=None, gap=0
):
    """Mixed starts fix one ready seat and one one-away seat, rotating each hand."""
    rand = Random(int(rng.randint(2**31)))
    stock = [[] for _ in range(34)]
    for tile in wall:
        stock[tile // 4].append(int(tile))
    if focus is not None:
        # WH constrains only one learning seat. Draw all three other hands,
        # first draws and the dora indicator from the remaining physical tiles.
        if gap:
            # Make the template on a copy. Only the final 13 physical tiles
            # may be removed from the shuffled stock.
            target = gap + int(one_away)
            for _ in range(16):
                base = _hand(rand, [s.copy() for s in stock], False)
                faces = [t // 4 for t in base]
                earlier = earlier_faces(rand, faces, target)
                if earlier != faces:
                    hand = [stock[f].pop() for f in earlier]
                    break
            else:
                # Keep the original difficulty if every harder sample failed.
                hand = _hand(rand, stock, one_away)
        else:
            hand = _hand(rand, stock, one_away)
        rest = [tile for group in stock for tile in group]
        rand.shuffle(rest)
        offset = 1 + 13 * focus
        wall[:] = rest[:offset] + hand + rest[offset:]
        return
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


def endgame_table(seed, game_type, swap, seat, *, scenario=None, extension=None):
    """Start at a legal ron offer. No action label or scripted continuation."""
    from play.mahjong.table import Table

    if seat not in range(3):
        raise ValueError("the player receiving the offer must be a non-dealer")
    # Scores are in hundreds. A 1,300 ron on the dealer can jump a 900
    # deficit, but a 2,100 gap can require a direct hit on the other player.
    setups = {
        "close": (190, 211, 370, 229),
        "jump": (190, 199, 370, 241),
        "far": (110, 245, 380, 265),
        "protect": (370, 260, 170, 200),
    }
    names = list(setups)
    # Reorder between practice batches without tying one scenario to a seat.
    Random(f"endgame:{seed // 64}").shuffle(names)
    name = scenario or names[seed % 4]
    visible = Random(f"visible:{seed}").random() >= 0.5
    seats = (seat, (seat + 1) % 3, (seat + 2) % 3, 3)
    scores = [0] * 4
    for s, score in zip(seats, setups[name], strict=True):
        scores[s] = score
    dealer, honba = 3, 0
    if extension is not None:
        if seat != 0 or extension not in range(8):
            raise ValueError("extension drills require seat zero and case 0..7")
        # Same 1-han ron with and without a repeat. Vary whether the actual
        # payment reaches 30,000. The dealer takes the offer in West 1.
        dealer = 0 if extension >= 4 else 3
        honba = 2 if extension & 2 else 0
        target = 299 if extension % 2 == 0 else 300
        before = target - (20 if dealer == 0 else 13) - 3 * honba
        # Both wins move us from second to first. Only one locks in first.
        scores = [before, 485 - before, 295, 220]
        stage_name = "extended" if dealer == 0 else "final"
        name = f"{stage_name}_{honba}honba_{target}00"
        visible = False

    def opening(wall, rng):
        rand = Random(int(rng.randint(2**31)))
        a, b, c = rand.sample((0, 9, 18), 3)
        dragon = rand.randrange(31, 34)
        # A single dragon yaku, two-sided 23 wait and no dora on the
        # offered 1. The other end, 4, is dora. All later draws are random.
        faces = [dragon] * 3 + [
            a,
            a + 1,
            a + 2,
            b + 5,
            b + 6,
            b + 7,
            c + 1,
            c + 2,
            c + 6,
            c + 6,
        ]
        rest = list(wall)

        def take(face):
            return rest.pop(next(i for i, t in enumerate(rest) if t // 4 == face))

        hand = [take(f) for f in faces]
        indicator, draw = take(c + 2), take(c)
        pos = 13 * seat
        # In some deals both other non-dealers have publicly discarded
        # the winning face before we were ready. They cannot also ron.
        prefix = []
        if visible:
            later = hand[-3]  # the 3 of the 23 wait
            hand[-3] = take(27)
            prefix = [take(c) if s not in (seat, 3) else take(28) for s in (3, 0, 1, 2)]
        # On a dealer win seat 3 discards after the dealer's first turn.
        lap_length = 4 if dealer == 3 else 3
        safe = [i for i, t in enumerate(rest[39:], 39) if t // 4 not in (c, c + 3)]
        lap = [rest.pop(i) for i in reversed(safe[: lap_length - int(visible)])]
        if visible:
            lap.insert(1 + seat, later)
        wall[:] = [
            indicator,
            *rest[:pos],
            *hand,
            *rest[pos:39],
            *prefix,
            *lap,
            draw,
            *rest[39:],
        ]

    prepared = transform_wall(opening, swap)

    class PreparedTable(Table):
        def deal(self):
            if self._state.game.wall_transform is prepared:
                self.board.current_round = self.board.num_round - int(dealer == 3)
                self.board.oya = dealer
                self.board.combo = honba
                self.board.player_scores[:] = scores
            super().deal()

    t = PreparedTable((), seed, game_type, wall_transform=prepared)
    t._state.game.wall_transform = transform_wall(None, swap)
    for turn in range(9 if visible else 5 if dealer == 3 else 4):
        while t.choices[0].kind == "pass":
            t.play(0)
        discard = (
            next(tile for tile in t.observation.hand if tile // 4 == 27)
            if visible and turn == 5 + seat
            else t.observation.hand[-1]
        )
        t.play(
            next(
                i
                for i, c in enumerate(t.choices)
                if c.kind == "discard" and c.tiles == (discard,)
            )
        )
    while t.turn != seat and t.choices[0].kind == "pass":
        t.play(0)
    if (
        t.turn != seat
        or len(t.choices) < 2
        or t.choices[1].kind != "ron"
        or t.observation.win is None
        or t.observation.win.points != (2000 if dealer == 0 else 1300)
    ):
        raise RuntimeError(f"unexpected opening offer at seed {seed}")
    return t, name


def pao_table(seed, game_type, swap=False, *, winds, control, rules="tenhou"):
    """Set up a legal missing honor offer, with a matched non-liable variant."""
    from play.mahjong.table import Table

    rand = Random(f"liability:{seed}")
    family = [27, 28, 29, 30] if winds else [31, 32, 33]
    other = [31, 32, 33] if winds else [27, 28, 29, 30]
    rand.shuffle(family)
    rand.shuffle(other)
    decisive = family[-1]
    alternative = other[1]
    if control:
        # Same offer and same number of visible sets, one from the wrong family.
        family[0] = other[0]
    # Keep the pre-call shape off the decisive ron wait. The caller can
    # complete a real hand after the final pon and one more discard.
    prefix = family[:-1]
    junk = rand.sample(range(18, 27), len(family))
    body = [rand.randrange(9)]
    if not winds:
        first = rand.randrange(9, 16)
        body += [first, first + 1, first + 2]
    # Sometimes a fourth copy is available, permitting daiminkan too.
    if rand.random() < 0.25:
        junk[-1] = decisive
    target = family * 2 + body + junk
    drawn = rand.choice((decisive, alternative))
    held = alternative if drawn == decisive else decisive

    def opening(wall, rng):
        stock = [[] for _ in range(34)]
        for tile in wall:
            stock[tile // 4].append(int(tile))
        calls = [stock[f].pop() for f in target]
        draws = [stock[f].pop() for f in (*prefix, drawn)]
        own = [stock[held].pop()]
        rest = [tile for row in stock for tile in row]
        rand.shuffle(rest)
        # Keep the fourth copy in the live wall or another seat, never in
        # our hand or the indicator. Otherwise a pon would be visibly impossible.
        pool = [t for t in rest if t // 4 not in (decisive, alternative)]
        fixed = set(pool[:13])
        rest = [t for t in rest if t not in fixed]
        wall[:] = [pool[0], *own, *pool[1:13], *rest[:26], *calls, *draws, *rest[26:]]

    t = Table(
        (), seed, game_type, wall_transform=transform_wall(opening, swap), rules=rules
    )
    t._state.game.wall_transform = None

    def discard(face):
        return next(
            i
            for i, c in enumerate(t.choices)
            if c.kind == "discard" and c.tiles[0] // 4 == face
        )

    # A random dealer hand can offer ankan, tsumo or nine terminals before
    # the very first scripted discard, just as on subsequent draws.
    while t.choices[0].kind == "pass":
        t.play(0)
    for face, spent in zip(prefix, junk):
        t.play(discard(face))
        while t.turn != 3 and t.choices[0].kind == "pass":
            t.play(0)
        t.play(next(i for i, c in enumerate(t.choices) if c.kind == "pon"))
        t.play(discard(spent))
        while t.choices[0].kind == "pass":
            t.play(0)
    if t.turn != 0 or t.board.players[3].pao_who != -1:
        raise RuntimeError(f"unexpected liability preparation at seed {seed}")
    name = "pao_" + ("winds" if winds else "dragons") + ("_control" if control else "")
    return t, name, (discard(decisive), discard(alternative))


def defense_table(seed, game_type, swap=False):
    """One legal preparation lap and a dealer riichi. Only subsequent play trains."""
    from experiments.mahjong_yaku_starts import starting_faces
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong.hands import waits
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
