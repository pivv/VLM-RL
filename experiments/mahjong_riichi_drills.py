"""Focused WU first decisions against a matched closed hand, with legal rivers."""

from functools import lru_cache
from random import Random

from experiments.mahjong_curriculum import RUNS, shanten
from experiments.mahjong_decision_drills import decision_table
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.hands import waits


def _counts(tiles):
    counts = [0] * 34
    for tile in tiles:
        counts[tile // 4] += 1
    return counts


def _ready(pool, rng):
    """Three melds, a pair and a two-sided or closed wait. Guarantee a dama yaku."""
    stock = _counts(pool)
    for _ in range(100):
        simple = rng.choice((True, False))
        runs = [r for r in RUNS if not simple or 1 <= r[0] % 9 <= 5]
        pair = rng.choice(runs)[1] if simple else rng.randrange(34)
        faces = [pair, pair]
        if not simple:
            faces.extend([rng.randrange(31, 34)] * 3)
        for _ in range(3 if simple else 2):
            faces.extend(rng.choice(runs))
        a, b, c = rng.choice(runs)
        win = rng.choice((b, c))
        faces.extend((a, b if win == c else c))
        if faces.count(win) < 4 and all(faces.count(f) <= stock[f] for f in set(faces)):
            return [
                pool.pop(next(i for i, t in enumerate(pool) if t // 4 == f))
                for f in faces
            ], win
    raise RuntimeError("could not build a riichi hand")


def _control(hand, pool, gap, rng):
    """Exchange concealed tiles only, preserving all discards and the indicator."""
    for _ in range(256):
        n = rng.randint(gap, min(13, gap * 3))
        keep = rng.sample(hand, 13 - n)
        drawn = rng.sample(pool, n)
        if shanten([t // 4 for t in keep + drawn]) == gap:
            pool[:] = [t for t in pool if t not in drawn] + [
                t for t in hand if t not in keep
            ]
            rng.shuffle(pool)
            return keep + drawn
    return None


@lru_cache(maxsize=4)
def _prefix(key, game_type, gap, reserve):
    """Work backwards from the desired decision to make real draws and discards."""
    rng = Random(key)
    round_index = rng.randrange(8 if game_type & 8 else 4)
    dealer = round_index % 4
    scores = list(
        rng.choice(((250, 250, 250, 250), (360, 270, 200, 170), (290, 260, 240, 210)))
    )
    rng.shuffle(scores)
    seat = rng.randrange(4)
    rival = (seat + rng.randrange(1, 4)) % 4
    end = 4 * rng.randint(3, 6) + (seat - dealer) % 4
    pressure = end - (seat - rival) % 4
    pool = list(range(136))
    rng.shuffle(pool)
    indicator = pool.pop()
    hands = [None] * 4
    hands[seat], own_win = _ready(pool, rng)
    hands[rival], their_win = _ready(pool, rng)
    own = set(waits(_counts(hands[seat])))
    threat = set(waits(_counts(hands[rival])))
    held = {t // 4 for t in hands[seat]}
    # Include an actual genbutsu in half the hands. The other half have
    # neither a genbutsu nor a discard passed after the rival declared.
    safe_turn = (
        rng.randrange((rival - dealer) % 4, pressure + 1, 4) if reserve else None
    )
    throws = []
    for i in range(end + 1):
        s = (dealer + i) % 4
        blocked = set()
        if s == seat:
            blocked |= own
        if s == rival or pressure < i < end:
            blocked |= threat
        if not reserve and (s == rival or pressure < i < end):
            blocked |= held
        if i == end:
            # Avoid adding a matching safe tile or duplicating a held tile.
            blocked |= held
            if not reserve:
                blocked |= {
                    t // 4
                    for j, t in enumerate(throws)
                    if (dealer + j) % 4 == rival or j > pressure
                }
        prefer = i == safe_turn
        j = next(
            (
                j
                for j, t in enumerate(pool)
                if t // 4 not in blocked and (not prefer or t // 4 in held)
            ),
            None,
        )
        if j is None:
            return None
        throws.append(pool.pop(j))
    if len({t // 4 for t in throws[:4]}) == 1:
        return None
    # No visibly exhausted intended waits. Do not condition on future draws.
    if _counts([indicator, *throws, *hands[seat]])[own_win] == 4:
        return None
    if _counts([indicator, *throws[:-1], *hands[rival]])[their_win] == 4:
        return None
    rng.shuffle(pool)
    for s in range(4):
        if hands[s] is None:
            hands[s] = pool[:13]
            del pool[:13]
            if waits(_counts(hands[s])):
                return None
    # Both hidden variants must be constructible before choosing which
    # one to play. No case label or shanten is included in the observation.
    rest = pool.copy()
    quiet = _control(hands[rival], rest, gap, rng)
    if quiet is None:
        return None
    draws = throws.copy()
    quiet_draws = throws.copy()
    for i in reversed(range(end + 1)):
        s = (dealer + i) % 4
        if i not in (end, pressure) and rng.random() < 0.35:
            continue
        # Undo a hand discard in both variants. Use the same public sequence
        # of drawn vs hand discards and never pass a win in the prefix.
        order = rng.sample(range(13), 13)
        variants = [(hands[s], draws)]
        if s == rival:
            variants.append((quiet, quiet_draws))
        for hand, stream in variants:
            for k in order:
                prior = hand.copy()
                prior[k] = throws[i]
                if not waits(_counts(prior)):
                    hand[k], stream[i] = throws[i], hand[k]
                    break
            else:
                return None
        if s != rival:
            quiet_draws[i] = draws[i]

    def wall(stream, tail):
        return (indicator, *(t for h in hands for t in h), *stream, *tail)

    ready_wall = wall(draws, pool)
    hands[rival] = quiet
    return (
        (ready_wall, wall(quiet_draws, rest)),
        tuple(throws),
        pressure,
        round_index,
        tuple(scores),
    )


def wait_table(seed, game_type, block, index):
    """Keep every wait switch and one of four wide declaration comparisons."""
    group, case = divmod(index, 8)
    variant = (group + case // 2) % 4
    if case % 2 or not variant:
        return decision_table(seed, game_type, "wait_drill", block)
    return _matched(seed, game_type, group, case, variant)


def focused_table(seed, game_type, index):
    """Each consecutive triple presents the same decision against all three states."""
    group, case = divmod(index, 3)
    return _matched(seed, game_type, group, case, 1 + (case + group // 6) % 3)


def _matched(seed, game_type, group, case, variant):
    gap = group % 3 + 1
    name = (None, f"riichi_noten_{gap}", "riichi_dama", "riichi_chase")[variant]
    for attempt in range(32):
        key = f"riichi:{seed - case}:{attempt}"
        plan = _prefix(key, game_type, gap, group % 2 == 0)
        if plan is not None:
            break
    else:
        raise RuntimeError(f"could not prepare riichi exercise for seed {seed}")
    walls, throws, pressure, round_index, scores = plan

    def opening(tiles, rng):
        tiles[:] = walls[variant == 1]

    table = Table((), seed, game_type, wall_transform=opening, defer_deal=True)
    table.board.current_round = round_index
    table.board.oya = round_index % 4
    table.board.player_scores[:] = scores
    table.deal()
    table._state.game.wall_transform = None

    def action(kind, tile):
        return next(
            j
            for j, c in enumerate(table.choices)
            if c.kind == kind and c.tiles == (tile,)
        )

    for i, tile in enumerate(throws):
        while table.choices[0].kind == "pass":
            if any(c.kind in ("ron", "tsumo") for c in table.choices):
                raise RuntimeError(f"unexpected win in riichi prefix at seed {seed}")
            table.play(0)
        if i == len(throws) - 1:
            return table, name, (action("discard", tile), action("riichi", tile))
        table.play(
            action("riichi" if i == pressure and variant == 3 else "discard", tile)
        )
