"""Legal first decisions. No supervised actions or simulated hand labels."""

from random import Random

from experiments.mahjong_curriculum import endgame_table
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.hands import ORPHANS

DRILLS = (
    "call_drill",
    "wait_drill",
    "pressure_drill",
    "ippatsu_drill",
    "kokushi_drill",
    "yao9_drill",
    "extension_drill",
    "dora_drill",
    "tsumo_drill",
)


def decision_table(seed, game_type, start, block, *, call_offset=None):
    """Reserve a shuffled wall prefix and play it through the regular engine.

    Extension pairs share a wall. Dora pairs exchange only the indicator
    and an unseen tile. Independent blocks use new deals.
    """
    if start == "call_drill" and call_offset is not None:
        from experiments.mahjong_call_drills import call_table

        return call_table(seed, game_type, call_offset + seed - block)
    case = (seed - block) % 8
    if start == "extension_drill":
        t, name = endgame_table(seed - case % 2, game_type, False, 0, extension=case)
        t.branch_pair_seed = seed - case % 2
        return t, name, (0, 1)
    rng = Random(f"exercise:{block}")
    a, b, c = rng.sample((0, 9, 18), 3)
    # Reflect ranks and permute suits without changing call legality.
    flip = rng.choice((False, True))

    def f(base, rank):
        return base + (9 - rank if flip else rank - 1)

    def run(base, digits):
        return [f(base, int(x)) for x in digits]

    dealer = 0
    exposed = start in ("dora_drill", "tsumo_drill")
    later_draws = []
    scores = None
    declare = False
    if start in ("kokushi_drill", "yao9_drill"):
        # Learn to keep an existing wait before deciding whether to abort.
        # 12 distinct terminals/honors may or may not contain a pair.
        if start == "kokushi_drill":
            kinds, paired = (12, True) if case % 2 else (13, False)
        else:
            kinds, paired = (
                (9, False),
                (9, True),
                (10, False),
                (11, True),
                (12, False),
                (12, True),
                (13, False),
                (13, False),
            )[case]
        rand = Random(f"orphans:{seed}")
        terminals = rand.sample(ORPHANS, kinds)
        simple = rand.sample(
            [i for i in range(27) if i not in ORPHANS], 14 - kinds - paired
        )
        tiles = terminals + terminals[: int(paired)] + simple
        rand.shuffle(tiles)
        hands, draws = {0: tiles[:-1]}, tiles[-1:]
        scores = [250] * 4
        name = f"{start.split('_')[0]}_{kinds}" + ("_pair" if paired else "")
    elif exposed:
        # Seat 2 feeds a dragon to seat 3. A paired control has exactly the
        # same hands, public play and live draws, with a different indicator.
        dealer = 2
        scores = [230, 210, 200, 360] if case < 4 else [240, 350, 230, 180]
        kan, bonus = bool(case & 2), bool(case & 1)
        kind = "daiminkan" if kan else "pon"
        name = (
            f"{kind}_{'dora' if bonus else 'plain'}_{'first' if case < 4 else 'last'}"
        )
        rand = Random(f"meld:{block}:{case // 2}")
        dragon = rand.randrange(31, 34)
        # Balance immediate ron opportunities across two blocks per role.
        # A separate draw exercise reserves a winning draw only if nobody
        # changes turn order or ends the hand before then.
        direct = start == "dora_drill" and (block // 64 + case // 2) % 2 == 0
        wait = "78" if direct else rand.choice(("23", "45"))
        threat = run(a, wait)
        if start == "tsumo_drill":
            name = "tsumo_" + name
            later_draws = [28, 30, f(a, 4 if wait == "23" else 6)]
        fold, push = f(b, 2), f(a, 9)
        attack = (
            [dragon] * (2 + kan) + run(b, "345") + run(c, "234") + threat + [29, 29]
        )
        if not kan:
            attack.append(fold)
        hands = {0: run(a, "2345678") + run(b, "234") + run(c, "678"), 3: attack}
        # The added indicator and replacement draw are consumed by the engine.
        draws = [dragon] + ([fold, 27] if kan else []) + [push]
    elif start == "call_drill":
        # Preserve the seeded starts of the original S through WR recipes.
        kind = "pon" if case % 4 < 2 else "chi"
        useful = case % 2 == 0
        name = f"{kind}_{'yaku' if useful else 'no_yaku'}"
        if kind == "pon":
            offer = 31 + rng.randrange(3) if useful else f(a, 5)
            hand = (
                [offer, offer]
                + run(a, "123")
                + run(b, "456")
                + run(c, "67")
                + [27, 27, 30]
            )
        else:
            offer = f(a, 4 if useful else 1)
            hand = (
                run(a, "23")
                + run(b, "345")
                + run(c, "678")
                + run(b, "67")
                + run(c, "33")
                + [30]
            )
        hands, draws = {1: hand}, [offer]
    elif start == "wait_drill":
        five = case % 4 >= 2
        kind = "riichi" if case % 2 == 0 else "wait_change"
        name = f"{kind}_{5 if five else 3}"
        hand = run(a, "2223456" if five else "2345678") + run(b, "234") + run(c, "678")
        wide = f(a, 8 if five else 1)
        narrow = f(a, 3 if five else 2)
        # Play one lap first to avoid double riichi.
        hands, draws = {0: hand}, [27, 28, 29, 30, wide]
    elif start == "ippatsu_drill":
        # One full lap leaves an ordinary riichi on a tile the next seat
        # can claim. Pass and call fork from the very same public discard.
        dealer, declare = 3, True
        kind = "pon" if case & 1 else "chi"
        leader = bool(case & 4)
        scores = [350, 210, 200, 240] if leader else [200, 350, 210, 240]
        offer = 33 if kind == "pon" else f(a, 4)
        pair_tiles = [offer, offer] if kind == "pon" else run(a, "23")
        threat = run(b, "78" if case & 2 else "34")
        hands = {
            0: pair_tiles + run(b, "2349") + run(c, "45678") + [29, 29],
            3: run(a, "678") + run(b, "123") + run(c, "234") + threat + [31, 31],
        }
        name = f"ippatsu_{kind}_{'first' if leader else 'fourth'}_{case // 2 % 2}"
        draws = [27, 28, 30, 32, offer, f(b, 6)]
    elif start == "pressure_drill":
        dealer = 3
        declare, safe, leader = (bool(case & bit) for bit in (1, 2, 4))
        kin = "reach" if declare else "silent"
        name = (
            f"{kin}_{'safe' if safe else 'unknown'}_{'first' if leader else 'fourth'}"
        )
        scores = [230, 210, 200, 360] if leader else [230, 360, 210, 200]
        # The dealer has yakuhai even when silent. The push tile is not
        # guaranteed to deal in. Do not leak the actual waits to the actor.
        threat = run(a, rng.choice(("78", "23", "45")))
        attack = [31] * 3 + run(b, "456") + run(c, "345") + threat + [29, 29]
        fold, push = f(b, 2), f(a, 9)
        hand = run(a, "2345678") + run(b, "234") + run(c, "678")
        hands = {0: hand, 3: attack}
        draws = [27, 28, 30, 32, fold if safe else 33, push]
    else:
        raise ValueError("unknown decision drill")

    def opening(wall, rng):
        pool = list(wall)
        if exposed:
            pool.sort()
            rand.shuffle(pool)

        def take(face):
            return pool.pop(next(i for i, t in enumerate(pool) if t // 4 == face))

        reserved = {s: [take(x) for x in tiles] for s, tiles in hands.items()}
        prefix = [take(x) for x in draws + later_draws]
        if exposed:
            indicators = [take(27), take(31 + (dragon - 32) % 3)]
        # Random physical copies include red fives. The rest of the
        # original random permutation includes the indicator and dead wall.
        for seat in range(4):
            if seat not in reserved:
                reserved[seat] = pool[-13:]
                del pool[-13:]
        if exposed:
            pool = [indicators[bonus], *pool, indicators[not bonus]]
        wall[:] = [
            pool[0],
            *(x for s in range(4) for x in reserved[s]),
            *prefix,
            *pool[1:],
        ]

    class Prepared(Table):
        def deal(self):
            if self._state.game.wall_transform is opening and scores:
                self.board.current_round = self.board.num_round - 4 + dealer
                self.board.oya = dealer
                self.board.player_scores[:] = scores
            super().deal()

    t = Prepared((), seed, game_type, wall_transform=opening)
    t._state.game.wall_transform = None

    def action(kind, face):
        return next(
            i
            for i, c in enumerate(t.choices)
            if c.kind == kind and c.tiles[0] // 4 == face
        )

    if start in ("kokushi_drill", "yao9_drill"):
        if [c.kind for c in t.choices] != ["pass", "yao9"]:
            raise RuntimeError(f"missing abort decision on seed {seed}")
        if start == "yao9_drill":
            return t, name, (0, 1)
        t.play(0)  # Setup only. The learner starts at the discard.
        return t, name, (action("discard", simple[0]), action("discard", terminals[-1]))

    if exposed:
        while t.choices[0].kind == "pass":
            t.play(0)
        t.play(action("discard", dragon))
        while t.choices[0].kind == "pass" and (
            t.turn != 3 or t.choices[1].kind != kind
        ):
            t.play(0)
        if t.turn != 3 or t.choices[1].kind != kind:
            raise RuntimeError(f"missing {kind} on seed {seed}")
        t.play(1)
        draws = [fold, push]

    for i in range(1 if start == "call_drill" else len(draws) - 1):
        while t.choices[0].kind == "pass":
            t.play(0)
        t.play(action("riichi" if declare and i == 4 else "discard", draws[i]))
    if start == "ippatsu_drill":
        while t.choices[0].kind == "pass" and (
            t.turn != 0 or t.choices[1].kind != kind
        ):
            t.play(0)
        if (
            t.turn != 0
            or t.choices[1].kind != kind
            or not t.observation.seats[3].ippatsu
        ):
            raise RuntimeError(f"missing ippatsu decision on seed {seed}")
        return t, name, (0, 1)
    if start == "call_drill":
        while t.choices[0].kind == "pass" and (
            t.turn != 1 or t.choices[1].kind != kind
        ):
            t.play(0)
        if t.turn != 1 or t.choices[1].kind != kind:
            raise RuntimeError(f"missing {kind} offer on seed {seed}")
        pair = (0, 1)
    else:
        while t.choices[0].kind == "pass":
            t.play(0)
        if t.turn != 0:
            raise RuntimeError(f"missing discard decision on seed {seed}")
        if start == "wait_drill":
            pair = (
                action("discard", wide),
                action("riichi", wide)
                if kind == "riichi"
                else action("discard", narrow),
            )
        else:
            pair = (action("discard", fold), action("discard", push))
    if exposed:
        # Paired indicator cases differ only at the visible indicator and
        # the unused last slot. Preserve both and any scripted future draws.
        game = t._state.game
        t.branch_wall_bounds = (
            game.tile_index + len(later_draws),
            len(game.mahjong_tiles) - 1,
        )
        t.branch_pair_seed = seed - case % 2
    return t, name, pair
