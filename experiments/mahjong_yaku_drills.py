"""WI hand exercises. Reserve physical copies and reach offers by engine actions.

One pass through the catalogue starts at a real scoring offer. The next
starts earlier where there is a choice of how to preserve or pursue the hand.
Neither pass assigns the learner a move or grants a synthetic reward.
"""

from random import Random

from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS, YAKUS
from vlm_rl.envs.mahjong.hands import ORPHANS, waits

# The hanchan stops after West. Seat North (13) remains available. Neither
# ranked preset awards renhou (36). Bonuses are extra exercises, not yaku.
RANKED = tuple(i for i in range(52) if i not in (17, 36))
STACK, COUNTED, NAGASHI = range(55, 58)
CATALOGUE = (*RANKED, 52, 53, 54, STACK, COUNTED, NAGASHI)


def target(index, seed):
    block, offset = divmod(index, len(CATALOGUE))
    order = list(CATALOGUE)
    Random(f"yaku-coverage:{seed}:{block}").shuffle(order)
    return order[offset], bool(block % 2)


def name(k):
    if k in (STACK, COUNTED, NAGASHI):
        return ("stacked", "counted", "nagashi")[k - STACK]
    prefix = "seat_" if 10 <= k <= 13 else "round_" if 14 <= k <= 17 else ""
    return prefix + YAKUS[k].replace(" ", "_")


# Completed shapes, before removing the specified winning tile. Permuting
# the three numbered suits preserves each pattern except all-green.
BASE = "234m 345p 678s 234s 55p"
PATTERNS = {
    9: "234234m 456p 789s 55s",
    22: "11m 44m 77m 22p 55p 88s 33s",
    23: "123m 789p 123s 999s 55z",
    24: "123456789m 456p 22s",
    25: "345m 345p 345s 678p 99m",
    26: "222m 222p 222s 678p 99m",
    28: "111m 333p 666s 777s 99p",
    29: "333m 444p 777s 123m 11z",
    30: "55566677z 123m 456s",
    31: "111m 999p 111s 555z 99m",
    32: "123123m 456456p 99s",
    33: "123m 789p 123s 999s 11m",
    34: "123456789m 555z 33m",
    35: "111234567m 678m 99m",
    39: "555666777z 123m 44p",
    40: "222m 444p 666s 888s 33m",
    41: "222m 444p 666s 888s 33m",
    42: "11223344556677z",
    43: "234234666888s 66z",
    44: "111999m 111999p 11s",
    45: "11123455678999m",
    46: "11123455678999m",
    47: "119m 19p 19s 1234567z",
    48: "119m 19p 19s 1234567z",
    49: "111222333444z 33s",
    50: "11122233344z 345p",
    STACK: "11122233344z 555z",
    COUNTED: "234234567567m 88m",
}
# Ron on the fourth triplet avoids an unintended four concealed triplets.
RON = {28: "7s", 31: "5z", 44: "9p", 49: "4z", STACK: "5z"}


WIN_TILE = {**RON, 7: "2m", 40: "8s", 45: "4m", 46: "5m", 48: "1m"}


def yakuman_choice(seed):
    """Evaluation only. Ordinary sanankou or suuankou tanki from the same draw."""
    return _build(seed, 169, 41, True, "tenhou", ordinary=True)


def _build(seed, game_type, k, earlier, rules, *, ordinary=False):
    rand = Random(f"wi-wall:{seed}:{k}")
    suits = rand.sample((0, 9, 18), 3) if k != 43 else [0, 9, 18]
    offsets = dict(zip("mps", suits, strict=True), z=27)

    def tiles(text):
        return [
            offsets[group[-1]] + int(rank) - 1
            for group in text.split()
            for rank in group[:-1]
        ]

    dealer = rand.randrange(4)
    wind = k - 14 if 14 <= k <= 16 else rand.randrange(2)
    relative = k - 10 if 10 <= k <= 13 else 0
    if k in (3, 5, 38, NAGASHI):
        relative = 1
    tradeoff = (k == STACK and earlier) or ordinary
    if tradeoff:
        # South 4. A single yakuman tsumo swings 64k against the leader.
        dealer, wind = 3, 1
    seat = (dealer + relative) % 4
    hands = {}
    indicator = None
    reach_at = None
    kan_at = []
    win_kind = "tsumo"
    if ordinary:
        hands[seat] = tiles("222m 444666s 11z 23p")
        draws = tiles("1z")
        indicator = tiles("6z")[0]
    elif tradeoff:
        # Daisangen with 11m 23p, draws a third 1m. Keep a wide 1p/4p
        # wait or retain all four triplets for suuankou tanki as well.
        hands[seat] = tiles("555666777z 11m 23p")
        draws = tiles("1m")
    elif k == 3:
        # Dealer calls pon from North. South has no yaku on that discard
        # and can rob the fourth copy after the dealer's next draw.
        hands[dealer] = tiles("331579m 1368p 279s")
        hands[seat] = tiles("12m 234p 234678s 11z")
        draws = tiles("567z 3m 432z 3m")
        win_kind = "ron"
    elif k in (4, 27, 51):
        n = {4: 1, 27: 3, 51: 4}[k]
        kan_at = tiles("1m 4p 7s 9m")[:n]
        hands[seat] = kan_at * 3 + tiles(
            {1: "234m 678p 345s 5z", 3: "234m 5z", 4: "5z"}[n]
        )
        # Every ankan consumes an indicator then a replacement draw.
        draws = [x for face in kan_at for x in (face, None)] + [31]
    elif k == NAGASHI:
        hands[seat] = tiles("234567m 345p 2345s")
        draws = [None] * 70
        stock = list(ORPHANS) * 4
        rand.shuffle(stock)
        draws[1::4] = stock[:18]
    else:
        if 10 <= k <= 20:
            face = 27 + k - (10 if k <= 13 else 14)
            complete = [face] * 3 + tiles("234m 456p 678s 33p")
        else:
            complete = tiles(PATTERNS.get(k, BASE))
        win = tiles(WIN_TILE[k])[0] if k in WIN_TILE else complete[-1]
        complete.remove(win)
        hands[seat] = complete
        if k in (1, 2, 21, 53):
            reach_at = 0 if k == 21 else 4
        if k in (5, 6):
            draws = [None] * 69 + [win]
        elif k in (37, 38):
            draws = [None] * relative + [win]
        elif k in RON:
            draws = [None] * 3 + [win]
        else:
            draws = [None] * ((reach_at or 0) + 4 + relative) + [win]
        if k in RON or k == 6:
            win_kind = "ron"
        if k in (52, COUNTED):
            indicator = tiles("1m")[0]
        if k == 53:
            draws.append(tiles("1m")[0])

    def wall_setup(wall, _rng):
        pool = list(wall)

        def take(face):
            return pool.pop(next(i for i, t in enumerate(pool) if t // 4 == face))

        if k == 54:
            red = next(t for t in AKADORAS if t // 4 in hands[seat])
            pool.remove(red)
            hands[seat].remove(red // 4)
        reserved = {s: [take(f) for f in hand] for s, hand in hands.items()}
        if k == 54:
            reserved[seat].append(red)
        prefix = [None if f is None else take(f) for f in draws]
        d = take(indicator) if indicator is not None else pool.pop()
        # Never set up a furiten ron. Avoid winning prematurely on a reach
        # declaration. Passes before a later draw do not cause lasting furiten.
        avoid = set(
            waits([sum(t // 4 == i for t in reserved[seat]) for i in range(34)])
        )
        for i, x in enumerate(prefix):
            if x is None:
                prefix[i] = pool.pop(
                    next(
                        j
                        for j, t in enumerate(pool)
                        if (i >= 4 or t // 4 < 27)
                        and (i % 4 != relative or t // 4 not in avoid)
                    )
                )
        for s in range(4):
            if s not in reserved:
                reserved[s] = pool[-13:]
                del pool[-13:]
            rand.shuffle(reserved[s])
        wall[:] = [d, *(x for s in range(4) for x in reserved[s]), *prefix, *pool]

    class Exercise(Table):
        def deal(self):
            self.board.oya = dealer
            self.board.current_round = 4 * wind + dealer
            if tradeoff:
                self.board.player_scores[:] = (
                    [500, 240, 210, 50] if ordinary else [700, 150, 110, 40]
                )
            super().deal()

    t = Exercise((), seed, game_type, wall_transform=wall_setup, rules=rules)
    t._state.game.wall_transform = None

    def seek(s, kind, face=None):
        # Setup follows only legal discard and pass decisions. Simultaneous
        # ron, chi, kan and abort offers may precede the intended response.
        while t.phase == "play":
            if t.turn == s:
                for i, c in enumerate(t.choices):
                    if c.kind == kind and (face is None or c.tiles[0] // 4 == face):
                        return i
            if t.choices[0].kind != "pass":
                break
            t.play(0)
        raise RuntimeError(f"missing {kind} at {name(k)} seed {seed}")

    def discard(s, kind="discard"):
        seek(s, "discard")
        drawn = t.observation.hand[-1]
        return next(
            i for i, c in enumerate(t.choices) if c.kind == kind and c.tiles == (drawn,)
        )

    if tradeoff:
        wide, narrow = tiles("1z 2p" if ordinary else "1m 2p")
        return t, (seek(seat, "discard", wide), seek(seat, "discard", narrow)), "width"
    if k == 3:
        for i in range(4):
            t.play(discard((dealer + i) % 4))
        t.play(seek(dealer, "pon"))
        t.play(0)
        for i in (1, 2, 3):
            t.play(discard((dealer + i) % 4))
        t.play(seek(dealer, "chakan"))
    elif kan_at:
        for j, face in enumerate(kan_at):
            action = seek(seat, "ankan", face)
            if earlier and j == len(kan_at) - 1:
                return t, (0, action), "kan"
            t.play(action)
    else:
        last = len(draws) - 1 - int(k == 53)
        if win_kind == "ron":
            last += 1
        if k == NAGASHI:
            last = 69
        for i in range(last):
            s = (dealer + i) % 4
            a = discard(s)
            if i == reach_at:
                r = discard(s, "riichi")
                if earlier:
                    return t, (a, r), "reach"
                a = r
            elif (
                earlier
                and s == seat
                and i == relative
                and k not in (5, 6, NAGASHI)
                and reach_at is None
            ):
                # Compare distinct legal tile faces, not physical duplicates.
                other = next(
                    j
                    for j, c in enumerate(t.choices)
                    if c.kind == "discard"
                    and c.tiles[0] // 4 != t.choices[a].tiles[0] // 4
                )
                return t, (a, other), "keep"
            t.play(a)
    if k == NAGASHI:
        a = discard(seat)
        b = next(
            j
            for j, c in enumerate(t.choices)
            if c.kind == "discard" and c.tiles[0] // 4 not in ORPHANS
        )
        return t, (a, b), "river"
    a = seek(seat, win_kind)
    offer = t.observation.win
    if k < 52 and k not in offer.yaku:
        raise RuntimeError(f"{name(k)} missing in {offer.yaku} on {seed}")
    return t, (0, a), "win"


def exercise(seed, game_type, k, earlier=False, *, rules="tenhou"):
    if k not in CATALOGUE:
        raise ValueError("unsupported exercise")
    t, pair, phase = _build(seed, game_type, k, earlier, rules)
    if phase in ("keep", "reach", "kan"):
        # Remove the scripted future after the desired decision is reached.
        # The learner may still miss a wait or be overtaken by another seat.
        game = t._state.game
        Random(f"free-wall:{seed}").shuffle(game.mahjong_tiles[game.tile_index :])
    elif k == 53:
        # Ura is invisible to the players. Preserve this particular exercise
        # when PRISM resamples the unused wall after a win offer.
        game = t._state.game
        t.branch_wall_bounds = (game.tile_index + 1, len(game.mahjong_tiles))
    return t, pair, phase
