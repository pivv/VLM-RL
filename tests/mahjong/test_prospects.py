from random import Random

import numpy as np

from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import ORPHANS
from vlm_rl.envs.mahjong.prospects import GOALS, discard_routes, routes

from .test_riichi_kan import deal

VALUABLE = (27, 31, 32, 33)
EMPTY = (0,) * 34


def reference(counts, fixed, chi=False):
    values = yd.distances(counts, fixed, VALUABLE, chi=chi, open_simple=True)
    suit = yd.suit_routes(counts, fixed, VALUABLE, any(fixed))
    for i in range(3):
        for j in range(2):
            k = (i * len(yd.ROUTES) + j) * 2
            values += (suit[k] if suit[k + 1] else -1,)
    return np.array(values)


def test_yaku_distances_and_draws_against_independent_draw_discard_search():
    rand = Random(1222)
    for i in range(12):
        melds = [[], [0, 1, 2], [31] * 3, [26] * 3 + [27] * 3][i % 4]
        fixed = tuple(melds.count(i) for i in range(34))
        pool = [i for i in range(34) for _ in range(4 - fixed[i])]
        hand = rand.sample(pool, 13 - len(melds))
        counts = tuple(hand.count(i) for i in range(34))
        chi = 0 in melds
        paths = routes(counts, fixed, VALUABLE, chi=chi, open_simple=True)
        d = reference(counts, fixed, chi)
        assert np.array_equal([p.shanten for p in paths], d)
        if i >= 4:
            continue
        # For positive distances, a useful draw admits a strictly better discard.
        for take in range(34):
            if counts[take] + fixed[take] >= 4:
                continue
            after = []
            for drop in set(hand):
                c = list(counts)
                c[take] += 1
                c[drop] -= 1
                after.append(reference(tuple(c), fixed, chi))
            best = np.min(after, axis=0)
            for k, p in enumerate(paths):
                if p.shanten > 0:
                    assert bool(p.improving & (1 << take)) == (best[k] < d[k]), (
                        i,
                        GOALS[k],
                        take,
                    )


def test_kokushi_considers_thrown_tile_and_visible_indicator():
    t = deal(list(ORPHANS), [1])
    assert t.choices[1].kind == "yao9"
    t.play(0)
    # The fixed indicator in deal() is South, one of our 13 waits.
    widths = discard_routes(t.observation)[1]
    assert widths[GOALS.index("kokushi")].tolist() == [0, 13, 38, 38]


def test_chiitoi_can_advance_without_improving_the_general_hand():
    counts = tuple([1] * 9 + [1, 1, 1, 0, 1] + [0] * 20)
    paths = routes(counts, EMPTY, VALUABLE, chi=False, open_simple=True)
    assert paths[3].shanten == 6
    assert paths[3].improving.bit_count() == 13
    assert paths[3].improving & (1 << 1)
    assert not (yd.distance(counts)[1] & (1 << 1))
