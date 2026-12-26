"""Static-shape discard features for jit/vmap. Uses only the observing seat."""

import jax.numpy as jnp
from mahjax.common.shanten import Shanten


# Local target index = 2 * concealed melds + pair. Pair cannot occur twice.
def _merge(left, right):
    i = jnp.arange(10)
    j = i[:, None] - i
    valid = (j >= 0) & (((j & 1) + (i & 1)) <= 1)
    return jnp.where(valid, left[..., None, :] + right[..., j.clip(0)], 100).min(-1)


def _cost(codes):
    rows = Shanten.CACHE_COSTS[Shanten.CACHE_INDEX[codes]]
    melds = rows[..., 0, :]
    return jnp.stack((melds, melds + rows[..., 1, :]), -1).reshape(*codes.shape, 10)


def discard_draws(hand):
    """Return [34] shanten and [34,34] draw mask. Absent discards use 14/false.

    Only 14 discard rows can matter. For a draw in one suit, carry forward
    the other three suits' combined costs. No host loop over 14 x 34 draws.
    """
    hand = hand.astype(jnp.int32)
    faces = jnp.arange(34)
    suit = faces // 9
    powers = 5 ** (jnp.where(faces < 27, 8, 6) - faces % 9)
    codes = jnp.zeros(4, jnp.int32).at[suit].add(hand * powers).at[3].add(5**9)
    drops = jnp.nonzero(hand, size=14, fill_value=34)[0]
    safe = drops.clip(0, 33)
    after = hand[None, :] - (safe[:, None] == faces)
    block = codes[None, :] - (suit[safe, None] == jnp.arange(4)) * powers[safe, None]
    block = jnp.where((drops < 34)[:, None], block, codes)
    costs = _cost(block)
    left = _merge(costs[:, 0], costs[:, 1])
    right = _merge(costs[:, 2], costs[:, 3])
    remaining = _merge(
        costs[:, jnp.array([1, 0, 3, 2])], jnp.stack((right, right, left, left), 1)
    )
    target = 2 * ((hand.sum() - 1) // 3) + 1
    needed = target - jnp.arange(10)
    rest = jnp.where(needed >= 0, remaining[..., needed.clip(0, 9)], 100)
    normal = (costs[:, 0] + rest[:, 0]).min(-1) - 1
    draw_codes = block[:, suit] + jnp.where(after < 4, powers, 0)
    can = (draw_codes >= 0) & (draw_codes < Shanten.CACHE_INDEX.shape[0])
    cost = _cost(jnp.where(can, draw_codes, 0)) + rest[:, suit, :]
    improves = (cost.min(-1) - 1 < normal[:, None]) & (after < 4)
    # Seven pairs and orphan hands require a full concealed hand.
    full = hand.sum() == 14
    kinds = (after > 0).sum(-1)
    pairs = jnp.where(full, 6 - (after >= 2).sum(-1) + jnp.maximum(7 - kinds, 0), 99)
    pair_draw = (after == 1) | ((after == 0) & (kinds[:, None] < 7))
    terminals = (faces >= 27) | (faces % 9 == 0) | (faces % 9 == 8)
    dup = ((after >= 2) & terminals).any(-1)
    orphan = jnp.where(
        full, ((after == 0) & terminals).sum(-1) - dup.astype(jnp.int32), 99
    )
    orphan_draw = terminals & ((after == 0) | (~dup[:, None]))
    best = jnp.minimum(normal, jnp.minimum(pairs, orphan))
    useful = (
        ((normal == best)[:, None] & improves)
        | ((pairs == best)[:, None] & pair_draw)
        | ((orphan == best)[:, None] & orphan_draw)
    )
    shanten = jnp.full(35, 14, jnp.int32).at[drops].set(best)[:34]
    mask = jnp.zeros((35, 34), bool).at[drops].set(useful)[:34]
    valid = (hand.sum() % 3) == 2
    return jnp.where(valid, shanten, 14), mask & valid


def tile_context(hand, seen):
    """[34,8] unseen window, improving kinds/copies and same-shanten deficit."""
    faces = jnp.arange(34)[:, None]
    offset = jnp.arange(-2, 3)
    ids = faces + offset
    local = (offset == 0) | ((faces < 27) & (ids // 9 == faces // 9))
    unseen = 4 - seen.astype(jnp.int32)
    window = jnp.where(local, unseen[ids.clip(0, 33)] / 4, -1.0)
    shanten, draws = discard_draws(hand)
    kinds = (draws & (unseen > 0)).sum(-1)
    copies = draws.astype(jnp.int32) @ unseen
    widest = jnp.where(shanten[:, None] == shanten, copies, 0).max(-1)
    widths = jnp.stack((kinds / 10, copies / 32, (copies - widest) / 32), -1)
    return jnp.concatenate((window, widths), -1)
