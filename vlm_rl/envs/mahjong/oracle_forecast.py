"""Pre-action, four-seat structural evidence for the WU critic only.

The native table always knows current waits. For non-tenpai shapes reuse
the resolved plan of the last actual discard, never a hypothetical preview.
No wall, hidden indicators, future labels, policy logits or Q enter this cache.
"""

import torch
from torch import nn
from torch.nn.functional import pad

from . import table_context as tc
from . import yaku_distance as yd
from .constants import PAD_HAND

# Field 21, stored for both collection and shuffled training. Relative seat
# zero has its own hand in the public input. 78 bytes per seat, including
# exact current quotes indexed by physical discard (red fives stay distinct).
FLAGS, DIST, MAP, QUOTES = 14, 15, 16, 50
WIDTH = QUOTES + 2 * PAD_HAND
_KEY = 3 + PAD_HAND + 9  # round/dealer/honba, concealed ids, count and four sets


def _key(rows, players, standing, cut):
    hand = players[..., 1:15]
    visible = torch.arange(PAD_HAND, device=rows.device) < standing[..., None]
    # A turn starts from the 13-equivalent shape, before the appended draw.
    hand = hand.masked_fill(~visible | (hand == cut[..., None]), 255)
    return torch.cat(
        (
            rows[:, None, :3].expand(-1, players.size(1), -1),
            hand.sort(-1).values,
            players[..., 19:28],
        ),
        -1,
    )


def _cache(pool, rows):
    if not hasattr(pool, "standing_plans"):
        # Each lane alternates between two native state slots.
        pool.standing_plans = rows.new_zeros(len(pool.states) // 2 * 4, _KEY + 35)
    return pool.standing_plans


def _relative(rows):
    return (rows[:, 17:18].long() + torch.arange(4, device=rows.device)) % 4


@torch.no_grad()
def packet(rows, codes, pool=None, slots=None, targets=None):
    relative = _relative(rows)
    p = (
        rows[:, 40:152]
        .reshape(-1, 4, 28)
        .gather(1, relative[..., None].expand(-1, -1, 28))
    )
    flags = p[..., 17]
    standing = p[..., 0] - (flags & 1)
    # Immediately after chi/pon there is no standing hand until the cut.
    valid = standing + 3 * p[..., 19] == 13
    f = torch.arange(34, device=rows.device)
    waits = (p[..., 15:17].index_select(2, f // 17) >> (f % 17)) & 1
    result = codes.new_zeros(len(rows), 4, WIDTH)
    result[:, 1:, :14] = codes
    result[:, :, FLAGS] = valid * (1 | ((flags & 96) >> 4))
    result[:, :, MAP:QUOTES] = waits * valid[..., None]
    if pool is not None:
        ids = 4 * (slots[:, None] // 2) + relative
        saved = _cache(pool, rows).index_select(0, ids.flatten()).view(len(rows), 4, -1)
        key = _key(rows, p, standing, torch.full_like(standing, -1))
        hit = valid & (saved[..., _KEY] > 0) & (saved[..., :_KEY] == key).all(-1)
        result[:, :, DIST:QUOTES] |= (saved[..., _KEY:] * hit[..., None]).byte()
    # These are quotes from the CURRENT discard menu, before policy sampling.
    # wu_resident::targets prices only legal cuts against a ready rival.
    # 0 unknown, 1 checked but cannot ron, 1+payment in 100-point units.
    raw = getattr(targets, "device", None)
    if raw is None:
        raw = getattr(targets, "host", None)
    if raw is not None:
        q = torch.as_tensor(raw, device=rows.device)[:, :820].reshape(-1, 4, 205)[:, :3]
        pay = (q[..., 35:49] >= 0) * (1 + q[..., 49:63].clamp_min(0))
        result[:, 1:, QUOTES::2] = pay & 255
        result[:, 1:, QUOTES + 1 :: 2] = pay >> 8
    return result


@torch.no_grad()
def remember(dispatch, inputs, actions):
    """One vectorized lookup per real choice, no extra shanten/score search."""
    slots, rows = dispatch.standing_source
    del dispatch.standing_source
    choices, outcomes, plans, links = (inputs[i] for i in (2, 7, 17, 18))
    action = actions[:, None]
    # Native Cut and Reach both remove one physical tile. Other decisions
    # have no post-discard plan, even when a greedy preview exists.
    code = rows.gather(1, 152 + 2 * action) & 15
    cut = rows.gather(1, 153 + 2 * action) & 255
    kind, decl = choices[..., 0], choices[..., 1]
    special = (kind > 1) | ((kind == 1) & (decl == 1))
    pointer = torch.where(
        special, tc.HAND_CAPACITY + special.long().cumsum(1), choices[..., 2]
    )
    match = links == pointer.gather(1, action)
    which = match.long().argmax(1, keepdim=True)
    plan = plans.gather(1, which[..., None, None].expand(-1, -1, 34, 4)).squeeze(1)
    parent = outcomes[..., yd.PARENT] == action + 1
    first = parent.long().argmax(1, keepdim=True)
    distance = outcomes[..., yd.SHANTEN].gather(1, first)
    known = outcomes[..., yd.KNOWN].gather(1, first)
    valid = (
        ((code == 1) | (code == 2))
        & (known > 0)
        & parent.any(1, True)
        & match.any(1, True)
    )
    # Do not retain old widths, point quotes or draw probabilities. They
    # depend on the stock, river and ippatsu at the time of that discard.
    flags = (
        ((plan[..., 3] & 32) >> 4)
        | ((plan[..., 0] != 0).int() << 2)
        | ((plan[..., 1] != 0).int() << 3)
    )
    turn = rows[:, 17:18].long()
    p = rows[:, 40:152].reshape(-1, 4, 28).gather(1, turn[..., None].expand(-1, -1, 28))
    key = _key(rows, p, p[..., 0], cut).squeeze(1)
    update = torch.cat((key, distance.int() + 1, flags), 1)
    ids = 4 * (slots // 2) + turn.flatten()
    cache = _cache(dispatch.pool, rows)
    cache.index_copy_(0, ids, torch.where(valid, update, cache.index_select(0, ids)))


def facts(packet, stock):
    # The same units, flags and projection for all seats. A dead wait still
    # identifies tenpai, but contributes zero available copies.
    flags = packet[..., FLAGS]
    bits = packet[..., MAP:QUOTES]
    masks = ((bits[..., None] >> torch.arange(4, device=bits.device)) & 1).to(
        stock.dtype
    )
    left = stock[:, None, :, 3:4]
    ready = masks[..., 0].amax(2)
    known = (packet[..., DIST] > 0) | ready.bool()
    distance = (packet[..., DIST].float() - 1).clamp_min(0)
    seats = torch.stack(
        (
            (flags & 1) != 0,
            (flags & 2) != 0,
            (flags & 4) != 0,
            ready,
            known,
            distance / 8,
        ),
        -1,
    )
    mass = masks * left
    seats = torch.cat((seats, mass.sum(2) / 34), -1)
    faces = torch.cat((masks[..., :1], mass), -1).transpose(1, 2).flatten(2)
    return seats, faces


class Forecast(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.seat = nn.Linear(10, width, bias=False)
        self.face = nn.Linear(4 * 5, width, bias=False)
        self.payment = nn.Linear(3 * 3, width, bias=False)

    def forward(self, packet, stock, hand, *, live=None):
        seats, faces = facts(packet, stock)
        seat_update = self.seat(seats)
        if live is not None:
            # facts stores structural wait mass in units of 34 * 4 copies.
            # The mover's probability depends on the cut and goes on its action.
            remaining = stock[..., 3].sum(1, keepdim=True).clamp_min(0.25)
            chance = seats[:, 1:, 6:7] * (34 * live / remaining)[..., None]
            seat_update = seat_update + pad(self.draw(chance), (0, 0, 1, 0))
        quotes = (
            packet[:, 1:, QUOTES::2].float()
            + 256 * packet[:, 1:, QUOTES + 1 :: 2].float()
        )
        evidence = torch.stack(
            (quotes > 0, quotes > 1, ((quotes - 1).clamp_min(0) / 80).asinh()), -1
        )
        delta = self.payment(evidence.transpose(1, 2).flatten(2))
        hand = hand + pad(delta, (0, 0, 1, hand.size(1) - 1 - PAD_HAND))
        return seat_update, self.face(faces), hand
