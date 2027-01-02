"""Additional own-hand routes shared by the WU policy and centralized critic.

Replay retains 232 shorts per quote. In the 34 immediate-wait words, bit
zero is still a wait. Bits 1..11 are draw improvements. The first eight
high nibbles independently carry missing-tile costs, zero if impossible.
Only the draw axis and last three goals need a suit permutation.
"""

import torch
from torch import nn

from . import extra_routes, wu_suits
from . import yaku_distance as yd

N = len(extra_routes.DETAILS)
SUBTYPES = len(extra_routes.SUBTYPES)


def install(actions):
    with torch.random.fork_rng(devices=[]):
        reader = actions.outcomes
        reader.details = nn.Linear(4 * N, reader.extra.out_features, bias=False)
        gate = actions.draw_encoder
        gate.details = nn.Linear(N, gate.project.out_features, bias=False)
        nn.init.zeros_(reader.details.weight)
        nn.init.zeros_(gate.details.weight)


def _plan_rows(rows, slots, branches):
    """One row per continuation, regardless of its red/plain and ron/tsumo quotes.

    Unresolved previews can have several follow-up cuts for a single parent.
    The final decline plan reuses the ordinary cut chosen during preview.
    """
    parent = rows[..., yd.PARENT]
    cut = rows[..., yd.FOLLOWUP]
    first = torch.ones_like(parent, dtype=torch.bool)
    first[:, 1:] = (parent[:, 1:] != parent[:, :-1]) | (cut[:, 1:] != cut[:, :-1])
    first &= parent > 0
    order = first.long().cumsum(1).masked_fill(~first, 0)
    ids = torch.arange(parent.size(1), device=rows.device)
    pos = parent.new_zeros(len(rows), slots.size(1) + 1)
    pos.scatter_reduce_(1, order, ids.expand_as(parent), "amax")
    plain = (parent == branches[:, :1]).long().argmax(1, keepdim=True)
    decline = (branches[:, :1] > 0) & (
        torch.arange(slots.size(1), device=rows.device) == first.sum(1, keepdim=True)
    )
    return torch.where(decline, plain, pos[:, 1:])


@torch.no_grad()
def features(rows, state, slots, branches, suits):
    words = rows[..., yd.IMMEDIATE : yd.WAIT_END].short()
    distance = ((words[..., :SUBTYPES] >> 12) & 15) - 1
    # The mixed and pure routes already carry the exact distance in each
    # suit. Unreachable routes use zero han, not a zero distance.
    flush = rows[..., yd.WIDTH : yd.IMPROVING].unflatten(-1, (3, len(yd.ROUTES), 2))
    flush = flush[..., :2, :]
    best = flush[..., 0].masked_fill(flush[..., 1] == 0, 99).amin(-1)
    best = best.masked_fill(best == 99, -1)
    if suits is not None:
        best = wu_suits.gather(best, suits.order, -1)
    distance = torch.cat((distance, best), -1)
    flags = (words >> 1) & ((1 << N) - 1)
    if suits is not None:
        shifts = SUBTYPES + suits.order[:, None, None]
        perm = (flags[..., None] >> shifts) & 1
        flags = (
            (flags & 255)
            | (perm[..., 0] << 8)
            | (perm[..., 1] << 9)
            | (perm[..., 2] << 10)
        ).short()
    # Split unseen copies by whether this draw also improves shanten,
    # matching the existing 9 extra route widths. Ignore hidden opponents.
    left = (4 - 4 * state[:, 54:88].float()).clamp(0, 4)
    left = left / left.sum(-1, keepdim=True).clamp_min(1)
    chunks = rows[..., yd.EXTENDED_END : yd.EXTENDED_END + 3]
    bits = torch.arange(12, device=rows.device)
    aligned = ((chunks[..., None] >> bits) & 1).flatten(-2)[..., :34]
    mass = torch.stack((1 - aligned, aligned), -2) * left[:, None, None]
    shifts = torch.arange(N, device=rows.device, dtype=flags.dtype)
    improve = ((flags[..., None] >> shifts) & 1).float()
    widths = (mass @ improve).flatten(-2)
    facts = torch.cat((distance >= 0, distance.clamp_min(0) / 13, widths), -1)

    pos = _plan_rows(rows, slots, branches)
    selected = flags.gather(1, pos[..., None].expand(-1, -1, 34))
    if suits is not None:
        selected = wu_suits.gather(selected, suits.faces, -1)
    return facts, selected.masked_fill(slots[..., None] == 0, 0)


def draw_bits(flags):
    shifts = torch.arange(N, device=flags.device, dtype=flags.dtype)
    return (flags[..., None] >> shifts) & 1
