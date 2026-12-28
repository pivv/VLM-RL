"""Public evidence of furiten, by physical hand tile and relative opponent."""

import numpy as np
import torch
from torch.nn import functional as F

from .constants import PAD_HAND

RIVER, AFTER_RIICHI, SAME_CYCLE = 1, 2, 3
SAFETY_WIDTH = 3 * 3
WAIT_SAFETY = 3 * 2  # river and post-riichi passage, per rival
NEAR_SAFETY = 4 * (1 + WAIT_SAFETY)  # own river as well, offsets -2,-1,+1,+2


def durable_reads(events, ids, waits, indices, discard, riichi, *, current=False):
    """Public facts for neighbors and quoted waits, including faces not held.

    Use the full river even after riichi. A tile another player can safely
    discard against a third party may still win for us. These are features,
    never a mask on our own ron. Temporary safety expires on a later turn.
    """
    role, seat = events[..., 0], events[..., 5]
    face = (events[..., 1] - 1) % 34
    move = (role == discard) | (role == riichi)
    # Age 1 is the newest public event. Padding and indicators are not moves.
    age = events[..., 6]
    last = age.new_full((len(events), 4 * 34), 256)
    last.scatter_reduce_(
        1, seat * 34 + face, age.masked_fill(~move, 256), reduce="amin"
    )
    last = last.view(-1, 4, 34)
    river = last < 256
    declared = age.new_zeros((len(events), 4))
    declared.scatter_reduce_(1, seat, age.masked_fill(role != riichi, 0), reduce="amax")
    passed = (last.amin(1, keepdim=True) < declared[:, 1:, None]) & ~river[:, 1:]
    rival = torch.stack((river[:, 1:], passed), -1).transpose(1, 2).flatten(2)
    table = torch.cat((river[:, :1].transpose(1, 2), rival), -1)
    batch = torch.arange(len(events), device=events.device)[:, None]
    offsets = indices[(ids - 1) % 34]
    offsets = torch.cat((offsets[..., :2], offsets[..., 3:]), -1)
    near = F.pad(table, (0, 0, 0, 1))[batch[..., None], offsets].flatten(2)
    quoted = rival[batch, (waits - 1) % 34]
    result = near & (ids > 0)[..., None], quoted & (waits > 0)[..., None], table
    if not current:
        return result
    # The river prediction describes the present turn only. Age decreases
    # towards the newest play. Melds restart the caller's temporary safety.
    latest = age.new_full((len(events), 4), 256)
    latest.scatter_reduce_(1, seat, age.masked_fill(age == 0, 256), reduce="amin")
    latest_discard = last.amin(1, keepdim=True)
    cycle = latest_discard < latest[..., None]
    return (*result, river | (latest_discard < declared[..., None]) | cycle)


# Per target in observer-relative order: river, after declaration, same
# cycle, already declared. Last three channels refer to the discarder.
RIVER_CONTEXT = 4 * 4 + 3


def discard_context(events, dealers, discard, riichi):
    """Public evidence immediately BEFORE each historic discard, [B,T,19].

    The final table safety mask would leak later discards into early decisions.
    A called discard still belongs to its original river. Meld events advance
    the caller's turn but never add discards. Expanded rows of a meld are
    consecutive, so they leave the same evidence at the next discard.
    """
    role, seat = events[..., 0], events[..., 5]
    move = events[..., 6] > 0
    reach = role == riichi
    throw = (role == discard) | reach
    face = (events[..., 1] - 1) % 34
    owner = seat[..., None] == torch.arange(4, device=seat.device)
    step = torch.arange(1, seat.size(1) + 1, device=seat.device, dtype=torch.int32)[
        None, :, None
    ]

    def before(mask):
        # Use 0 for absent observations and number events from 1.
        last = (step * mask).cummax(1).values
        return F.pad(last[:, :-1], (0, 0, 1, 0))

    played = (face[..., None] == torch.arange(34, device=seat.device)) & throw[
        ..., None
    ]
    previous = before(played).gather(2, face[..., None])
    last_move = before(owner & move[..., None])
    declaration = before(owner & reach[..., None])
    declared = declaration > 0
    # Track each seat's river independently, including multiple owners of
    # the same face. Do not use a tile's physical copy number.
    per_seat = (owner[..., None] & played[:, :, None, :]).flatten(2)
    rivers = before(per_seat).unflatten(-1, (4, 34))
    river = (
        rivers.gather(-1, face[..., None, None].expand(-1, -1, 4, 1)).squeeze(-1) > 0
    )
    against = throw[..., None] & ~owner
    after = declared & (previous > declaration) & ~river
    cycle = (previous > last_move) & ~river & ~after
    evidence = torch.stack(
        (
            river & against,
            after & against,
            cycle & against,
            declared & throw[..., None],
        ),
        -1,
    )
    first = ~declared.any(-1)
    dealer = dealers.gather(1, seat).bool() & throw
    return torch.cat(
        (evidence.flatten(2), torch.stack((dealer, reach & first, reach & ~first), -1)),
        -1,
    ).to(dealers.dtype)


def face_safety(obs):
    """[4, 34] in absolute seat order. 0 means unknown. A safe discard can still be called or be a wait.

    Count called discards and collapse red fives to the same face. Only the
    current hand matters. A meld can change a non-riichi player's waits.
    """
    after = [set() for _ in range(4)]
    cycle = [set() for _ in range(4)]
    declared = set()
    for event in obs.history:
        seat = event.seat
        cycle[seat].clear()
        if event.kind in ("discard", "riichi"):
            face = event.tiles[0] // 4
            for other in range(4):
                if other != seat:
                    cycle[other].add(face)
                    if other in declared:
                        after[other].add(face)
            if event.kind == "riichi":
                declared.add(seat)

    result = np.zeros((4, 34), np.uint8)
    for seat in range(4):
        result[seat, list(cycle[seat])] = SAME_CYCLE
        result[seat, list(after[seat])] = AFTER_RIICHI
        result[seat, [t // 4 for t in obs.seats[seat].discards]] = RIVER
    return result


RESERVES = 8


def reserve_faces(obs):
    """Lasting public safety by relative seat and against all declared opponents.

    Same-cycle safety can expire before we next discard. Keep that information
    only in the existing immediate risk features.
    """
    from .wt_batch import prepared

    batch = prepared()
    if batch is not None and (row := batch.safety.get(id(obs))) is not None:
        return ((row[4] >> np.arange(4)[:, None]) & 1).astype(np.int16)
    safe = face_safety(obs)
    seats = [(obs.seat + i) % 4 for i in (1, 2, 3)]
    active = [i for i, s in enumerate(seats) if obs.seats[s].reached]
    masks = np.isin(safe[seats], (RIVER, AFTER_RIICHI))
    common = masks[active].all(0) if active else np.zeros(34, bool)
    return np.vstack((masks, common)).astype(np.int16)


def remaining_reserves(masks, counts):
    """For each opponent and the riichi intersection, kinds then physical copies."""
    n = np.asarray(counts, dtype=np.int16)
    return np.stack((masks @ (n > 0), masks @ n), axis=1).reshape(-1)


def tile_safety(obs):
    """[14, 3] for the acting player's physical hand."""
    from .wt_batch import prepared

    result = np.zeros((PAD_HAND, 3), np.uint8)
    hand = [t // 4 for t in obs.hand]
    batch = prepared()
    if batch is not None and (row := batch.safety.get(id(obs))) is not None:
        result[: len(hand)] = row[1:4, hand].T
        return result
    faces = face_safety(obs)
    for j in range(3):
        result[: len(obs.hand), j] = faces[(obs.seat + 1 + j) % 4, hand]
    return result
