"""Public evidence of furiten, by physical hand tile and relative opponent."""

import numpy as np
import torch
from torch.nn import functional as F

from .constants import PAD_HAND

RIVER, AFTER_RIICHI, SAME_CYCLE = 1, 2, 3
SAFETY_WIDTH = 3 * 3
WAIT_SAFETY = 3 * 2  # river and post-riichi passage, per rival
NEAR_SAFETY = 4 * (1 + WAIT_SAFETY)  # own river as well, offsets -2,-1,+1,+2
SOURCE_FIELDS = 4  # upstream, other two, unclaimed upstream, unclaimed other two
PASSAGE_FIELDS = 8  # river, post-riichi, cycle, one/many tsumogiri, chi/pon/daiminkan


def _river_timeline(events, discard, riichi):
    """Ages of visible discards by seat and face. Smaller means more recent."""
    role, seat, age = events[..., 0], events[..., 5], events[..., 6]
    face = (events[..., 1] - 1) % 34
    move = (role == discard) | (role == riichi)
    last = age.new_full((len(events), 4 * 34), 256)
    last.scatter_reduce_(
        1, seat * 34 + face, age.masked_fill(~move, 256), reduce="amin"
    )
    declared = age.new_zeros((len(events), 4))
    declared.scatter_reduce_(1, seat, age.masked_fill(role != riichi, 0), reduce="amax")
    return last.view(-1, 4, 34), declared


def _last_turn(seat, age):
    latest = age.new_full((len(age), 4), 256)
    latest.scatter_reduce_(1, seat, age.masked_fill(age == 0, 256), reduce="amin")
    return latest


def passage_fields(events, reader, *, pending=None):
    """Public [batch, seat, face, evidence] for the 34 queries of each seat.

    No private pass decisions or hidden waits. A tsumogiri renews the turn
    but preserves the standing hand. Its earlier passages are weak evidence
    only. A declaration can change yaku even on a drawn discard.
    """
    role, seat, age, flag = (events[..., i] for i in (0, 5, 6, 7))
    last, declared = _river_timeline(events, reader.discard, reader.riichi)
    newest = last.amin(1, keepdim=True)
    latest = _last_turn(seat, age)
    river = last < 256
    after = (newest < declared[..., None]) & ~river
    cycle = (newest < latest[..., None]) & ~river & ~after

    drawn = (role == reader.discard) & (flag == 1)
    changed = _last_turn(seat, age.masked_fill(drawn, 0))
    prior = _last_turn(seat, age.masked_fill(age == latest.gather(1, seat), 0))
    unchanged = (
        (newest > latest[..., None]) & (newest < changed[..., None]) & ~river & ~after
    )
    once = newest < prior[..., None]

    # Expanded meld rows mark only the claimed tile with flag 2. The
    # original pon remains visible after a kakan, with no second claim.
    face = (events[..., 1] - 1) % 34
    taken = (role >= reader.chi) & (role <= reader.daiminkan) & (flag == 2)
    key = (seat * 34 + face) * 3 + (role - reader.chi)
    claims = age.new_zeros((len(age), 4 * 34 * 3 + 1))
    claims.scatter_(1, key.masked_fill(~taken, 4 * 34 * 3), 1)
    facts = torch.stack((river, after, cycle, unchanged & once, unchanged & ~once), -1)
    fields = (facts, claims[:, :-1].view(-1, 4, 34, 3).bool())
    if reader.discard_sources:
        from .response_decoder import GROUP

        # A claimed tile stays in the river. A separate record distinguishes
        # copies that passed everyone before this target declared riichi.
        # Neither flag implies the target held a legal combination.
        unclaimed = ((role == reader.discard) | (role == reader.riichi)) & (
            events[..., GROUP] == 0
        )
        if pending is not None:
            unclaimed &= (age != 1) | ~pending[:, None]
        # The oldest such discard suffices, including when the face was
        # repeated after declaration. Ages increase into the past.
        first = age.new_zeros(len(age), 4 * 34)
        first.scatter_reduce_(
            1, seat * 34 + face, age.masked_fill(~unclaimed, 0), reduce="amax"
        )
        first = first.view(-1, 4, 34)
        before = declared[..., None]
        sources = torch.stack(
            (
                river.roll(1, 1),
                river.roll(2, 1) | river.roll(3, 1),
                first.roll(1, 1) > before,
                torch.maximum(first.roll(2, 1), first.roll(3, 1)) > before,
            ),
            -1,
        )
        fields = (*fields, sources)
    return torch.cat(fields, -1)


def durable_reads(
    events, ids, waits, indices, discard, riichi, *, current=False, passage=None
):
    """Public facts for neighbors and quoted waits, including faces not held.

    Use the full river even after riichi. A tile another player can safely
    discard against a third party may still win for us. These are features,
    never a mask on our own ron. Temporary safety expires on a later turn.
    """
    if passage is None:
        last, declared = _river_timeline(events, discard, riichi)
        river = last < 256
        passed = (last.amin(1, keepdim=True) < declared[:, 1:, None]) & ~river[:, 1:]
        rival = torch.stack((river[:, 1:], passed), -1).transpose(1, 2).flatten(2)
        own = river[:, 0, :, None]
    else:
        rival = passage[:, 1:, :, :2].transpose(1, 2).flatten(2)
        own = passage[:, 0, :, :1]
    table = torch.cat((own, rival), -1)
    batch = torch.arange(len(events), device=events.device)[:, None]
    offsets = indices[(ids - 1) % 34]
    offsets = torch.cat((offsets[..., :2], offsets[..., 3:]), -1)
    near = F.pad(table, (0, 0, 0, 1))[batch[..., None], offsets].flatten(2)
    quoted = rival[batch, (waits - 1) % 34]
    result = near & (ids > 0)[..., None], quoted & (waits > 0)[..., None], table
    if not current:
        return result
    if passage is not None:
        return (*result, passage[..., :3].any(-1))
    # The river prediction describes the present turn only. Age decreases
    # towards the newest play. Melds restart the caller's temporary safety.
    latest = _last_turn(events[..., 5], events[..., 6])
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
    end = seat.size(1) + 1
    step = torch.arange(1, end, device=seat.device, dtype=torch.int32)[None]

    def before(mask):
        # Use 0 for absent observations and number events from 1.
        last = (step[..., None] * mask).cummax(1).values
        return F.pad(last, (0, 0, 1, 0))[:, :-1]

    # Group throws by face, then by time. Restore the preceding key to each
    # original position. Keys from earlier faces decode to a negative time.
    base = face.to(step.dtype) * end
    ordered, index = (base + step).masked_fill(~throw, -1).sort(1)
    preceding = F.pad(ordered, (1, 0), value=-1)[:, :-1]
    prior = torch.empty_like(ordered).scatter_(1, index, preceding)
    previous = (prior - base).clamp_min_(0)[..., None]
    last_move = before(owner & move[..., None])
    declaration = before(owner & reach[..., None])
    declared = declaration > 0
    # River membership needs only the first throw per (face, seat). Strict
    # comparison excludes the current discard and every later observation.
    first_throw = step.new_full((len(events), 34 * 4), end)
    first_throw.scatter_reduce_(
        1, face * 4 + seat, step.expand_as(face).masked_fill(~throw, end), reduce="amin"
    )
    times = first_throw.view(len(events), 34, 4).gather(
        1, face[..., None].expand(-1, -1, 4)
    )
    river = times < step[..., None]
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
