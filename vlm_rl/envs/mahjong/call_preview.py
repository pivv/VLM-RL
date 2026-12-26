"""One deterministic discard under the rollout actor, using seat views only."""

from dataclasses import replace

import numpy as np

from .calls import chi_forbidden
from .env import Choice, PublicMove


def after_meld(obs, action):
    """Project only the immediate mandatory discard. No engine or wall access."""
    if action.kind not in ("chi", "pon"):
        raise ValueError("a replacement draw is not a mandatory discard")
    called = next(j for j, tile in enumerate(action.tiles) if tile not in obs.hand)
    offer = action.tiles[called]
    source = next(s for s, p in enumerate(obs.seats) if p.discards[-1:] == (offer,))
    base = offer // 4
    forbidden = chi_forbidden(base, called) if action.kind == "chi" else (base,)
    hand = tuple(t for t in obs.hand if t not in action.tiles)
    choices = tuple(Choice("discard", (t,)) for t in hand if t // 4 not in forbidden)
    seats = [replace(p, ippatsu=False) for p in obs.seats]
    giver = seats[source]
    seats[source] = replace(giver, called=giver.called[:-1] + (True,))
    me = seats[obs.seat]
    meld = (action.kind, source, called, action.tiles)
    seats[obs.seat] = replace(me, melds=(*me.melds, meld))
    move = PublicMove(obs.seat, action.kind, action.tiles, called=called, source=source)
    return replace(
        obs,
        hand=hand,
        choices=choices,
        seats=tuple(seats),
        drawn=False,
        history=(*obs.history, move),
        win=None,
    )


def requests(obs):
    """None identifies the two conditional discard sets at a declaration."""
    from .policy import FACE, PLAIN_FACE

    if obs.choices[0].kind == "discard":
        if any(a.kind == "riichi" for a in obs.choices):
            yield None, obs
        return
    if len(obs.hand) % 3 == 2:
        # Decline the draw offer and consider a discard. Further optional
        # offers before the discard remain independent real decisions.
        tiles = obs.hand[-1:] if obs.seats[obs.seat].reached else obs.hand
        yield (
            0,
            replace(
                obs, win=None, choices=tuple(Choice("discard", (t,)) for t in tiles)
            ),
        )
        return
    # Passing on another player's discard never reveals a new draw.
    faces = PLAIN_FACE if obs.game_type & 2 else FACE
    seen = set()
    for i, action in enumerate(obs.choices):
        if action.kind in ("chi", "pon"):
            key = action.kind, tuple(sorted(faces[t] for t in action.tiles))
            if key not in seen:
                seen.add(key)
                yield i, after_meld(obs, action)


def resolve(model, views, encode):
    """All hypothetical discards across all tables share one actor-only call.

    Keep the selected cut as a fact in the rollout, never as a training action.
    A declaration has two independent legal sets, including breaking tenpai
    when declining to declare. No optional response can recurse here.
    """
    cuts = [{} for _ in views]
    declarations = {}
    standing = {}
    jobs = []
    for b, obs in enumerate(views):
        for i, post in requests(obs):
            if len(post.choices) == 1:
                cuts[b][i] = post.choices[0].tiles[0]
                continue
            encoded = encode(post, {})
            if i == 0 and obs.drawn:
                # The pre-draw board reference must be independent of which
                # tile the preview actor chooses to discard after declining.
                standing[b] = encoded.draw_faces
            if i is not None and np.count_nonzero(encoded.choices[:, 0]) == 1:
                cuts[b][i] = post.choices[0].tiles[0]
            else:
                jobs.append((b, i, post, encoded))
    if jobs:
        selected = model.greedy_previews([job[3] for job in jobs])
        for (b, i, post, encoded), (plain, reach) in zip(jobs, selected, strict=True):
            if i is None:
                declarations[b] = replace(
                    encoded,
                    declaration_cuts=np.asarray([plain + 1, reach + 1], np.int16),
                )
            else:
                cuts[b][i] = post.choices[plain].tiles[0]
    results = [
        declarations[b] if b in declarations else encode(obs, cuts[b])
        for b, obs in enumerate(views)
    ]
    for b, reference in standing.items():
        results[b] = replace(results[b], draw_faces=reference)
    return results
