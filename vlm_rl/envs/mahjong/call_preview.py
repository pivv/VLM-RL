"""One deterministic discard under the rollout actor, using seat views only."""

from dataclasses import replace

import numpy as np

from .calls import chi_forbidden
from .env import Choice, PublicMove
from .preview_reuse import Batch

# One-based hand slot for an unchanged forced discard, otherwise zero.
# The rest are the selected post-action, pre-discard estimates (3 rivals x 4).
# Plus own public readiness after calling, and readiness/wait after the
# selected follow-up when there is a priced wait. Old archives stop at 13.
RISK_WIDTH = 1 + 3 * 4 + 3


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


def resolve(model, views, encode, *, planned=None, pack=None, device_plan=None):
    """All hypothetical discards across all tables share one actor-only call.

    Keep the selected cut as a fact in the rollout, never as a training action.
    A declaration has two independent legal sets, including breaking tenpai
    when declining to declare. No optional response can recurse here.
    """
    cuts = [{} for _ in views]
    risks = {}

    def risk_row(b, i):
        if b not in risks:
            risks[b] = np.zeros((len(views[b].choices), RISK_WIDTH), np.float32)
        return risks[b][i]

    declarations = {}
    standing = {}
    jobs = []
    for b, obs in enumerate(views):
        for i, post in requests(obs) if planned is None else planned[b]:
            if i == 0 and len(post.choices) == 1:
                cuts[b][i] = post.choices[0].tiles[0]
                risk_row(b, i)[0] = obs.hand.index(cuts[b][i]) + 1
                continue
            encoded = encode(post, {})
            if i == 0 and obs.drawn:
                # The pre-draw board reference must be independent of which
                # tile the preview actor chooses to discard after declining.
                standing[b] = encoded.draw_faces
            # A call changes public history and cancels ippatsu. Its risk
            # must be evaluated on that board even if only one cut is legal.
            if i == 0 and np.count_nonzero(encoded.choices[:, 0]) == 1:
                cuts[b][i] = post.choices[int(np.argmax(encoded.choices[:, 0]))].tiles[
                    0
                ]
                risk_row(b, i)[0] = obs.hand.index(cuts[b][i]) + 1
            else:
                jobs.append((b, i, post, encoded))
    previews = None
    if jobs:
        # Declining our own draw offer changes only the actions. At a
        # declaration even the discard quotes are identical. A chi or pon
        # changes both the public board and the private hand.
        links = [
            (b, j, i is None)
            for j, (b, i, _, _) in enumerate(jobs)
            if i is None or i == 0
        ]
        previews = Batch((job[3] for job in jobs), links)
        if pack is not None:
            previews = pack(previews)

    def finish(selected, previous=None):
        for (b, i, post, encoded), (plain, reach, risk) in zip(
            jobs, selected, strict=True
        ):
            if i is None:
                declarations[b] = replace(
                    encoded,
                    declaration_cuts=np.asarray([plain + 1, reach + 1], np.int16),
                )
            else:
                cuts[b][i] = post.choices[plain].tiles[0]
                risk_row(b, i)[1 : 1 + np.size(risk)] = risk
                if not i:
                    risk_row(b, i)[13:] = 0
        results = list(previous) if previous is not None else [None] * len(views)
        active = (
            range(len(views))
            if previous is None
            else dict.fromkeys(job[0] for job in jobs)
        )
        for b in active:
            row = declarations[b] if b in declarations else encode(views[b], cuts[b])
            if b in standing:
                row = replace(row, draw_faces=standing[b])
            if b in risks:
                row = replace(row, followup_risk=risks[b])
            results[b] = row
        return results

    if jobs and device_plan is not None:
        from .wu_continuations import link

        return link(model, views, previews, jobs, finish, pack, *device_plan)
    results = finish(model.greedy_previews(previews) if jobs else ())
    if previews is not None and previews.links:
        return Batch(results, previews.links, previews.predictions)
    return results
