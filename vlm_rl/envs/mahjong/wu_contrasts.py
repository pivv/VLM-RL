"""Post-decision WU PRISM proposals. No privileged data enters Actor inputs."""

from random import Random

import torch

from . import yaku_distance as yd

# Two 27-bit words cover even physical chi lists with duplicate copies.
# The next four columns are discard indices in descending contrast order.
HINTS = 6
# Actor favorite and exposure, three proposals, rank source, two non-ron Q picks,
# Q favorite's ron exposure and whether its top three contain an exit.
SIX_HINTS = HINTS + 10
# Two more public hand candidates for when the original pair and Q consume
# the shortlist. The last ten columns have the same layout in both modes.
SEVEN_HINTS = SIX_HINTS + 2


@torch.no_grad()
def hints(
    choices,
    shape,
    safety,
    outcomes,
    played,
    logits=None,
    q=None,
    labels=None,
    hand=None,
    *,
    seven=False,
    risk=None,
):
    """Batch on the inference device. Only the existing review report leaves it."""
    n, width = choices.shape[:2]
    idx = torch.arange(width, device=choices.device)
    kind, flag, slot = choices[..., :3].long().unbind(-1)
    allowed = kind != 0
    if logits is not None:
        allowed = allowed & logits.isfinite()
    bits = allowed.long() << (idx % 27)
    low = bits[:, :27].sum(1)
    high = bits[:, 27:].sum(1)
    slots = (slot - 1).clamp(0, 13)
    # Current genbutsu, remaining effective copies and best *legal* immediate
    # score are complementary. These scales are heuristics, not an EV model.
    protected = (safety != 0).gather(1, slots[..., None].expand(-1, -1, 3))
    outs = shape[:, :, 4].gather(1, slots)
    shanten = shape[:, :, 0].gather(1, slots)
    parent = outcomes[..., 0].long() - 1
    mode = outcomes[..., 3]
    win = (
        ((mode == 1) | (mode == 2))
        & (outcomes[..., 22] != 0)
        & (parent >= 0)
        & (parent < width)
    )
    points = outs.new_zeros(n, width)
    points.scatter_reduce_(
        1,
        parent.clamp(0, width - 1),
        outcomes[..., 23].to(outs).masked_fill(~win, 0),
        reduce="amax",
    )
    ref = played[:, None]
    distance = (
        protected != protected.gather(1, ref[..., None].expand(-1, -1, 3))
    ).float().sum(-1) / 3
    distance += ((outs - outs.gather(1, ref)).abs() * 2).clamp_max(1)
    distance += ((points - points.gather(1, ref)).abs() / 8000).clamp_max(1)
    # A different shanten or structural yaku route can be interesting even
    # when every immediately available winning score is zero. Match parents
    # on device, using only pre-action public and hand calculations.
    distance += (shanten != shanten.gather(1, ref)).float() * 0.25
    routes = outcomes[..., yd.DIST : yd.SHAPE]
    keys = parent.clamp(0, width - 1)
    route = routes.new_zeros(n, width, routes.size(2))
    route.scatter_reduce_(
        1,
        keys[..., None].expand_as(routes),
        routes.masked_fill(((parent < 0) | (parent >= width))[..., None], 0),
        reduce="amax",
    )
    changed = (
        route != route.gather(1, ref[..., None].expand(-1, -1, route.size(2)))
    ).any(-1)
    distance += 0.5 * changed.float()
    cuts = allowed & (kind == 1) & (flag != 1) & (slot >= 1) & (slot <= 14)
    legal = cuts & (idx != ref)
    if not seven:
        legal &= distance > 0
    # A dead hand with zero outs should not automatically outrank every
    # reasonable cut. Prefer a comparable shanten and keep recovery options.
    priority = distance / (1 + 3 * (shanten - shanten.gather(1, ref)).abs())
    limit = 6 if seven else 4
    if seven and risk is not None:
        # Keep a public low-risk fallback when shape and routes are unchanged.
        priority = torch.where(distance > 0, priority, -risk.gather(1, slots))
    order = priority.masked_fill(~legal, -torch.inf).argsort(
        dim=1, descending=True, stable=True
    )
    if seven or logits is not None:
        ids = slots + 1 if hand is None else hand.long().gather(1, slots)
        faces = (ids - 1).remainder(34)

    def first_by_type(order, eligible):
        # A drawn copy and a held copy must not consume two proposals.
        first = idx.new_full((n, 34), width)
        first.scatter_reduce_(
            1,
            faces.gather(1, order),
            idx.expand_as(order).masked_fill(~eligible.gather(1, order), width),
            reduce="amin",
        )
        return first

    if seven:
        rank = first_by_type(order, legal).topk(limit, largest=False).values
        ranked = order.gather(1, rank.clamp_max(width - 1)).masked_fill(
            rank == width, -1
        )
    else:
        order = order[:, :limit]
        ranked = order.masked_fill(~legal.gather(1, order), -1)
    cols = [
        low[:, None],
        high[:, None],
        torch.nn.functional.pad(ranked, (0, limit - ranked.size(1)), value=-1),
    ]
    if logits is not None:
        # Do not use the result labels to rank the critic or to change play.
        # The acting seat's unfiltered Q is available after the defense warmup.
        masked = logits.masked_fill(~cuts, -torch.inf)
        actor = masked.argmax(1, keepdim=True)
        use_q = torch.zeros_like(actor, dtype=torch.bool)
        if q is not None:
            use_q = (cuts & q.isfinite()).any(1, keepdim=True) & (
                ~cuts | q.isfinite()
            ).all(1, keepdim=True)
            masked = torch.where(use_q, q.masked_fill(~cuts, -torch.inf), masked)
        # Choose one action per tile type, keeping the higher-ranked red/plain
        # or drawn/held variant. No device-to-host synchronization.
        order = masked.argsort(dim=1, descending=True, stable=True)
        first = first_by_type(order, cuts)
        rank = first.topk(3, largest=False).values
        top = order.gather(1, rank.clamp_max(width - 1))
        valid = rank < width
        if q is None or labels is None:
            actor_hit = low.new_full((n, 1), -1)
            diagnostics = low.new_full((n, 4), -1)
        else:
            # Unknown targets cannot prove a cut safe. Non-tenpai seats
            # have no ron targets and can never win immediately.
            truth = torch.as_tensor(labels, device=choices.device)[:, :820].reshape(
                n, 4, 205
            )[:, :3]
            ready = truth[:, :, :1]
            ron = truth[:, :, 35:49]
            # The labeler supervises the first legal copy, independent of
            # tsumogiri. Red and ordinary fives have different score targets.
            canonical = idx.new_full((n, 69), width)
            canonical.scatter_reduce_(
                1, ids, idx.expand_as(ids).masked_fill(~cuts, width), reduce="amin"
            )
            label_slot = slots.gather(1, canonical.gather(1, ids).clamp_max(width - 1))
            known = (
                ((ready == 0) | ((ready == 1) & (ron >= 0)))
                .all(1)
                .gather(1, label_slot)
            )
            hit = ((ready == 1) & (ron == 1)).any(1).gather(1, label_slot)
            free = cuts & known & ~hit
            both = use_q & (cuts & hit).any(1, keepdim=True) & free.any(1, keepdim=True)
            rank = (
                first.masked_fill(
                    ~free.gather(1, order.gather(1, first.clamp_max(width - 1))), width
                )
                .topk(2, largest=False)
                .values
            )
            clean = order.gather(1, rank.clamp_max(width - 1)).masked_fill(
                rank == width, -1
            )
            # -1 leaves incomplete labels out of the top-three diagnostic.
            has_exit = (valid & free.gather(1, top)).any(1, keepdim=True).long()
            complete = (~valid | (known | hit).gather(1, top)).all(1, keepdim=True)
            # Same legal cuts and physical-copy labels, independent of which
            # actions end up in the rollout. Neither label affects ranking.
            best = torch.cat((actor, top[:, :1]), 1)
            exposed = (
                hit.gather(1, best)
                .long()
                .masked_fill(~(known | hit).gather(1, best), -1)
            )
            actor_hit = exposed[:, :1].masked_fill(~both, -1)
            diagnostics = torch.cat(
                (clean, exposed[:, 1:], has_exit.masked_fill(~complete, -1)), 1
            ).masked_fill(~both, -1)
        cols.extend(
            (actor, actor_hit, top.masked_fill(~valid, -1), use_q.long(), diagnostics)
        )
    return torch.cat(cols, 1).int()


def ranked_discards(root, hint, bits):
    """Keep the comparison pair and Q top 3, then add rules and exploration."""
    choices = root.table.choices
    selected = list(root.actions)
    seen = {choices[i].tiles[0] // 4 for i in selected}
    seven = len(hint) == SEVEN_HINTS
    capacity = 6 if seven else 5
    hand = hint[2:-10]
    actor, actor_hit, *proposals, use_q, q1, q2, hit, has_exit = map(int, hint[-10:])
    best = proposals[0] if use_q else -1
    pool = {}
    for index in (*proposals, q1, q2, *hand, *range(len(choices))):
        i = int(index)
        if not 0 <= i < len(choices) or not bits & (1 << i):
            continue
        if choices[i].kind == "discard":
            face = choices[i].tiles[0] // 4
            if face not in seen:
                pool.setdefault(face, i)
    rng = Random(f"wu-six:{root.seed}:{root.nonce}")
    for i in proposals:
        if i in pool.values():
            selected.append(pool.pop(choices[i].tiles[0] // 4))
    # Seven reserves one more rule even with zero overlap. Reinvest any
    # overlap without displacing either mandatory action or a Q proposal.
    before_rules = len(selected)
    draw = rng.randrange(10)
    explore = rng.randrange(10) == 0
    mode, suggested = "hand", ()
    if q1 >= 0 and not getattr(root, "response_tags", ()):
        if draw == 0:
            mode, suggested = "safe2", (q1, q2)
        elif draw < 3:
            mode, suggested = "safe1", (q1,)
    added = 0
    for i in suggested:
        if len(selected) < capacity and i in pool.values():
            selected.append(pool.pop(choices[i].tiles[0] // 4))
            added += 1
    weights = {}
    for i, w in zip(hand, (8, 4, 2, 1, 0.5, 0.25)):
        i = int(i)
        if seven and 0 <= i < len(choices) and choices[i].kind == "discard":
            i = pool.get(choices[i].tiles[0] // 4, -1)
        weights.setdefault(i, w)
    while pool and len(selected) < capacity:
        w = [weights.get(i, 0) for i in pool.values()]
        if not any(w):
            break
        face = rng.choices(list(pool), weights=w)[0]
        selected.append(pool.pop(face))
    rules_added = len(selected) - before_rules
    random_added = bool(explore and pool and len(selected) <= capacity)
    if random_added:
        selected.append(rng.choice(list(pool.values())))
    root.actions = tuple(selected)
    root.sampling = (
        mode,
        added,
        actor,
        best,
        hit,
        has_exit,
        random_added,
        q1 >= 0,
        actor_hit,
    )
    if seven:
        root.sampling += (rules_added,)


def account(root, comparisons, counts):
    """Compare realized PRISM returns when both favorites were evaluated."""
    (
        mode,
        added,
        actor,
        best,
        hit,
        has_exit,
        random_added,
        eligible,
        actor_hit,
        *extra,
    ) = root.sampling
    counts["defense.cuts"] += 1
    counts["defense.sixth"] += int(len(root.actions) == 6)
    if extra:
        counts["defense.rule2"] += int(extra[0] > 0)
        counts["defense.seventh"] += int(len(root.actions) == 7)
    counts["defense.random_added"] += int(random_added)
    if best < 0:
        return
    counts["defense.q_ranked"] += 1
    if not eligible:
        return
    counts["defense.q_eligible"] += 1
    counts["defense.q_known"] += int(hit >= 0)
    counts["defense.q_hit"] += int(hit == 1)
    result = "unknown"
    if hit >= 0 and actor_hit >= 0:
        result = ("neither", "actor_only", "q_only", "both")[2 * hit + actor_hit]
    counts[f"defense.exposure.{root.kind}.{result}"] += 1
    counts["defense.q3_known"] += int(has_exit >= 0)
    counts["defense.q3_exit"] += int(has_exit == 1)
    counts["defense.mode." + mode] += 1
    counts["defense.extra." + mode] += added
    if actor == best:
        counts["defense.q_agree"] += 1
        return
    gaps = {root.actions[0]: 0, **{c.alternative: c.gap for c in comparisons}}
    if best in gaps and actor in gaps:
        diff = gaps[best] - gaps[actor]
        counts[
            "defense.q_" + ("win" if diff > 0 else "loss" if diff < 0 else "tie")
        ] += 1


def expand(root, hint):
    response = getattr(root, "response_tags", ())
    if hint is None or (len(root.actions) != 2 and not response):
        return
    choices = root.table.choices
    bits = int(hint[0]) | (int(hint[1]) << 27)
    if response:
        push, retreat, *reach = root.actions
        if (
            len(hint) not in (SIX_HINTS, SEVEN_HINTS)
            or not all(i >= 0 and bits >> i & 1 for i in root.actions)
            or any(choices[i].kind != "discard" for i in (push, retreat))
            or (
                reach
                and (
                    len(reach) != 1
                    or choices[reach[0]].kind != "riichi"
                    or choices[reach[0]].tiles != choices[push].tiles
                )
            )
        ):
            raise ValueError("invalid WU push/fold comparison")
        return ranked_discards(root, hint, bits)
    if choices[0].kind == "pass" and any(c.kind == "chi" for c in choices):
        # The original pair remains first for TEMPO and historical reports.
        # Legal representatives preserve red fives but suppress identical copies.
        root.actions = tuple(
            dict.fromkeys(
                (
                    *root.actions,
                    *(
                        i
                        for i, c in enumerate(choices)
                        if c.kind in ("chi", "pass") and bits & (1 << i)
                    ),
                )
            )
        )
    elif all(choices[i].kind == "discard" for i in root.actions):
        if len(hint) in (SIX_HINTS, SEVEN_HINTS):
            return ranked_discards(root, hint, bits)
        faces = {choices[i].tiles[0] // 4 for i in root.actions}
        pool = []
        for value in hint[2:]:
            i = int(value)
            if (
                0 <= i < len(choices)
                and bits & (1 << i)
                and choices[i].kind == "discard"
                and choices[i].tiles[0] // 4 not in faces
            ):
                pool.append(i)
                faces.add(choices[i].tiles[0] // 4)
        if pool:
            # Stable per root, independent of batching, game RNG and wall RNG.
            rng = Random(f"wu-contrast:{root.seed}:{root.nonce}")
            weights = list((8, 4, 2, 1)[: len(pool)])
            while pool and len(root.actions) < 4:
                j = rng.choices(range(len(pool)), weights=weights)[0]
                root.actions = (*root.actions, pool.pop(j))
                weights.pop(j)
