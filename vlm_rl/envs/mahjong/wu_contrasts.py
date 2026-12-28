"""Post-decision WU PRISM proposals. No privileged data enters Actor inputs."""

from random import Random

import torch

from . import yaku_distance as yd

# Two 27-bit words cover even physical chi lists with duplicate copies.
# The next four columns are discard indices in descending contrast order.
HINTS = 6
# Actor favorite, three proposals, rank source, two non-ron Q picks,
# Q favorite's ron exposure and whether its top three contain an exit.
SIX_HINTS = HINTS + 9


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
    legal = cuts & (idx != ref) & (distance > 0)
    # A dead hand with zero outs should not automatically outrank every
    # reasonable cut. Prefer a comparable shanten and keep recovery options.
    priority = distance / (1 + 3 * (shanten - shanten.gather(1, ref)).abs())
    order = priority.masked_fill(~legal, -1).argsort(
        dim=1, descending=True, stable=True
    )[:, :4]
    ranked = order.masked_fill(~legal.gather(1, order), -1)
    cols = [
        low[:, None],
        high[:, None],
        torch.nn.functional.pad(ranked, (0, 4 - ranked.size(1)), value=-1),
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
        ids = slots + 1 if hand is None else hand.long().gather(1, slots)
        faces = (ids - 1).remainder(34)
        order = masked.argsort(dim=1, descending=True, stable=True)
        first = idx.new_full((n, 34), width)
        first.scatter_reduce_(
            1,
            faces.gather(1, order),
            idx.expand_as(order).masked_fill(~cuts.gather(1, order), width),
            reduce="amin",
        )
        rank = first.topk(3, largest=False).values
        top = order.gather(1, rank.clamp_max(width - 1))
        valid = rank < width
        cols.extend((actor, top.masked_fill(~valid, -1), use_q.long()))
        if q is None or labels is None:
            cols.append(low.new_full((n, 4), -1))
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
            best = top[:, :1]
            exposed = (
                hit.gather(1, best)
                .long()
                .masked_fill(~(known | hit).gather(1, best), -1)
            )
            cols.append(
                torch.cat(
                    (clean, exposed, has_exit.masked_fill(~complete, -1)), 1
                ).masked_fill(~both, -1)
            )
    return torch.cat(cols, 1).int()


def six_discards(root, hint, bits):
    """Keep the comparison pair, add own Q top 3 and occasionally explore."""
    choices = root.table.choices
    selected = list(root.actions)
    seen = {choices[i].tiles[0] // 4 for i in selected}
    actor, *proposals, use_q, q1, q2, hit, has_exit = map(int, hint[HINTS:])
    best = proposals[0] if use_q else -1
    pool = {}
    for index in (*proposals, q1, q2, *hint[2:HINTS], *range(len(choices))):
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
    # The original comparison can already include up to two of the top
    # three. Reinvest overlap without displacing either mandatory action.
    draw = rng.randrange(10)
    explore = rng.randrange(10) == 0
    mode, suggested = "hand", ()
    if q1 >= 0:
        if draw == 0:
            mode, suggested = "safe2", (q1, q2)
        elif draw < 3:
            mode, suggested = "safe1", (q1,)
    added = 0
    for i in suggested:
        if len(selected) < 5 and i in pool.values():
            selected.append(pool.pop(choices[i].tiles[0] // 4))
            added += 1
    weights = {int(i): w for i, w in zip(hint[2:HINTS], (8, 4, 2, 1))}
    while pool and len(selected) < 5:
        w = [weights.get(i, 0) for i in pool.values()]
        if not any(w):
            break
        face = rng.choices(list(pool), weights=w)[0]
        selected.append(pool.pop(face))
    random_added = bool(explore and pool)
    if random_added:
        selected.append(rng.choice(list(pool.values())))
    root.actions = tuple(selected)
    root.sampling = (mode, added, actor, best, hit, has_exit, random_added, q1 >= 0)


def account(root, comparisons, counts):
    """Compare realized PRISM returns when both favorites were evaluated."""
    mode, added, actor, best, hit, has_exit, random_added, eligible = root.sampling
    counts["defense.cuts"] += 1
    counts["defense.sixth"] += int(len(root.actions) == 6)
    counts["defense.random_added"] += int(random_added)
    if best < 0:
        return
    counts["defense.q_ranked"] += 1
    if not eligible:
        return
    counts["defense.q_eligible"] += 1
    counts["defense.q_known"] += int(hit >= 0)
    counts["defense.q_hit"] += int(hit == 1)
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
    if hint is None or len(root.actions) != 2:
        return
    choices = root.table.choices
    bits = int(hint[0]) | (int(hint[1]) << 27)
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
        if len(hint) == SIX_HINTS:
            return six_discards(root, hint, bits)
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
