"""Public-only alternatives for already selected WU PRISM roots."""

from random import Random

import torch

from . import yaku_distance as yd

# Two 27-bit words cover even physical chi lists with duplicate copies.
# The next four columns are discard indices in descending contrast order.
HINTS = 6


@torch.no_grad()
def hints(choices, shape, safety, outcomes, played):
    """Batch on the inference device. Only the existing review report leaves it."""
    n, width = choices.shape[:2]
    idx = torch.arange(width, device=choices.device)
    kind, flag, slot = choices[..., :3].long().unbind(-1)
    bits = (kind != 0).long() << (idx % 27)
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
    legal = (kind == 1) & (flag != 1) & (idx != ref) & (distance > 0)
    # A dead hand with zero outs should not automatically outrank every
    # reasonable cut. Prefer a comparable shanten and keep recovery options.
    priority = distance / (1 + 3 * (shanten - shanten.gather(1, ref)).abs())
    order = priority.masked_fill(~legal, -1).argsort(
        dim=1, descending=True, stable=True
    )[:, :4]
    ranked = order.masked_fill(~legal.gather(1, order), -1)
    return torch.cat(
        (
            low[:, None],
            high[:, None],
            torch.nn.functional.pad(ranked, (0, 4 - ranked.size(1)), value=-1),
        ),
        1,
    ).int()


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
