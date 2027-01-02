"""Decision-local suit coordinates for WU. The simulator and replay stay physical.

All gather indices live on the input device. Hand pointers, legal action order
and seat order never change. Only public evidence may order observer queries.
"""

from functools import cache
from itertools import permutations

import torch

from . import draw_belief, draw_recovery
from . import yaku_distance as yd
from .constants import PAD_HAND
from .prospects import GOALS
from .response_decoder import token_faces

_GREEN = sum(1 << f for f in (19, 20, 21, 23, 25, 32))


def gather(x, index, dim):
    """Select the same axis independently in each decision, including critic prefixes."""
    if x is None:
        return None
    dim %= x.ndim
    shape = [1] * x.ndim
    shape[0], shape[dim] = len(x), index.size(1)
    return x.gather(dim, index[: len(x)].reshape(shape).expand_as(x))


def replace_axis(x, start, index, dim=-1):
    stop = start + index.size(1)
    part = x.narrow(dim, start, index.size(1))
    return torch.cat(
        (
            x.narrow(dim, 0, start),
            gather(part, index, dim),
            x.narrow(dim, stop, x.size(dim) - stop),
        ),
        dim,
    )


@torch.no_grad()
def public_order(tokens):
    """First exposed set, then indicator, then first river appearance.

    WU has one tile per public token. Stable ties are unseen suits. Neither
    concealed counts nor the sort order of the hand are public evidence.
    """
    events = tokens[:, PAD_HAND:]
    role, code = events[..., 0], events[..., 1]
    suit = (code - 1).remainder(34) // 9
    # Groups 0 = meld, 1 = dora indicator, 2 = river. Each token belongs
    # to only one suit, so the first position suffices to break any tie.
    group = (role < 5).long() + ((role == 3) | (role == 4)).long()
    pos = torch.arange(events.size(1), device=tokens.device)
    key = group * events.size(1) + pos
    first = key.new_full((len(tokens), 4), 3 * events.size(1))
    first.scatter_reduce_(1, suit, key, "amin")
    return (4 * first[:, :3] + torch.arange(3, device=tokens.device)).argsort(1)


@torch.no_grad()
def hand_order(state, tokens, public):
    """Descending count, rank histogram and red presence, then public order."""
    counts = (state[:, 20:47] * 4).long().reshape(-1, 3, 9)
    shifts = torch.arange(8, -1, -1, device=state.device) * 3
    key = (counts.sum(-1) << 27) + (counts << shifts).sum(-1)
    codes = tokens[:, :PAD_HAND, 1]
    red = (codes[..., None] == torch.arange(39, 58, 9, device=state.device)).any(1)
    score = (key << 3) + (red.long() << 2) - public.argsort(1)
    return score.argsort(1, descending=True)


def face_ids(suits):
    """Expand a batch of suit permutations to 34-tile permutations."""
    face = torch.arange(34, device=suits.device)
    all_suits = torch.nn.functional.pad(suits, (0, 1), value=3)
    return all_suits[:, face // 9] * 9 + face % 9


@cache
def _suit_maps(device):
    # The same tables are shared by public, preview and hand views. Inference
    # warm-up may precede the first forward that needs gradients.
    with torch.inference_mode(False):
        order = torch.tensor(tuple(permutations(range(3))), device=device)
        inverse = order.argsort(1)
        faces, back = face_ids(order), face_ids(inverse)
        lookup = torch.nn.functional.pad(torch.cat((back + 1, back + 35), 1), (1, 0))
        # Physical 23468s and green dragon are the exception to suit symmetry.
        green = (_GREEN >> faces).bitwise_and(1)
        return torch.cat((inverse, faces, back, lookup, green), 1)


class View:
    """order maps network suit -> physical suit. inverse does the reverse."""

    def __init__(self, order):
        self.order = order
        # Two permutations per first suit, in lexicographic order.
        index = order[:, 0] * 2 + (order[:, 1] > order[:, 2])
        maps = _suit_maps(order.device).index_select(0, index)
        self.inverse, self.faces, self.back, self.lookup, green = maps.split(
            (3, 34, 34, 69, 34), 1
        )
        self.green = green.float().unsqueeze(-1)

    def codes(self, x):
        return (
            self.lookup[: len(x)].gather(1, x.long().flatten(1)).view_as(x).to(x.dtype)
        )

    def tokens(self, x):
        faces = token_faces(x)
        return torch.cat(
            (x[..., :1], self.codes(faces), x[..., 1 + faces.size(-1) :]), -1
        )

    def state(self, state):
        inventory = state[:, 20:88].reshape(-1, 2, 34)
        return torch.cat(
            (state[:, :20], gather(inventory, self.faces, 2).flatten(1), state[:, 88:]),
            1,
        )

    def goals(self, x):
        """Five shared goals followed by honitsu/chinitsu for each suit."""
        return torch.cat(
            (
                x[..., : len(yd.YAKU)],
                gather(
                    x[..., len(yd.YAKU) :].unflatten(-1, (3, 2)), self.order, -2
                ).flatten(-2),
            ),
            -1,
        )

    def plans(self, data):
        """Both the draw axis and the improvement bits are suit indexed.

        Replacement draws use these same shorts for actual han and points.
        """
        plan = gather(data, self.faces, -2)
        flags = plan[..., 0]
        shifts = 5 + 2 * self.order[:, None, None]
        bits = (flags[..., None] >> shifts) & 3
        updated = (
            (flags & ~(63 << 5))  # keep the packed price above the suit bits
            | (bits[..., 0] << 5)
            | (bits[..., 1] << 7)
            | (bits[..., 2] << 9)
        )
        plan[..., 0] = torch.where(
            (plan[..., 3] & draw_recovery.RINSHAN) != 0, flags, updated
        )
        return plan

    def actions(self, info, rows):
        # Only fields projected by ActionTokens. Rule calculations keep the
        # original 34-bit masks, per-copy quotes and physical wait identities.
        option = info.clone()
        option[..., 0] = self.codes(info[..., 0])
        first = 2 + 4 * len(yd.YAKU)
        profiles = info[..., first : 2 + 4 * len(GOALS)].unflatten(-1, (3, 8))
        option[..., first : 2 + 4 * len(GOALS)] = gather(
            profiles, self.order, -2
        ).flatten(-2)
        outcomes = rows.clone()
        outcomes[..., yd.FOLLOWUP : yd.MODE] = self.codes(
            rows[..., yd.FOLLOWUP : yd.MODE]
        )
        routes = rows[..., yd.WIDTH : yd.IMPROVING].unflatten(-1, (3, -1))
        outcomes[..., yd.WIDTH : yd.IMPROVING] = gather(routes, self.order, -2).flatten(
            -2
        )
        return option, outcomes

    def draws(self, x):
        start = draw_belief.FEATURES - draw_belief.RESERVES
        end = start + draw_recovery.BASIC
        goals = x[..., start:end].unflatten(-1, (2, len(GOALS)))
        return torch.cat(
            (x[..., :start], self.goals(goals).flatten(-2), x[..., end:]), -1
        )

    def board(self, fields, start):
        # The first five columns encode the network suit and rank itself.
        # Recovery flags index both the drawn tile and the goal suit.
        x = gather(fields, self.faces, 1)
        stop = start + len(GOALS)
        return torch.cat(
            (
                fields[..., :5],
                x[..., 5:start],
                self.goals(x[..., start:stop]),
                x[..., stop:],
            ),
            -1,
        )

    def predictions(self, output, meld, codes):
        """Return every supervised face/suit in simulator coordinates."""
        extra, *middle, counts, wait, public = output
        extra = replace_axis(extra, 1, self.back)
        public = replace_axis(public, 1, self.back)
        counts = gather(counts, self.back, 2)
        price = wait.ron_prices
        if price is not None:
            price = gather(price, torch.cat((self.back, 34 + self.inverse), 1), 2)
        local = wait.local_ready_wait
        if wait.dora is not None:
            from .dora_forecast import BINS

            wait = wait._replace(dora=replace_axis(wait.dora, BINS, self.inverse))
        if wait.interaction is not None:
            from .wu_interaction import FIELDS

            wait = wait._replace(
                interaction=replace_axis(wait.interaction, FIELDS, self.back)
            )
        wait = wait._replace(
            shape_logits=gather(wait.shape_logits, self.back, 2),
            joint=gather(wait.joint, self.back, 2),
            river_codes=gather(wait.river_codes, self.back, 2),
            local_ready_wait=None
            if local is None
            else replace_axis(local, 1, self.back),
            local_counts=gather(wait.local_counts, self.back, 2),
            later_calls=gather(wait.later_calls, self.back, 2),
            ron_prices=price,
            ron_codes=codes if price is not None else None,
        )
        if meld is not None:
            routes = meld.routes.clone()
            straight = routes[..., 2]
            physical = self.order.gather(
                1, (straight - 17).clamp_min(0).flatten(1)
            ).view_as(straight)
            routes[..., 2] = torch.where(straight > 0, physical + 17, 0)
            meld = meld._replace(
                routes=routes,
                pattern=replace_axis(meld.pattern, 17, self.inverse),
                flush=None
                if meld.flush is None
                else replace_axis(meld.flush, 2, self.inverse),
            )
        return (extra, *middle, counts, wait, public), meld
