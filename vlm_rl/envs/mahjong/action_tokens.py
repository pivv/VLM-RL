"""Actor-only evidence, added after opponent inference and before decoding."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import placement, wu_fast
from . import yaku_distance as yaku
from .constants import AKADORAS, PAD_HAND
from .hands import ORPHANS
from .open_yaku import CALLS
from .prospects import GOALS, discard_routes
from .scoring import Scoring

ROUTE_FIELDS = len(GOALS) * 4
RESERVE_FIELDS = 11
SEAT_FIELDS = 3
PRIVATE_FIELDS = 2


def table_facts(obs):
    """Only our own furiten, then self and three relative public seat summaries."""
    dora = [Scoring.compute_dora_tile_type(t) for t in obs.indicators]
    red = () if obs.game_type & 2 else AKADORAS
    result = [obs.furiten, obs.temp_furiten]
    for offset in range(4):
        seat = (obs.seat + offset) % 4
        p = obs.seats[seat]
        alive = not any(p.called) and all(t // 4 in ORPHANS for t in p.discards)
        # A kakan and the original pon can have the same physical tiles.
        visible = {t for *_, tiles in p.melds for t in tiles}
        sets = {tiles[0] // 4 for kind, _, _, tiles in p.melds if kind != "chi"}
        winds = (27 + (seat - obs.dealer) % 4, 27 + obs.round_index // 4)
        yakuhai = sum(f in sets for f in (*winds, 31, 32, 33))
        bonus = sum(dora.count(t // 4) + (t in red) for t in visible)
        result.extend((alive, yakuhai / 5, bonus / 8))
    return np.asarray(result, np.float32)


def hit_within(live, unseen):
    """Cumulative hit in 1/2/3 hypothetical draws without replacement.

    Treat unseen positions as exchangeable and freeze the improving set.
    Does not predict intervening calls, changes to the hand or turns left.
    """
    remaining = unseen[..., None] - torch.arange(3, device=live.device)
    hazard = live[..., None] / remaining.clamp_min(1)
    return 1 - (1 - hazard.clamp(0, 1)).cumprod(-1)


def discard_reserves(obs, safety, *, include_safe=True):
    """Unspent safe faces/copies by riichi seat and intersection, then visible dora.

    Count only evidence available now. Unknown does not mean unsafe. The
    dora inventory includes exposed sets, never ura or future indicators.
    """
    hand = obs.hand
    out = np.zeros((len(hand), RESERVE_FIELDS), np.int16)
    if obs.choices[0].kind != "discard":
        return out
    active = [i for i in range(3) if obs.seats[(obs.seat + i + 1) % 4].reached]
    if include_safe and active:
        safe = safety[: len(hand)] != 0
        common = safe[:, active].all(axis=1)
        faces = np.asarray(hand) // 4
        for col in (*active, 3):
            mask = safe[:, col] if col < 3 else common
            counts = np.bincount(faces[mask], minlength=34)
            # A red and an ordinary five count twice but share a safe face.
            out[:, 2 * col] = np.count_nonzero(counts) - (mask & (counts[faces] == 1))
            out[:, 2 * col + 1] = mask.sum() - mask

    dora = [Scoring.compute_dora_tile_type(t) for t in obs.indicators]
    red = () if obs.game_type & 2 else AKADORAS
    fixed = {t for *_, tiles in obs.seats[obs.seat].melds for t in tiles}
    total = sum(dora.count(t // 4) + (t in red) for t in fixed.union(hand))
    for i, tile in enumerate(hand):
        lost = dora.count(tile // 4)
        aka = int(tile in red)
        out[i, 8:] = lost, aka, total - lost - aka
    return out


def describe(obs, choices, faces, *, yaku_widths=False, reserves=None):
    """Preserve the offered tile and source even when that tile isn't in hand."""
    extra = ROUTE_FIELDS if yaku_widths else 0
    rows = np.zeros(
        (len(choices), 2 + extra + (RESERVE_FIELDS if reserves is not None else 0)),
        np.int16,
    )
    routes = (
        discard_routes(obs) if yaku_widths and obs.choices[0].kind == "discard" else {}
    )
    for i, action in enumerate(obs.choices):
        if not action.tiles or not choices[i, 0]:
            continue
        source = obs.seat
        tile = action.tiles[-1]
        if action.kind in CALLS or action.kind == "ron":
            tile = next(t for t in action.tiles if t not in obs.hand)
            source = next(
                (m.seat for m in reversed(obs.history) if tile in m.tiles), obs.seat
            )
        rows[i, :2] = faces[tile], (source - obs.seat) % 4
        # The ordinary discard token owns the probability of selecting a tile.
        # A declaration locks the hand and uses its immediate quotes separately.
        if action.kind == "discard":
            if routes:
                rows[i, 2 : 2 + extra] = routes[tile // 4].reshape(-1)
            if reserves is not None:
                rows[i, 2 + extra :] = reserves[choices[i, 2] - 1]
    return rows


def selected_tiles(h, ids):
    hand = F.pad(h[:, 1 : 1 + PAD_HAND], (0, 0, 1, 0))
    rows = torch.arange(len(h), device=h.device)[:, None, None]
    return hand[rows, ids].sum(-2) / (ids != 0).sum(-1, keepdim=True).clamp_min(1)


def unseen_window(state, tokens):
    """Unseen fraction at offsets -2..2. Off-suit is -1, exhausted is 0."""
    ids = tokens[:, :PAD_HAND, 1]
    face = ((ids - 1) % 34).unsqueeze(-1)
    offset = torch.arange(-2, 3, device=ids.device)
    nearby = face + offset
    valid = (offset == 0) | ((face < 27) & (nearby // 9 == face // 9))
    seen = state[:, 54:88]
    batch = torch.arange(len(ids), device=ids.device)[:, None, None]
    unseen = 1 - seen[batch, nearby.clamp(0, 33)]
    return unseen.masked_fill(~valid, -1).masked_fill((ids == 0)[..., None], 0)


def discard_widths(c, outcomes):
    """Kinds/copies and copy gaps for improving draws, ron and tsumo.

    Each scoring quote repeats the same totals for one discard. Never add
    quotes together or combine mutually exclusive post-call discards.
    """
    parent = outcomes[..., yaku.PARENT : yaku.PARENT + 1]
    values = torch.cat(
        (
            outcomes[..., yaku.SHANTEN : yaku.SHANTEN + 1],
            outcomes[..., yaku.IMPROVING : yaku.IMMEDIATE],
        ),
        -1,
    )
    pooled = values.new_zeros((len(c), c.size(1) + 1, 7))
    pooled.scatter_reduce_(1, parent.expand_as(values), values, "amax")
    discard = c[..., 0] == 1
    shanten = pooled[:, 1:, 0]
    counts = pooled[:, 1:, 1:] * discard[..., None]
    # Compare like distances, keeping riichi declarations separate from dama.
    declare = c[..., 1] == 1
    same = (shanten[:, :, None] == shanten[:, None, :]) & (
        declare[:, :, None] == declare[:, None, :]
    )
    copies = counts[..., 1::2]
    widest = (same[..., None] * copies[:, None]).amax(2)
    return torch.cat((counts, (copies - widest) * discard[..., None]), -1)


class OutcomeReader(nn.Module):
    """Only scenario rows belonging to a candidate are visible to its query."""

    def __init__(self, width, plans=False, call_routes=False, extended=False):
        super().__init__()
        self.register_buffer("scale", torch.tensor(yaku.SCALE, dtype=torch.float32))
        self.project = nn.Linear(len(yaku.SCALE), width, bias=False)
        self.followup = nn.Embedding(69, width, padding_idx=0)
        self.wait = nn.Embedding(69, width, padding_idx=0)
        self.mode = nn.Embedding(6, width)
        self.norm = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.call_routes = None
        self.extra = None
        if extended:
            # Distances and feasibility flags, nagashi after discard, three draws.
            with torch.random.fork_rng(devices=[]):
                self.extra = nn.Linear(
                    2 * (yaku.NAGASHI - yaku.STANDARD) + 4, width, bias=False
                )
                nn.init.zeros_(self.extra.weight)
        if call_routes:
            with torch.random.fork_rng(devices=[]):
                self.call_routes = nn.Linear(len(yaku.CALL_SCALE), width, bias=False)
                nn.init.zeros_(self.call_routes.weight)
            self.register_buffer(
                "call_scale", torch.tensor(yaku.CALL_SCALE, dtype=torch.float32)
            )
        self.routes = None
        self.pending = None
        self.wait_safety = None
        self.register_buffer("route_columns", None, persistent=False)
        if plans:
            self.register_buffer(
                "route_scale", torch.tensor(yaku.ROUTE_SCALE, dtype=torch.float32)
            )
            with torch.random.fork_rng(devices=[]):
                self.routes = nn.Linear(len(yaku.ROUTE_SCALE) + 3, width, bias=False)

    def only_single_routes(self):
        """Keep honitsu/chinitsu for each suit plus improving and win counts."""
        columns = torch.arange(len(yaku.ROUTE_SCALE))
        cut = yaku.IMPROVING - yaku.WIDTH
        suits = columns[:cut].view(3, len(yaku.ROUTES), 2)
        self.route_columns = torch.cat((suits[:, :2].flatten(), columns[cut:]))
        self.routes = nn.Linear(
            len(self.route_columns) + 3, self.routes.out_features, bias=False
        )

    def forward(
        self,
        query,
        rows,
        valid,
        visibility=None,
        unseen=None,
        *,
        return_memory=False,
        opportunities=None,
        wait_safety=None,
        ippatsu_embedding=None,
        route_details=None,
    ):
        # Normalize without clipping long paths, particularly seven pairs
        # and thirteen orphans. Feasibility is encoded independently.
        x = rows[..., yaku.DIST : yaku.WIDTH].to(self.scale.dtype)
        features = self.project(x / self.scale)
        if self.call_routes is not None:
            features = features + self.call_routes(
                rows[..., yaku.WAIT_END : yaku.CALL_END] / self.call_scale
            )
        if self.extra is not None:
            dist = rows[..., yaku.STANDARD : yaku.NAGASHI]
            hit = hit_within(rows[..., yaku.IMPROVING + 1], unseen)
            values = torch.cat(
                (
                    dist >= 0,
                    dist.clamp_min(0) / 8,
                    rows[..., yaku.NAGASHI : yaku.NAGASHI + 1],
                    hit,
                ),
                -1,
            )
            features = features + self.extra(values) * rows[..., yaku.KNOWN, None]
        if route_details is not None:
            features = (
                features + self.details(route_details) * rows[..., yaku.KNOWN, None]
            )
        if opportunities is not None:
            features = (
                features + self.belief(opportunities) * rows[..., yaku.KNOWN, None]
            )
        if self.routes is not None:
            if self.pending is not None:
                features = features + self.pending(visibility[..., 3:])
                visibility = visibility[..., :3]
            routes = rows[..., yaku.WIDTH : yaku.IMMEDIATE] / self.route_scale
            if self.route_columns is not None:
                routes = routes.index_select(-1, self.route_columns)
            if visibility is not None:
                routes = torch.cat((routes, visibility), -1)
            features = features + self.routes(routes)
        if self.wait_safety is not None:
            features = features + self.wait_safety(wait_safety)
        if ippatsu_embedding is not None:
            features = features + ippatsu_embedding
        memory = self.norm(
            features
            + self.followup(rows[..., yaku.FOLLOWUP])
            + self.wait(rows[..., yaku.WAIT])
            + self.mode(rows[..., yaku.MODE])
        )
        ids = torch.arange(1, query.size(1) + 1, device=query.device)
        allowed = rows[:, None, :, yaku.PARENT] == ids[None, :, None]
        # Masked action rows cannot contribute to any score. Give them one
        # dummy key to prevent all-masked softmax, even on older torch builds.
        allowed[:, :, 0] |= ~valid
        # The WU oracle still uses the same outcome mask when its learned
        # pending estimates are absent and only the ippatsu quote remains.
        if (
            self.pending is not None or ippatsu_embedding is not None
        ) and wu_fast.enabled("SHARED_MASK"):
            delta = wu_fast.outcome_attention(self.read, query, memory, allowed)
        else:
            delta = self.read(
                query,
                memory,
                memory,
                attn_mask=(~allowed).repeat_interleave(self.read.num_heads, 0),
                need_weights=False,
            )[0]
        result = delta.masked_fill(~valid[..., None], 0)
        return (result, memory) if return_memory else result


class ActionTokens(nn.Module):
    """Keep hand pointers for discards. Give every special option its own query."""

    def __init__(
        self,
        width,
        kinds,
        prospects,
        plans=False,
        tile_context=False,
        yaku_widths=False,
        discard_context=False,
        call_routes=False,
        extended=False,
    ):
        super().__init__()
        self.kind = nn.Embedding(kinds + 1, width)
        self.joint_options = False
        self.riichi = kinds
        self.readout = nn.Linear(width, 1)
        nn.init.orthogonal_(self.readout.weight, gain=0.05)
        nn.init.zeros_(self.readout.bias)
        self.outcomes = (
            OutcomeReader(width, plans, call_routes, extended) if prospects else None
        )
        self.riichi_delta = None
        if extended:
            with torch.random.fork_rng(devices=[]):
                self.riichi_delta = nn.Linear(placement.RIICHI_DELTA, width, bias=False)
                nn.init.zeros_(self.riichi_delta.weight)
        self.reserves = None
        if discard_context:
            with torch.random.fork_rng(devices=[]):
                self.reserves = nn.Linear(RESERVE_FIELDS, width, bias=False)
                nn.init.zeros_(self.reserves.weight)
                self.register_buffer(
                    "reserve_scale", torch.tensor([13.0] * 8 + [5.0, 1.0, 23.0])
                )
        self.route_widths = None
        if yaku_widths:
            with torch.random.fork_rng(devices=[]):
                self.route_widths = nn.Linear(5 * len(GOALS), width, bias=False)
                nn.init.zeros_(self.route_widths.weight)
                self.register_buffer(
                    "route_scale", torch.tensor([13.0, 10.0, 32.0, 32.0])
                )
        self.widths = None
        if tile_context:
            with torch.random.fork_rng(devices=[]):
                self.widths = nn.Linear(9, width, bias=False)
                nn.init.zeros_(self.widths.weight)
                self.register_buffer(
                    "width_scale",
                    torch.tensor([10.0, 32.0, 4.0, 12.0, 4.0, 12.0, 32.0, 12.0, 12.0]),
                )

    def forward(
        self,
        h,
        mask,
        c,
        info,
        faces,
        sources,
        outcomes=None,
        *,
        visibility=None,
        unseen=None,
        riichi_delta=None,
        option_input=None,
        opportunities=None,
        wait_safety=None,
        ippatsu_embedding=None,
        route_details=None,
        special_risk=None,
        return_memory=False,
    ):
        kind = c[..., 0]
        kind = torch.where(c[..., 1] == 1, self.riichi, kind)
        ids = c[..., 2:6]
        query = (
            self.kind(kind) + faces(info[..., 0].long()) + sources(info[..., 1].long())
        )
        if option_input is not None:
            # Plain discards already received their facts on the hand row.
            # The extra decline query is separated after scattering below.
            query = query + (
                option_input.masked_fill((kind == 1)[..., None], 0)
                if self.joint_options
                else option_input
            )
        # In WU the first self-attention sees each member separately.
        # A query can read its own rule outcomes before seeing the hand.
        if not self.joint_options:
            selected = selected_tiles(h, ids)
            lookup = query + selected + h[:, :1]
        else:
            lookup = query
        if self.outcomes is not None:
            result = self.outcomes(
                lookup,
                outcomes,
                kind > 0,
                visibility,
                unseen,
                return_memory=return_memory,
                opportunities=opportunities,
                wait_safety=wait_safety,
                ippatsu_embedding=ippatsu_embedding,
                route_details=route_details,
            )
            if return_memory:
                result, memory = result
            query = query + result
        if self.riichi_delta is not None:
            query = query + self.riichi_delta(riichi_delta)
        if self.route_widths is not None:
            stats = info[..., 2 : 2 + ROUTE_FIELDS].unflatten(-1, (len(GOALS), 4))
            possible = (stats[..., :1] >= 0) & (kind == 1)[..., None, None]
            features = torch.cat((possible, stats.clamp_min(0) / self.route_scale), -1)
            query = query + self.route_widths(features.flatten(-2))
        if self.reserves is not None:
            query = query + self.reserves(
                info[..., -RESERVE_FIELDS:] / self.reserve_scale
            )
        if self.widths is not None:
            query = query + self.widths(discard_widths(c, outcomes) / self.width_scale)
        # Only the representative copy receives the discard evidence. Duplicate
        # physical choices are masked by encode(), including equivalent red tiles.
        discard = kind == 1
        hand = h.scatter_add(
            1, ids[..., :1].expand_as(query), query * discard[..., None]
        )
        special = query if self.joint_options else query + selected
        if special_risk is not None:
            special = special + special_risk + option_input * discard[..., None]
        elif self.joint_options and option_input is not None:
            special = special + option_input * discard[..., None]
        padding = (kind == 0) | discard
        tokens = torch.cat((hand, special), 1), torch.cat((mask, padding), 1)
        return (*tokens, memory) if return_memory else tokens

    def scores(self, candidates, c):
        # A riichi token supplies the conditional declaration logit to *both*
        # rows of the discard. Their total probability stays that of the tile.
        scores = self.readout(candidates).squeeze(-1)
        ids = c[..., 2]
        by_tile = scores.new_zeros((len(scores), PAD_HAND + 1))
        by_tile.scatter_add_(1, ids, scores * (c[..., 1] == 1))
        return scores, by_tile.gather(1, ids)


# In addition to existing seat facts (yakuhai han and visible dora).
FIXED_FIELDS = 3
PROFILE_FIELDS = 7  # normalized dragon/wind sets, yakuhai, suits and honors


@torch.no_grad()
def fixed_yaku(events, state, kinds, *, flush_profiles=False):
    """Yaku witnessed in public sets, in seat order. No inference about the pair.

    Output: has yaku, locked ordinary han / 13, yakuman visible. A yakuman
    supersedes ordinary scoring. Bonus tiles never establish a yaku.
    """
    from .response_decoder import CARDINALITY, GROUP

    role, face, seat = events[..., 0], (events[..., 1] - 1) % 34, events[..., 5]
    # Exactly one row for each distinct meld. Kakan adds a kan, not a
    # second triplet. Chi members can arrive in any order in the history.
    first = events[..., CARDINALITY] > 0
    chi = role == kinds.index("chi")
    # OFFSET is relative to the called tile. Instead of assuming which
    # member was claimed, read the minimum face in each group's three rows.
    group = events[..., GROUP]
    minima = face.new_full((len(face), 17), 34)
    minima.scatter_reduce_(1, group, face.masked_fill(~chi, 34), "amin")
    low = chi & (face == minima.gather(1, group))

    def matches(*names):
        return first & torch.stack([role == kinds.index(n) for n in names]).any(0)

    def count(flags):
        return seat.new_zeros(len(seat), 4).scatter_add_(1, seat, flags.long())

    def faces(flags):
        occupied = seat.new_zeros(len(seat), 4 * 34)
        occupied.scatter_add_(1, seat * 34 + face, flags.long())
        return occupied.view(-1, 4, 34) > 0

    sets = faces(matches("pon", "ankan", "daiminkan", "chakan"))
    sequences = faces(low)[..., :27].unflatten(-1, (3, 9))
    suits = sets[..., :27].unflatten(-1, (3, 9))
    kans = count(matches("ankan", "daiminkan", "chakan"))
    winds, dragons = sets[..., 27:31], sets[..., 31:]
    wind = (state[:, 16] * 12).round().long() // 4
    dealer = state[:, 8:12].argmax(-1)
    relative = (torch.arange(4, device=events.device)[None] - dealer[:, None]) % 4
    value = (
        dragons.sum(-1)
        + winds.gather(-1, relative[..., None]).squeeze(-1)
        + winds.gather(-1, (wind % 4)[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    )
    ordinary = (
        value
        + sequences[..., ::3].all(-1).any(-1)
        + sequences.all(-2).any(-1)
        + 2 * suits.all(-2).any(-1)
        + 2 * (sets.sum(-1) == 4)
        + 2 * (kans == 3)
        + 2 * (count(matches("ankan")) == 3)
    )
    yakuman = (
        dragons.all(-1) | winds.all(-1) | (kans == 4) | (count(matches("ankan")) == 4)
    )
    locked = torch.stack(
        ((ordinary > 0) | yakuman, ordinary.masked_fill(yakuman, 0) / 13, yakuman), -1
    )
    if not flush_profiles:
        return locked
    # Same public facts for the reader, Actor and centralized Critic.
    return torch.cat(
        (
            locked,
            dragons.sum(-1, keepdim=True) / 3,
            winds.sum(-1, keepdim=True) / 4,
            (value > 0)[..., None],
            (suits | sequences).any(-1),
            sets[..., 27:].any(-1, keepdim=True),
        ),
        -1,
    )
