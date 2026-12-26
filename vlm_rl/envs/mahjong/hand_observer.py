"""WG. Forecast the current hand once, before either decision encoder."""

from copy import deepcopy

import torch
from torch import nn

from . import hand_forecast as hf
from . import wait_profiles as wp
from . import yaku_distance as yd
from .action_tokens import PRIVATE_FIELDS, SEAT_FIELDS
from .call_heads import marked
from .constants import PAD_HAND
from .response_decoder import CHANGE, GROUP, OFFSET
from .safety import SAFETY_WIDTH, WAIT_SAFETY
from .shape import FEATURES
from .table_context import read_prefix, summarize

JOINT_MODES = ("joint", "joint_readout")
TABLE_MODES = ("single", "double", "split", "balanced", *JOINT_MODES)


def yaku_distances(rows, n_actions, goals=hf.GOALS):
    """Best feasible distance for each family after a legal action.

    Repeated winning-tile quotes do not count as extra evidence. For calls
    each family gets its own lower bound over legal follow-up discards.
    """
    basic = rows[..., yd.DIST : yd.POSSIBLE].masked_fill(
        rows[..., yd.POSSIBLE : yd.SHAPE] == 0, 99
    )
    routes = rows[..., yd.WIDTH : yd.IMPROVING].unflatten(-1, (3, len(yd.ROUTES), 2))
    routes = routes[..., : len(goals) - len(yd.YAKU), :]
    suit = routes[..., 0].masked_fill(routes[..., 1] == 0, 99).amin(-2)
    distances = torch.cat((basic, suit, rows[..., yd.MORE_YAKU : yd.NAGASHI]), -1)
    distances = distances.masked_fill(
        (rows[..., yd.KNOWN, None] == 0) | (distances < 0), 99
    )
    ids = rows[..., yd.PARENT, None].expand_as(distances)
    best = distances.new_full((len(rows), n_actions + 1, distances.size(-1)), 99)
    best.scatter_reduce_(1, ids, distances, "amin")
    return best[:, 1:]


class HandTableRead(nn.Module):
    """Read a fixed-size board once per action, after its local outcome rows."""

    def __init__(self, width, fields, dim=48, *, balanced=False):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        self.context = nn.Linear(width, dim)
        self.faces = nn.Linear(fields, dim)
        self.norm = nn.LayerNorm(dim)
        self.read = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.out = nn.Linear(dim, width, bias=False)
        nn.init.xavier_uniform_(self.out.weight, gain=0.2)
        # Match the decision towers' prior at tied logits for the three
        # available families. The rest of the forecast has no event tokens.
        sizes = torch.tensor([1] + [4] * 4 + [hf.FACES] * hf.FACES)
        self.register_buffer(
            "bias", -sizes.log() if balanced else None, persistent=False
        )

    def forward(self, options, context, faces, identity):
        # Only the round, the four observed seats and current tile facts.
        # No event stream, future continuation or competing action in memory.
        tiles = self.faces(faces.detach()) + self.context(identity)
        memory = self.norm(torch.cat((self.context(context), tiles), dim=1))
        bias = (
            self.bias.to(memory.dtype).expand(len(memory), -1)
            if self.bias is not None
            else None
        )
        delta, _ = self.read(
            self.query(options),
            memory,
            memory,
            key_padding_mask=bias,
            need_weights=False,
        )
        return options + self.out(delta)


class HandObserver(nn.Module):
    """Short private tower, with no policy features or selected action as inputs."""

    def __init__(
        self,
        width,
        state_size,
        encoder,
        actions,
        predict,
        *,
        future_deal=True,
        seat_width=None,
        goals=hf.GOALS,
        seat_fields=SEAT_FIELDS,
    ):
        super().__init__()
        self.encoder = encoder
        self.goals = goals
        self.seat_fields = seat_fields
        self.face = nn.Embedding(69, width, padding_idx=0)
        self.flag = nn.Embedding(6, width)
        self.source = nn.Embedding(4, width)
        self.status = nn.Linear(state_size + PRIVATE_FIELDS, width)
        self.tile = nn.Linear(FEATURES + SAFETY_WIDTH, width, bias=False)
        self.risk = nn.Linear(3 * (5 + len(hf.CALLS)), width, bias=False)
        self.seats = nn.Linear((seat_width or width) + seat_fields, width)
        self.future = nn.Linear(hf.FACES + 1 + len(hf.TIMES), width, bias=False)
        # Same candidate schema as the decision towers, independent parameters.
        self.actions = deepcopy(actions)
        self.actions.readout = None
        self.change = nn.Linear(CHANGE, width, bias=False)
        self.predict = predict
        self.finish = nn.Linear(width, len(hf.FINISH))
        self.deal_in = nn.Linear(width, 3) if future_deal else None
        self.offered = nn.Linear(width, 3)
        # Compare one action query with 3 x 34 keys. The forecast uses
        # predicted counts and public availability, never actual hidden hands.
        self.release_query = nn.Linear(width, 16)
        self.release_face = nn.Embedding(hf.FACES, 16)
        self.release_seat = nn.Linear(width, 16)
        self.release_facts = nn.Linear(5 + 2, 16)
        self.release_bias = nn.Linear(16, 1)
        self.wait_head = None
        self.whole = None
        self.turn_head = None
        self.distance_weight = None
        self.table = None
        self.extra_read = None
        self.table_mode = "single"
        self.hand_only = False
        self.pool_hand = False  # Observer probe controlling for the readout change.

    def enable_table(self, fields, mode="single"):
        if mode not in TABLE_MODES:
            raise ValueError(f"unknown forecast table mode {mode}")
        self.table_mode = mode
        width = self.face.embedding_dim
        # Initialize the shared safety projection identically across variants.
        self.table = HandTableRead(width, fields, balanced=mode == "balanced")
        self.actions.outcomes.wait_safety = nn.Linear(WAIT_SAFETY, width, bias=False)
        if mode in JOINT_MODES:
            # A visible face is a fact about a tile type, never a hand slot.
            self.table = None
            self.board_input = nn.Linear(fields, width)
            self.board_norm = nn.LayerNorm(width)
        elif mode in ("double", "split"):
            if mode == "split" and len(self.encoder.layers) < 2:
                raise ValueError("split reads require at least two forecast layers")
            self.extra_read = HandTableRead(width, fields)

    def enable_melds(self, kinds):
        width = self.face.embedding_dim
        self.meld_kind = nn.Embedding(len(kinds), width)
        self.meld_group = nn.Embedding(5, width, padding_idx=0)
        self.meld_relative = nn.Embedding(6, width, padding_idx=0)

    def enable_yaku_distances(self):
        # Start from exactly the original logits. Each family learns its own
        # sensitivity to distance and to the closest possible shape.
        self.distance_weight = nn.Parameter(
            torch.zeros(len(self.goals) + len(hf.FINISH) - 1, 2)
        )

    def apply_distances(self, raw, details, rows):
        dist = yaku_distances(rows, raw.size(1), self.goals)
        # No distance for tsumo (a win method). No credit for impossible routes.
        signal = torch.stack((dist.clamp_max(8), dist == 0), -1).to(raw.dtype)
        bias = (signal * self.distance_weight).sum(-1).masked_fill(dist == 99, 0)
        base, extra = bias.split((len(self.goals), len(hf.FINISH) - 1), -1)
        raw = raw + nn.functional.pad(
            base, (hf.YAKU.start, raw.size(-1) - hf.YAKU.start - len(self.goals))
        )
        return raw, details._replace(
            finish=details.finish + nn.functional.pad(extra, (0, 1))
        )

    def enable_wait_profiles(self, width, *, compact=False):
        self.wait_head = nn.Linear(width, wp.WIDTH if compact else wp.FACES * wp.WIDTH)
        self.wait_tiles = nn.Linear(4 * wp.WIDTH, width, bias=False)
        self.wait_seats = nn.Linear(wp.P, width, bias=False)

    def details(self, options, seats, state, counts, players):
        unseen = 1 - state[:, 54:88]
        mass = counts.detach()[:, 1:].softmax(-1)
        next_tile = players.discards[..., : hf.FACES].detach()
        facts = torch.cat(
            (
                mass,
                unseen[:, None, :, None].expand_as(mass[..., :1]),
                next_tile[..., None],
            ),
            -1,
        )
        keys = torch.tanh(
            self.release_face.weight
            + self.release_seat(seats[:, 1:])[:, :, None]
            + self.release_facts(facts)
        )
        query = self.release_query(options)
        scores = query @ keys.flatten(1, 2).transpose(1, 2) / 4
        released = (
            scores.unflatten(-1, (3, hf.FACES))
            + self.release_bias(keys).squeeze(-1)[:, None]
        )
        return hf.HandDetails(
            self.finish(options),
            self.deal_in(options) if self.deal_in is not None else None,
            released,
            self.offered(options),
            unseen > 0,
        )

    def forward(
        self,
        state,
        inventory,
        mask,
        shape,
        safety,
        situation,
        seats,
        risks,
        players,
        counts,
        choices,
        info,
        rows,
        change,
        visibility,
        unseen,
        riichi_delta,
        wait_tiles=None,
        wait_seats=None,
        decision_tiles=None,
        opportunities=None,
        full_hand=None,
        board_faces=None,
        wait_safety=None,
    ):
        private = situation[:, :PRIVATE_FIELDS]
        known = situation[:, PRIVATE_FIELDS:].unflatten(-1, (4, self.seat_fields))
        status = self.status(torch.cat((state, private), -1))
        # No loss on our hand can tune the public or rival predictors.
        seats = self.seats(torch.cat((seats.detach(), known), -1))
        future = self.future(torch.cat((players.discards, players.times), -1).detach())
        seats = torch.cat((seats[:, :1], seats[:, 1:] + future), 1)
        tiles = (
            self.face(inventory[..., 1])
            + self.flag(inventory[..., 7])
            + self.source(inventory[..., 8])
            + self.tile(torch.cat((shape, safety), -1))
            + self.risk(risks.detach())
        )
        if self.wait_head is not None:
            tiles = tiles + self.wait_tiles(wait_tiles.detach())
            seats = seats + self.wait_seats(wait_seats.detach())
        if decision_tiles is not None:
            tiles = tiles + self.decision_projection(decision_tiles)
        padding = nn.functional.pad(mask, (4, 0), value=False)
        if full_hand is not None:
            m = full_hand.tokens
            fixed = (
                self.face(m[..., 1])
                + self.flag(m[..., 7])
                + self.source(m[..., 8])
                + self.meld_kind(m[..., 0])
                + self.meld_group(m[..., GROUP])
                + self.meld_relative(m[..., OFFSET])
            )
            tiles = full_hand.merge(tiles, fixed)
            padding = nn.functional.pad(m[..., 0] == 0, (5, 0), value=False)
        context = torch.cat((status[:, None], seats), 1)
        identity = self.face.weight[1 : hf.FACES + 1]
        if self.hand_only:
            # No global token in either private self-attention layer. At the
            # readout, the masked mean replaces the former global summary.
            if self.table is None:
                raise ValueError("late context requires the hand table")
            pad = padding[:, 5:]
            if self.table_mode == "split":
                # Read between the hand layers, then again after the action.
                encoded = self.encoder.layers[0](tiles, src_key_padding_mask=pad)
                encoded = self.extra_read(encoded, context, board_faces, identity)
                for layer in self.encoder.layers[1:]:
                    encoded = layer(encoded, src_key_padding_mask=pad)
                encoded = self.encoder.norm(encoded)
            else:
                encoded = self.encoder(tiles, src_key_padding_mask=pad)
            hand = summarize(encoded, pad)[:, : PAD_HAND + 1]
        else:
            tokens = torch.cat((context, tiles), 1)
            if self.table_mode in JOINT_MODES:
                facts = self.board_norm(
                    identity + self.board_input(board_faces.detach())
                )
                joint = torch.cat((tokens, facts), 1)
                joint_pad = nn.functional.pad(padding, (0, hf.FACES), value=False)
                if self.table_mode == "joint_readout":
                    for layer in self.encoder.layers[:-1]:
                        joint = layer(joint, src_key_padding_mask=joint_pad)
                    encoded = self.encoder.norm(
                        read_prefix(
                            self.encoder.layers[-1], joint, joint_pad, tokens.size(1)
                        )
                    )
                else:
                    encoded = self.encoder(joint, src_key_padding_mask=joint_pad)
                    encoded = encoded[:, : tokens.size(1)]
            else:
                encoded = self.encoder(tokens, src_key_padding_mask=padding)
            context = encoded[:, :5]
            # Fixed rows inform the forecast but never acquire an action ID.
            if self.pool_hand:
                hand = summarize(encoded[:, 5:], padding[:, 5:])[:, : PAD_HAND + 1]
            else:
                hand = torch.cat((encoded[:, :1], encoded[:, 5 : 5 + PAD_HAND]), 1)
        # An alternative chi cannot change the forecast for another chi.
        # Query only the outcome rows of the action under consideration.
        candidates, _ = self.actions(
            hand,
            mask,
            choices,
            info,
            self.face,
            self.source,
            rows,
            visibility=visibility,
            unseen=unseen,
            riichi_delta=riichi_delta,
            opportunities=opportunities,
            wait_safety=wait_safety,
        )
        options = candidates.gather(1, hf.option_indices(candidates, choices))
        options = options + hand[:, :1] + self.change(change)
        if self.table is not None:
            options = self.table(options, context, board_faces, identity)
            if self.table_mode == "double":
                options = self.extra_read(options, context, board_faces, identity)
        details = self.details(options, seats, state, counts, players)
        if self.wait_head is not None:
            logits = self.wait_head(options)
            if logits.size(-1) != wp.WIDTH:
                logits = logits.unflatten(-1, (wp.FACES, wp.WIDTH))
            details = details._replace(wait_logits=logits)
        if self.turn_head is not None:
            details = details._replace(turn_logits=self.turn_head(options))
        if self.whole is not None:
            details = details._replace(whole_logits=self.whole(options))
        raw = self.predict(options)
        if self.distance_weight is not None:
            raw, details = self.apply_distances(raw, details, rows)
        return raw, options, hand[:, :1], details


class ForecastInput(nn.Module):
    """Project detached prospects into the first inputs of one decision tower."""

    def __init__(self, width, original, *, future_deal=True):
        super().__init__()
        self.register_buffer("scale", original.scale)
        self.project = original.project
        self.wait_project = None
        self.compact_waits = False
        self.rank_project = original.rank_project
        # A small initial residual lets both towers see the same forecast
        # immediately. Its size, like the depth of the observer, is experimental.
        for projection in (self.project, self.rank_project):
            nn.init.xavier_uniform_(projection.weight, gain=0.2)
        self.reach = nn.Linear(width, width, bias=False)
        self.opened = nn.Linear(3, width, bias=False)
        self.details = nn.Linear(
            len(hf.FINISH) + 3 * int(future_deal) + 3 + 5 * 5, width, bias=False
        )

    def reset_joint_projections(self):
        """Same Xavier scale as one concatenated input, with separate masks.

        Do not give a three-feature block a larger prior per field than a
        distribution with dozens of bins. Keep zeros and absolute probabilities
        meaningful, even for a single legal action or a whole missing block.
        """
        blocks = (
            self.project,
            self.rank_project,
            self.overtake,
            self.details,
            self.settlement,
            self.turn_project,
            self.opened,
        )
        fan_in = sum(layer.in_features for layer in blocks)
        bound = (6.0 / (fan_in + self.project.out_features)) ** 0.5
        for layer in blocks:
            nn.init.uniform_(layer.weight, -bound, bound)

    @staticmethod
    @torch.no_grad()
    def local(forecast, ids, indices):
        """Neighbourhood and rival probabilities, aligned to each candidate."""
        d = forecast.details
        # Red and regular fives share a face. Off-suit offsets have no key.
        near = indices[(ids - 1) % hf.FACES].masked_fill(
            (ids == 0)[..., None], hf.FACES
        )
        valid = near != hf.FACES
        waits = forecast.features[..., hf.WAIT]
        wait = nn.functional.pad(waits, (0, 1)).gather(-1, near)
        release = d.released.sigmoid() * d.possible[:, None, None]
        lookup = near[:, :, None].expand(-1, -1, 3, -1)
        local = nn.functional.pad(release, (0, 1)).gather(-1, lookup)
        # An offer after reaching the first wait is not necessarily a legal ron.
        readiness = 1 - forecast.features[..., hf.TIME.stop - 1 : hf.TIME.stop]
        return torch.cat(
            (
                d.finish.sigmoid() * forecast.features[..., :1],
                *((d.deal_in.sigmoid(),) if d.deal_in is not None else ()),
                d.offered.sigmoid() * readiness,
                valid,
                wait,
                local.flatten(2),
            ),
            -1,
        ).masked_fill(~forecast.active[..., None], 0)

    def forward(self, forecast, opened, choices, inventory, local):
        values = forecast.features.detach() / self.scale
        if self.compact_waits:
            # Keep the 34-way supervised task and local lookups, but don't
            # duplicate the entire vector on every decision token.
            values = torch.cat(
                (
                    values[..., : hf.WAIT.start],
                    values[..., hf.WAIT.stop :],
                    forecast.wait_profile.detach(),
                ),
                -1,
            )
        if forecast.overtake is not None:
            values = torch.cat(
                (
                    values[..., : hf.YAKU.stop - hf.COMPOSITES],
                    values[..., hf.YAKU.stop :],
                ),
                -1,
            )
        delta = self.project(values)
        if forecast.overtake is not None:
            delta = delta + self.overtake(forecast.overtake)
        ranks = forecast.placement_features.detach()
        if self.compact_waits:
            # Current rank, next rank and signed change. The gross receipt
            # and final utilities already use their own point scales.
            ranks = torch.cat((ranks[..., :3] / 4, ranks[..., 3:]), -1)
        delta = delta + self.rank_project(ranks)
        delta = delta + self.details(local)
        if forecast.details.scores is not None:
            extra = torch.cat(
                (
                    forecast.details.scores.features(),
                    forecast.details.payments.features(
                        forecast.features[..., hf.GROSS]
                    ),
                ),
                -1,
            )
            delta = delta + self.settlement(extra) * forecast.active[..., None]
        if forecast.details.turn_logits is not None:
            turns = forecast.details.turn_logits.detach().sigmoid()
            delta = delta + self.turn_project(turns) * forecast.active[..., None]
        if self.wait_project is not None:
            delta = delta + self.wait_project(forecast.wait_profile.detach().flatten(2))
        kind = choices[..., 0]
        call = (kind >= 3) & (kind <= 5)
        delta = delta + self.opened(opened.detach()) * call[..., None]
        return route_options(delta, choices, inventory, self.reach)


def route_options(delta, choices, inventory, reach):
    kind = choices[..., 0]
    # Riichi and dama are two different prospects at a single physical slot.
    slot = (choices[..., 2:3] - 1).clamp_min(0)
    thrown = torch.where(choices[..., 1:2] == 1, reach(delta), delta)
    tiles = delta.new_zeros(len(delta), PAD_HAND, delta.size(-1))
    tiles.scatter_add_(1, slot.expand_as(delta), thrown * (kind == 1)[..., None])
    # The pass prospect is common to all responses. Anchor it to an
    # incoming discard, or to the whole hand on self-draw decisions.
    offer = marked(inventory)
    anchor = torch.where(offer.any(1, keepdim=True), offer, inventory[..., 0] != 0)
    passed = (delta * (kind == 2)[..., None]).sum(1, keepdim=True)
    tiles = tiles + passed * anchor[..., None]
    # Keep each response on its own option row. Never mix e.g. three
    # possible chi into a fictitious meld, nor count it as a held tile.
    options = delta * (kind > 2)[..., None]
    return tiles, options
