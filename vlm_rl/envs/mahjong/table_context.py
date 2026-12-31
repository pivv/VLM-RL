"""Physical hand slots and their private view of the table."""

from math import log
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import wu_fast
from .constants import PAD_HAND
from .response_decoder import GROUP
from .safety import RIVER_CONTEXT

# Suit/rank, dora, held/visible, durable safety, four seat count distributions,
# four marginal waits and the three next-discard probabilities.
FACE_FACTS = 5 + 1 + 2 + 7
FACE_FIELDS = FACE_FACTS + 4 * 5 + 4 + 3
HAND_CAPACITY = PAD_HAND + 4  # one extra physical tile per kan
ADDED_TILE = 5  # private hand only. 2 still denotes the original claimed tile.


def seat_winds(state):
    """Current dealer is East. Relative row zero is always the observing seat."""
    dealer = state[:, 8:12].argmax(1, keepdim=True)
    return (torch.arange(4, device=state.device) - dealer) % 4


def round_fields(state):
    return torch.cat((state[:, 16:20], state[:, 88:]), -1)


def seat_fields(state, flags):
    """Public score, riichi, dealer, starting seat and declaration timing."""
    status = state[:, :16].reshape(-1, 4, 4).transpose(1, 2)
    timing = flags.to(state.dtype) / wu_fast.constant(state, (1, 1, 20))
    return torch.cat((status, timing), -1)


class TokenRoles(nn.Module):
    """Extra role tags for a joint table. Physical tiles already have role IDs."""

    def __init__(self, width):
        super().__init__()
        self.round = nn.Parameter(torch.randn(width) * 0.1)
        self.seat = nn.Parameter(torch.randn(width) * 0.1)
        self.face = nn.Parameter(torch.randn(width) * 0.1)
        self.wind = nn.Embedding(4, width)
        self.claim = nn.Embedding(17, width, padding_idx=0)
        nn.init.normal_(self.wind.weight, std=0.1)
        nn.init.normal_(self.claim.weight[1:], std=0.1)

    def forward(self, state, table, players):
        return table + self.round, players + self.seat + self.wind(seat_winds(state))


class MatchupHand(NamedTuple):
    tokens: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    padding: torch.Tensor


class FullHand(NamedTuple):
    """Private attention layout. The original 14 pointer IDs never change."""

    tokens: torch.Tensor
    fixed: torch.Tensor
    own_events: torch.Tensor

    def merge(self, playable, fixed):
        return torch.where(
            self.fixed[..., None],
            fixed,
            F.pad(playable, (0, 0, 0, HAND_CAPACITY - PAD_HAND)),
        )

    def split(self, encoded):
        # Keep the pooled state, reserve the pointer rows for action features.
        playable = encoded[:, : PAD_HAND + 1].masked_fill(
            F.pad(self.fixed[:, :PAD_HAND], (1, 0))[..., None], 0
        )
        return playable, (self, encoded[:, 1:])


@torch.no_grad()
def full_hand(tokens, reader):
    """Reuse the expanded public groups without changing visibility or counts.

    The offered tile, when present, already occupies the next hand slot.
    A kakan contributes only its fourth tile after the three original pon rows.
    """
    hand, events = tokens[:, :PAD_HAND], tokens[:, PAD_HAND:]
    role = events[..., 0]
    own = (events[..., 5] == 0) & (role >= reader.chi) & (role <= reader.chakan)
    # Input slots are contiguous. Reserve index zero for ignored events.
    pos = (hand[..., 0] != 0).sum(1, keepdim=True) + own.long().cumsum(1)
    pos = pos.masked_fill(~own, 0)
    rows = tokens.new_zeros(len(tokens), HAND_CAPACITY + 1, tokens.size(-1))
    rows.scatter_add_(1, pos[..., None].expand_as(events), events)
    rows = rows[:, 1:]
    fixed = rows[..., 0] != 0
    # The river records *when* the pon was upgraded. The hand contains a
    # four-tile kan now, with distinct original-claim and upgrade markers.
    upgrade = rows[..., 0] == reader.chakan
    groups = rows[..., GROUP]
    added = groups.new_zeros(len(rows), 5).scatter_add_(1, groups, upgrade.long())
    rows[..., 0].masked_fill_(added.gather(1, groups) > 0, reader.chakan)
    rows[..., 7].masked_fill_(upgrade, ADDED_TILE)
    return FullHand(rows + F.pad(hand, (0, 0, 0, HAND_CAPACITY - PAD_HAND)), fixed, own)


@torch.no_grad()
def face_fields(
    state,
    events,
    reader,
    durable,
    counts,
    public,
    rivals,
    discards,
    *,
    facts_only=False,
):
    """One shared board view. Never flatten hypothetical actions into these keys."""
    f = torch.arange(34, device=state.device)
    ids = (events[..., 1] - 1) % 34
    dora = state.new_zeros(len(state), 34).scatter_add_(
        1, reader.dora[ids], (events[..., 0] == 2).to(state.dtype)
    )
    identity = torch.cat((reader.suits, ((f % 9 + 1) / 9)[:, None]), -1)
    facts = (
        identity.expand(len(state), -1, -1),
        dora[..., None],
        state[:, 20:88].reshape(-1, 2, 34).transpose(1, 2),
        durable,
    )
    if facts_only:
        return torch.cat(facts, -1).to(state.dtype)
    ready_wait = torch.cat((public[:, :1, :35], rivals[:, :, :35]), 1).sigmoid()
    waiting = ready_wait[..., :1] * ready_wait[..., 1:]
    return torch.cat(
        (
            *facts,
            counts.softmax(-1).transpose(1, 2).flatten(2),
            waiting.transpose(1, 2),
            discards[..., :34].transpose(1, 2),
        ),
        -1,
    ).to(state.dtype)


class Details(NamedTuple):
    round: torch.Tensor
    seats: torch.Tensor
    events: torch.Tensor


@torch.no_grad()
def detail_fields(state, events, reader, river):
    """Decision-only facts. Seat order starts with us and follows turn order."""
    index = (state[:, 16] * 12).round().long()
    regular = 4 + 4 * state[:, 88].long()
    round_fields = torch.stack(
        (
            index // 4 == 0,
            index // 4 == 1,
            index // 4 == 2,
            index.remainder(4) / 3,
            index == regular - 1,
            index >= regular,
        ),
        -1,
    )
    # Sort by actual points, then by distance from the initial dealer.
    points = (250 * state[:, :4]).round()
    dealer = state[:, 8:12].argmax(-1)
    order = (torch.arange(4, device=state.device) + (index - dealer)[:, None]) % 4
    key = points * 4 - order
    rank = (key[:, None, :] > key[:, :, None]).sum(-1)
    role, owner = events[..., 0], events[..., 5]
    throw = (role == reader.discard) | (role == reader.riichi)
    by_seat = owner[..., None] == torch.arange(4, device=state.device)
    counts = ((by_seat & throw[..., None]).int()).cumsum(1)
    ordinal = counts.gather(-1, owner[..., None]).squeeze(-1) * throw
    # Ankan occupies a set but does not open the hand. A kakan upgrades
    # a previous pon, and is already covered by that pon's public record.
    opened = (role >= reader.chi) & (role <= reader.daiminkan)
    seats = torch.stack(
        (
            rank / 3,
            reader.meld_counts(events) / 4,
            (by_seat & opened[..., None]).any(1),
            (by_seat & throw[..., None]).sum(1) / 24,
        ),
        -1,
    )
    claimed = throw & (events[..., GROUP] != 0)
    extra = torch.cat((river, (ordinal / 24)[..., None], claimed[..., None]), -1)
    return Details(round_fields.to(state.dtype), seats.to(state.dtype), extra)


@torch.no_grad()
def decision_targets(state, thresholds):
    """Signed opponent lead. Keep original point units for all rule comparisons."""
    # Run the unary kernel on the full allocation, not a strided view
    # starting one float into each seat. The first column is the signed gap.
    result = thresholds.asinh()
    result[..., 0] = state[:, 1:4] - state[:, :1]
    return result


class Table(NamedTuple):
    memory: torch.Tensor
    bias: torch.Tensor


def attend_prefix(
    attention, tokens, padding, count, *, mask=None, norm=None, dropout=None
):
    """Residual attention with all input keys and only the requested queries."""
    keys = norm(tokens) if norm is not None else tokens
    update = attention(
        keys[:, :count],
        keys,
        keys,
        key_padding_mask=padding,
        attn_mask=mask,
        need_weights=False,
    )[0]
    return tokens[:, :count] + (dropout(update) if dropout is not None else update)


def read_prefix(layer, tokens, padding, count, *, mask=None):
    """Pre-norm encoder block. Only the requested rows need outputs.

    All rows still contribute K and V, and receive gradients through them.
    In this model dropout is zero and the FFN and norms act independently
    on each row, so the retained predictions match full self-attention.
    """
    if not layer.norm_first:
        raise ValueError("prefix readout requires a pre-norm encoder")
    selected = attend_prefix(
        layer.self_attn,
        tokens,
        padding,
        count,
        norm=layer.norm1,
        dropout=layer.dropout1,
        mask=mask,
    )
    hidden = layer.activation(layer.linear1(layer.norm2(selected)))
    return selected + layer.dropout2(layer.linear2(layer.dropout(hidden)))


def summarize(tiles, padding):
    """Restore the 1-based pointer convention only at readout boundaries."""
    live = (~padding).unsqueeze(-1)
    pool = tiles.masked_fill(~live, 0).sum(1, keepdim=True)
    mean = pool / live.sum(1, keepdim=True).clamp_min(1)
    return torch.cat((mean, tiles), 1)


def group_bias(roles, first_discard, first_meld, dtype):
    """Equal total attention at tied logits per nonempty family, not per tile.

    This prior is an experiment. A long river should not suppress the single
    round key by token count alone. The network can override it via Q.K.
    """
    group = 2 + (roles >= first_discard).long() + (roles >= first_meld).long()
    group = F.pad(group, (5, 0), value=1)
    group[:, 0] = 0
    valid = F.pad(roles != 0, (5, 0), value=True)
    counts = group.new_zeros(len(group), 5).scatter_add_(1, group, valid.long())
    bias = -counts.gather(1, group).clamp_min(1).float().log()
    return bias.masked_fill(~valid, -torch.inf).to(dtype)


class TableContext(nn.Module):
    """A private policy/value input. Never pass its keys to the public observer."""

    def __init__(self, width, kinds):
        super().__init__()
        self.keep_own_calls = False
        self.first_discard = kinds.index("discard")
        self.first_meld = kinds.index("chi")
        self.seat = nn.Linear(7, width)
        self.inventory = nn.Linear(68, width, bias=False)
        self.faces = None
        self.prediction = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def enable_details(self, width):
        self.round_extra = nn.Linear(6, width, bias=False)
        self.seat_extra = nn.Linear(4, width, bias=False)
        self.river = nn.Linear(RIVER_CONTEXT + 2, width, bias=False)

    def forward(
        self,
        tower,
        state,
        offer,
        flags,
        events,
        event_embeddings,
        own_status,
        known_seats,
        estimates,
        faces=None,
        details=None,
        hand=None,
        face_adjustment=None,
    ):
        # Current round, counters, live wall, match format. Per-seat scores
        # and riichi status have their own keys, in relative seat order.
        table = tower.state(round_fields(state))[:, None]
        players = self.seat(seat_fields(state, flags))
        if details is not None:
            table = table + self.round_extra(details.round)[:, None]
            players = players + self.seat_extra(details.seats)
            event_embeddings = event_embeddings + self.river(details.events)
        players = players + tower.seat.weight + known_seats
        # Own private features belong only to our own decision-side seat row.
        private = tower.role(offer)
        if self.inventory is not None:
            private = private + self.inventory(state[:, 20:88])
        players = players + F.pad(private[:, None] + own_status, (0, 0, 0, 3))
        if self.prediction is not None:
            players = players + self.prediction(estimates)
        tags = getattr(tower, "token_roles", None)
        if tags is not None:
            table, players = tags(state, table, players)
        keys = [table, players, event_embeddings]
        roles = events[..., 0]
        if hand is not None and not self.keep_own_calls:
            # Legacy towers omit own calls. WU keeps both the fixed hand
            # members and their public time/source, with one physical count.
            roles = roles.masked_fill(hand.own_events, 0)
        bias = group_bias(roles, self.first_discard, self.first_meld, table.dtype)
        if self.faces is not None:
            # Same face identities as the hand. A distinct group prior keeps
            # 34 keys from outweighing the round at equal attention logits.
            faces = tower.face.weight[None, 1:35] + self.faces(faces)
            if face_adjustment is not None:
                faces = faces + face_adjustment
            keys.append(faces if tags is None else faces + tags.face)
            bias = F.pad(bias, (0, 34), value=-log(34))
        return Table(self.norm(torch.cat(keys, 1)), bias)


class HandDecoder(nn.Module):
    """Read the same table in the first one or two blocks, then mix the hand."""

    def __init__(
        self,
        decoder,
        width,
        *,
        tile_heads=False,
        reads=1,
        table_self=False,
        fusion="cross",
    ):
        super().__init__()
        self.fusion = fusion
        joint = fusion != "cross"
        self.norm = decoder.norm
        self.layers = nn.ModuleList()
        for i, source in enumerate(decoder.layers):
            if i == 0 and not joint:
                self.layers.append(source)
                continue
            with torch.random.fork_rng(devices=[], enabled=i == 0):
                layer = nn.TransformerEncoderLayer(
                    width,
                    4,
                    2 * width,
                    dropout=0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
            # Preserve the previous self-attention and FFN initializations.
            for target, old in (
                (layer.self_attn, source.self_attn),
                (layer.norm1, source.norm1),
                (layer.norm2, source.norm3),
                (layer.linear1, source.linear1),
                (layer.linear2, source.linear2),
            ):
                target.load_state_dict(old.state_dict())
            # Allocate the usual self-only block above in both settings
            # so that changing reads preserves the RNG for downstream layers.
            if i < reads and not joint:
                layer = source
                # PyTorch clones decoder parameters. Start the added read
                # independently while preserving its matched self and FFN.
                with torch.random.fork_rng(devices=[]):
                    nn.init.xavier_uniform_(layer.multihead_attn.in_proj_weight)
                    nn.init.xavier_uniform_(layer.multihead_attn.out_proj.weight)
            self.layers.append(layer)

        self.table_self = None
        self.table_summary = None
        if table_self and not joint:
            # Table keys have already passed through TableContext.norm. Match
            # the parameter count of one extra cross read, including its norm.
            with torch.random.fork_rng(devices=[]):
                self.table_self = nn.MultiheadAttention(width, 4, batch_first=True)
                self.table_norm = nn.LayerNorm(width)
                if table_self == 2:
                    self.table_summary = nn.MultiheadAttention(
                        width, 4, batch_first=True
                    )
                    self.summary_norm = nn.LayerNorm(width)

        # Keep the hypothetical declaration's rule evidence and forecast
        # available to the tile without introducing another attention query.
        self.declaration = None
        if tile_heads:
            # Keep subsequent public layers seed-matched to WC.
            with torch.random.fork_rng(devices=[]):
                self.declaration = nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width, bias=False)
                )

    def forward(
        self, h, mask, table, change, inject, choices, fixed=None, option_ids=None
    ):
        # The temporary row 0 holds the pooled hand for existing action heads.
        # WU additionally reads the valid candidates in the joint blocks.
        end = PAD_HAND + 1
        pad = mask[:, 1:end]
        tiles = h[:, 1:end]
        if fixed is not None:
            layout, retained = fixed
            tiles = layout.merge(tiles, retained)
            pad = layout.tokens[..., 0] == 0
        if option_ids is not None:
            return self.alternatives(
                self, tiles, pad, h[:, end:] + change, option_ids, table
            )
        if self.table_self is not None:
            keys = table.memory
            delta = self.table_self(
                keys, keys, keys, key_padding_mask=table.bias, need_weights=False
            )[0]
            table = Table(self.table_norm(keys + delta), table.bias)
            if self.table_summary is not None:
                # Only the 39 fixed rows query again. Keep the first-pass
                # events available to the hand, with the same visibility mask.
                keys = table.memory
                fixed_rows = torch.cat((keys[:, :5], keys[:, -34:]), 1)
                update = self.table_summary(
                    fixed_rows,
                    keys,
                    keys,
                    key_padding_mask=table.bias,
                    need_weights=False,
                )[0]
                rows = self.summary_norm(fixed_rows + update)
                table = Table(
                    torch.cat((rows[:, :5], keys[:, 5:-34], rows[:, 5:]), 1),
                    table.bias,
                )
        if self.fusion == "cross":
            tiles = self.layers[0](
                tiles,
                table.memory,
                tgt_key_padding_mask=pad,
                memory_key_padding_mask=table.bias,
            )
        else:
            # One family for the physical hand, like each visible table family.
            prior = -(~pad).sum(1, keepdim=True).clamp_min(1).to(table.bias.dtype).log()
            joint_pad = torch.cat(
                (prior.expand_as(pad).masked_fill(pad, -torch.inf), table.bias), 1
            )
            # Keep the additive log-priors in inference too. A fused encoder
            # fast path can interpret a nonzero float as a blocked key.
            joint = torch.cat((tiles, table.memory), 1)
            first = read_prefix(self.layers[0], joint, joint_pad, joint.size(1))
            board = first[:, tiles.size(1) :]
            tiles = first[:, : tiles.size(1)]
        hand = summarize(tiles, pad)
        special = h[:, end:] + hand[:, :1] + change
        combined = torch.cat((hand, special), 1)
        prediction = None
        if inject is not None:
            combined, prediction = inject(combined)
        boundary = 1 + tiles.size(1)
        tiles = combined[:, 1:boundary]
        if self.declaration is not None:
            evidence = self.declaration(combined[:, boundary:])
            flags = choices[..., 1:2] == 1
            slots = (choices[..., 2:3] - 1).clamp_min(0)
            tiles = tiles.scatter_add(1, slots.expand_as(evidence), evidence * flags)
        for layer in self.layers[1:]:
            if self.fusion != "cross":
                tokens = torch.cat((tiles, board), 1)
                if self.fusion == "joint_readout" and layer is self.layers[-1]:
                    tiles = read_prefix(layer, tokens, joint_pad, tiles.size(1))
                else:
                    updated = read_prefix(layer, tokens, joint_pad, tokens.size(1))
                    board = updated[:, tiles.size(1) :]
                    tiles = updated[:, : tiles.size(1)]
            elif isinstance(layer, nn.TransformerDecoderLayer):
                tiles = layer(
                    tiles,
                    table.memory,
                    tgt_key_padding_mask=pad,
                    memory_key_padding_mask=table.bias,
                )
            else:
                tiles = layer(tiles, src_key_padding_mask=pad)
        final = torch.cat((summarize(tiles, pad)[:, :end], combined[:, boundary:]), 1)
        return self.norm(final), prediction
