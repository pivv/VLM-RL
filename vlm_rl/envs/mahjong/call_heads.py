"""Read decisions from the shared Mahjong actor in V/W/X.

All three use the same state encoder once. Exact rule evidence and the
post-decision forecasts remain available even with the smallest head.
"""

import torch
from torch import nn

from . import yaku_distance as yd
from .constants import PAD_HAND
from .response_decoder import CHANGE
from .table_context import HandDecoder

MODES = ("hand", "incoming", "followup")
# Hand flags 0 and 1 are held and just drawn. Public meld members use 2.
CALL_FLAG, RON_FLAG = 3, 4
INCOMING_ACTIONS = (
    "chi_low",
    "chi_low_red",
    "chi_middle",
    "chi_middle_red",
    "chi_high",
    "chi_high_red",
    "pon",
    "pon_red",
    "daiminkan",
    "ron",
    "tsumo",
    "yao9",
    "ankan",
    "chakan",
    "pass",
)


def marked(tokens):
    return (tokens[..., 0] == 1) & (
        (tokens[..., 7] == CALL_FLAG) | (tokens[..., 7] == RON_FLAG)
    )


def declaration_logits(h, tokens, choices, actor, discard):
    """Look at the remaining hand for each legal declaration, sharing actor weights.

    The context already knows the proposed tile. Exclude that exact physical
    slot as a key, including when another copy remains. Never advance the game.
    """
    b, a = (choices[..., 1] == 1).nonzero(as_tuple=True)
    if not len(b):
        return h.new_zeros(choices.shape[:2])
    ids = choices[..., 2]
    after = tokens[b, :PAD_HAND, 0] == 0
    after.scatter_(1, ids[b, a, None] - 1, True)
    # Final actor CLS knows the table and opponents. Each query also sees
    # its exact deposit, post-discard waits and projected rank evidence.
    query = h[b, 0] + h[b, a - choices.size(1)]
    keys = h[b, 1 : PAD_HAND + 1]
    attn = actor.decoder.layers[-1].self_attn
    change, _ = attn(
        query[:, None], keys, keys, key_padding_mask=after, need_weights=False
    )
    global_after = actor.decoder.norm(query + change[:, 0])
    logits = discard(global_after)[:, 1]
    # Both rows use exactly the same conditional logit with opposite signs.
    by_tile = logits.new_zeros((len(h), PAD_HAND + 1))
    by_tile[b, ids[b, a]] = logits
    return by_tile.gather(1, ids)


def hand_votes(votes, choices, faces):
    """A held tile votes for -2, -1, +1, +2, pon or daiminkan.

    Signs are incoming minus held rank. Only the engine's exact tile tuples
    can receive scores. No independent Bernoulli choices or manual thresholds.
    """
    ids = choices[..., 2:6]
    members = ids > 0
    kind = choices[..., 0:1]
    rank = (faces - 1) % 34
    incoming = rank.masked_fill(members | (faces == 0), 0).amax(-1, keepdim=True)
    diff = incoming - rank
    channel = torch.where(kind == 3, diff + 2 - (diff > 0).long(), kind)
    b = torch.arange(len(votes), device=votes.device)[:, None, None]
    logits = votes[b, (ids - 1).clamp_min(0), channel.clamp(0, 5)]
    return (logits * members).sum(-1) / members.sum(-1).clamp_min(1)


def incoming_columns(choices, faces):
    """Chi low/mid/high and pon each have two forms (spend a red or keep it)."""
    held = choices[..., 2:6] > 0
    position = ((faces > 0) & ~held).long().argmax(-1)
    red = ((faces > 34) & held).any(-1).long()
    kind = choices[..., 0]
    actions = torch.where(
        kind == 3, 2 * position + red, torch.where(kind == 4, 6 + red, 8)
    )
    actions = torch.where(kind >= 8, kind + 1, actions)
    actions = torch.where((kind == 6) | (kind == 7), kind + 6, actions)
    return torch.where(kind == 2, len(INCOMING_ACTIONS) - 1, actions)


def tile_decisions(table, tokens, choices, faces, *, relative=True):
    """Rows are CLS then physical hand slots. No latent or action per absent face."""
    hand = tokens[:, :PAD_HAND]
    # A draw is already a member of the hand. Yao9 concerns the whole
    # starting hand, so its decision (like passing on a self-kan) uses CLS.
    kind = choices[..., 0]
    win = (kind == 9).any(1, keepdim=True)
    anchor = marked(hand) | (win & (hand[..., 7] == 1))
    slots = torch.arange(1, PAD_HAND + 1, device=table.device)
    index = (anchor * slots).sum(1)
    active = table[torch.arange(len(table), device=table.device), index]
    columns = incoming_columns(choices, faces)
    logits = active.gather(1, columns)
    # Closed and added kan are proposed by our own tiles, not an outside
    # discard. A prior pon has no hand pointers and casts no second vote.
    ids = choices[..., 2:6]
    b = torch.arange(len(table), device=table.device)[:, None, None]
    member = table[b, ids, columns[..., None]]
    owned = ids > 0
    votes = (member * owned).sum(-1) / owned.sum(-1).clamp_min(1)
    logits = torch.where((kind == 6) | (kind == 7), votes, logits)
    return logits - active[:, -1:] if relative else logits


def tile_scores(
    h, tokens, choices, facts, discard, response, readout, risk_bias, *, decisions=False
):
    """WD uses the same physical rows and channels in both independent towers.

    Preserve absolute scores here. Only the actor will form conditional
    probabilities or take differences against pass.
    """
    tiles = h[:, 1 : PAD_HAND + 1]
    slots = (choices[..., 2] - 1).clamp_min(0)
    scores = discard(tiles)
    if risk_bias is not None:
        scores = scores + risk_bias
    throws = scores.gather(1, slots[..., None].expand(-1, -1, 2))
    if decisions:
        options = h[:, -choices.size(1) :]
        channel = incoming_columns(choices, facts[..., :4].long())
        votes = response(options).gather(-1, channel[..., None]).squeeze(-1)
        # Each branch has its own conditional discard scores. Gate values
        # use only the shared readout, never a chi response channel.
        throws = torch.stack((throws[..., 0], discard(options)[..., 1]), -1)
        return throws, votes * (choices[..., 0] > 1) + readout(options).squeeze(-1)
    votes = tile_decisions(
        response(h[:, : PAD_HAND + 1]),
        tokens,
        choices,
        facts[..., :4].long(),
        relative=False,
    )
    options = h[:, -choices.size(1) :]
    return throws, votes + readout(options).squeeze(-1)


def followups(c, rows, evidence, hand, tokens):
    """One latent per (offer, red-aware follow-up discard), grouped by parent.

    Multiple win quotes for a single discard are evidence about that discard,
    never extra actions. Discarding a consumed tile is impossible.
    """
    b, r = (rows[..., yd.FOLLOWUP] > 0).nonzero(as_tuple=True)
    a = rows[b, r, yd.PARENT] - 1
    active = (c[b, a, 0] == 3) | (c[b, a, 0] == 4)
    b, r, a = b[active], r[active], a[active]
    values = evidence[b, r]
    keys = (b * c.size(1) + a) * 69 + rows[b, r, yd.FOLLOWUP]
    unique, idx = keys.unique(return_inverse=True)
    parent = unique // 69
    b, a = parent // c.size(1), parent % c.size(1)
    tiles = tokens[b, :PAD_HAND, 1]
    ids = torch.arange(1, PAD_HAND + 1, device=c.device)
    used = (ids == c[b, a, 2:6, None]).any(1)
    valid = (tiles == (unique % 69)[:, None]) & ~used
    chosen = (hand[b, 1 : PAD_HAND + 1] * valid[..., None]).sum(1) / valid.sum(
        1, keepdim=True
    ).clamp_min(1)
    pooled = hand.new_zeros(len(unique), hand.size(-1))
    pooled.index_add_(0, idx, values)
    count = pooled.new_zeros(len(unique)).index_add_(0, idx, values.new_ones(len(idx)))
    pooled = pooled / count[:, None].clamp_min(1)
    return parent, chosen, pooled


def read_with_players(
    decoder, h, mask, players, choices, change, inject, *, fixed=None, option_ids=None
):
    """Identical seat attention and candidate ordering in both towers.

    WU adds explicit options to the joint attention. Legacy decoders keep
    the options separate from the physical hand.
    """
    if isinstance(decoder, HandDecoder):
        return decoder(
            h,
            mask,
            players,
            change,
            inject,
            choices,
            fixed=fixed,
            option_ids=option_ids,
        )
    n = choices.size(1)
    hand, pad = h[:, :-n], mask[:, :-n]
    hand = decoder.layers[0](hand, players, tgt_key_padding_mask=pad)
    special = h[:, -n:] + hand[:, :1] + change
    combined, prediction = inject(torch.cat((hand, special), 1))
    hand = combined[:, :-n]
    for layer in decoder.layers[1:]:
        hand = layer(hand, players, tgt_key_padding_mask=pad)
    return decoder.norm(torch.cat((hand, combined[:, -n:]), 1)), prediction


class CallHead(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown call head")
        self.mode = mode
        self.change = nn.Linear(CHANGE, width, bias=False)
        if mode == "hand":
            self.output = nn.Linear(width, 6)
        elif mode == "incoming":
            self.output = nn.Linear(width, len(INCOMING_ACTIONS))
        else:
            self.after = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()
            )
            self.compare = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU())
            self.output = nn.Linear(width, 1)
        nn.init.orthogonal_(self.output.weight, gain=0.05)
        nn.init.zeros_(self.output.bias)

    def forward(self, h, mask, players, backbone, forecast_inputs, facts, embeddings):
        # W includes one explicitly marked offer among the actor hand slots.
        # Alternative melds are candidate evidence, never real hand members.
        return read_with_players(
            backbone.decoder,
            h,
            mask,
            players,
            forecast_inputs[0],
            self.change(facts[..., 4:]),
            lambda rows: backbone.forecast(rows, *forecast_inputs),
        )

    def score(self, base, model, h, t, c, facts, rows, evidence):
        kind = c[..., 0]
        call = (kind >= 3) & (kind <= 5)
        faces = facts[..., :4].long()
        hand, special = h[:, : -c.size(1)], h[:, -c.size(1) :]
        if self.mode == "hand":
            delta = hand_votes(self.output(hand[:, 1 : PAD_HAND + 1]), c, faces)
        elif self.mode == "incoming":
            # Read the exact same physical row for pass and accept. A ron
            # uses the offered tile, not a held copy of the winning face.
            table = self.output(hand[:, : PAD_HAND + 1])
            delta = tile_decisions(table, t, c, faces)
            return torch.where(kind >= 2, base - base[:, :1] + delta, base)
        else:
            parents, tiles, public = followups(c, rows, evidence, hand, t)
            flat = special.flatten(0, 1)
            z = tiles + self.after(public + flat[parents])
            # The discard head is trained on real turns. Use its likelihoods
            # as detached aggregation weights; no second policy invocation.
            value = model.discard(z)[:, 0].detach()
            peak = value.new_full((len(flat),), -torch.inf)
            peak.scatter_reduce_(0, parents, value, "amax")
            weight = ((value - peak[parents]) / 0.01).exp()
            denom = value.new_zeros(len(flat)).index_add_(0, parents, weight)
            pooled = flat.new_zeros(flat.shape).index_add_(
                0, parents, z * weight[:, None]
            )
            after = torch.where(
                (denom > 0)[:, None], pooled / denom[:, None].clamp_min(1), flat
            ).view_as(special)
            # For an open kan, the replacement tile is unknown. Keep the
            # pre-rinshan representation rather than inventing a discard.
            pair = torch.cat(
                (after, special[:, :1].expand_as(after), hand[:, :1].expand_as(after)),
                -1,
            )
            delta = self.output(self.compare(pair)).squeeze(-1)
        # Keep the same shared projection of rule and forecast evidence in
        # every variant, then set the arbitrary response origin to pass.
        scores = base + delta * call
        return torch.where(call.any(1, keepdim=True), scores - scores[:, :1], base)
