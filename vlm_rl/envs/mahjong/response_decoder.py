"""U actor. Fixed melds belong to the hand, hypothetical ones to a single option."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import placement
from .yaku_distance import KANS, MELDS

# Public history adds three columns. Four slots per relative seat. The
# cardinality marker occurs on one row only, including the added kan event.
GROUP = 9
CARDINALITY = 10
OFFSET = 11  # 1..5 encode -2..+2 relative to the claimed face. 0 is absent.
# Four faces, relative seat payments, stick/honba deltas, rank change, repeat,
# hand ends, discard required after call, replacement draw and ippatsu break.
CHANGE = 12
OPTION = 4 + CHANGE


def token_faces(tokens):
    """Grouped inputs store one face per row, legacy melds pack up to four."""
    return tokens[..., 1:2] if tokens.size(-1) == OFFSET + 1 else tokens[..., 1:5]


def expand_events(tokens, history):
    """One tile per row. Keep the original timing and source of every tile."""
    first = len(tokens) - len(history)
    extra = sum(
        len(m.tiles) - 1 for m in history if m.kind in MELDS and m.kind != "chakan"
    )
    out = np.zeros((len(tokens) + extra, OFFSET + 1), dtype=tokens.dtype)
    out[:first, :GROUP] = tokens[:first]
    indices = [0] * 4
    pon = {}
    discards = {}
    pos = first
    for move, event in zip(history, tokens[first:], strict=True):
        if move.kind not in MELDS:
            out[pos, :GROUP] = event
            if move.kind in ("discard", "riichi"):
                discards[move.tiles[0]] = pos
            pos += 1
            continue
        seat = move.seat
        if move.kind == "chakan":
            # The original pon stays at its own time with its own called flag.
            slot = pon[seat, move.tiles[-1] // 4]
            pieces = event[4:5]
        else:
            indices[seat] += 1
            slot = 4 * event[5] + indices[seat]
            if move.kind == "pon":
                pon[seat, move.tiles[0] // 4] = slot
            pieces = event[1 : 1 + len(move.tiles)]
        out[pos, CARDINALITY] = len(move.tiles)
        for i, tile in enumerate(pieces):
            out[pos, :GROUP] = event
            out[pos, 1:5] = tile, 0, 0, 0
            out[pos, GROUP] = slot
            out[pos, OFFSET] = 3 + (i - move.called if move.kind == "chi" else 0)
            # Flag 2 means the first (now only) face came from a discard.
            taken = move.kind in ("chi", "pon", "daiminkan") and i == move.called
            out[pos, 7] = 2 if taken else 0
            # Link the two public records using the physical ID only while
            # encoding. Never expose copy numbers or alter the river's flags.
            if taken and move.tiles[i] in discards:
                out[discards[move.tiles[i]], GROUP] = slot
            pos += 1
    return out


def claim_links(tokens):
    """Pair a called discard only with the exact claimed member of its set.

    GROUP is unique within this view (four sets per relative seat). Discard
    rows have no meld offset. The pon upgrade is a different physical copy.
    """
    group = tokens[..., GROUP]
    return group.masked_fill((tokens[..., OFFSET] != 0) & (tokens[..., 7] != 2), 0)


def option_facts(obs, faces):
    """Conditional on acceptance. Never inspect the wall or another seat's offers."""
    rows = np.zeros((len(obs.choices), OPTION), np.float32)
    initial = (obs.dealer - obs.round_index) % 4
    for j, choice in enumerate(obs.choices):
        kind = choice.kind
        if kind in ("discard", "pass"):
            continue
        rows[j, : len(choice.tiles)] = [faces[t] for t in choice.tiles]
        delta = [0] * 4
        sticks = honba = 0
        repeat = False
        if kind == "riichi":
            delta[obs.seat] = -10  # scores are in hundreds of points
            sticks = 1
        elif kind == "yao9":
            repeat, honba = True, 1
        elif kind in ("ron", "tsumo") and obs.win and obs.win.payments:
            # Single winner before possible ura. Existing placement quotes
            # mark uncertain payments and whether this ends the match.
            delta = obs.win.payments
            sticks = -obs.sticks
            if not obs.win.ends:
                repeat = obs.seat == obs.dealer
                honba = 1 if repeat else -obs.honba
        after = [s + d for s, d in zip(obs.scores, delta, strict=True)]
        gain = placement.index(obs.scores, obs.seat, initial) - placement.index(
            after, obs.seat, initial
        )
        rows[j, 4:] = (
            *(delta[(obs.seat + offset) % 4] / 80 for offset in range(4)),
            sticks / 4,
            honba / 5,
            gain / 3,
            repeat,
            kind in ("ron", "tsumo", "yao9"),
            kind in ("chi", "pon"),
            kind in KANS,
            kind in MELDS and any(s.ippatsu for s in obs.seats),
        )
    return rows


def adjust_call_mass(logits, kind):
    """Use log-mean-exp relative to pass. Same conditional distribution over calls."""
    # 3..7 are chi/pon and the three kan kinds. A response offer contains
    # one family and pass. Identical alternatives must not multiply call odds.
    calls = (kind >= 3) & (kind <= 7)
    n = calls.sum(1, keepdim=True).clamp_min(1)
    return logits - calls * n.to(logits.dtype).log()


class ResponseDecoder(nn.Module):
    """One decoder for all offers. Never put two proposals on one attention axis."""

    def __init__(self, width):
        super().__init__()
        self.member = nn.Embedding(3, width)  # held, incoming, previously in pon
        self.change = nn.Linear(CHANGE, width, bias=False)
        self.used = nn.Parameter(torch.randn(width) * 0.02)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                width,
                4,
                2 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        )

    def forward(self, h, mask, players, backbone, forecast_inputs, facts, embeddings):
        c = forecast_inputs[0]
        n = c.size(1)
        hand, special = h[:, :-n], h[:, -n:]
        pad = mask[:, :-n]
        b, a = (~mask[:, -n:]).nonzero(as_tuple=True)
        hand = backbone.decoder.layers[0](hand, players, tgt_key_padding_mask=pad)
        if len(b):
            # [active proposals, query + up to 4 members, width]. A pass
            # has a query even with no members. Padding is never a hand tile.
            ids = c[b, a, 2:6]
            raw = facts[b, a]
            faces = raw[:, :4].long()
            held = ids > 0
            tiles = torch.where(
                held[..., None], hand[b[:, None], ids], embeddings.face(faces)
            )
            # Share chi geometry across suits, ranks and red/ordinary fives.
            kinds = c[b, a, :1]
            relative = (faces - 1) % 34
            claim = relative.masked_fill(held | (faces == 0), 0).amax(1, keepdim=True)
            offsets = 3 + torch.where(kinds == 3, relative - claim, 0)
            offsets = offsets.masked_fill((faces == 0) | (kinds < 3) | (kinds > 7), 0)
            tiles = tiles + embeddings.meld_relative(offsets)
            role = (~held).long() * (1 + (c[b, a, :1] == 7).long())
            query = special[b, a] + self.change(raw[:, 4:])
            group = torch.cat((query[:, None], tiles + self.member(role)), 1)
            padding = F.pad(faces == 0, (1, 0))
            # Only this candidate marks its consumed tiles in its own view.
            positions = torch.arange(hand.size(1), device=h.device)
            used = ((ids[..., None] == positions) & held[..., None]).any(1)
            memory_pad = F.pad(pad[b], (0, players.size(1)))

            def read(layer, target, state):
                memory = torch.cat(
                    (state[b] + used[..., None] * self.used, players[b]), 1
                )
                return layer(
                    target,
                    memory,
                    tgt_key_padding_mask=padding,
                    memory_key_padding_mask=memory_pad,
                )

            group = read(self.layers[0], group, hand)
            special = special.index_put((b, a), group[:, 0])
        combined, prediction = backbone.forecast(
            torch.cat((hand, special), 1), *forecast_inputs
        )
        hand, special = combined[:, :-n], combined[:, -n:]
        for layer in backbone.decoder.layers[1:]:
            hand = layer(hand, players, tgt_key_padding_mask=pad)
        if len(b):
            # Only the query receives its own forecast and placement evidence.
            group = torch.cat((special[b, a, None], group[:, 1:]), 1)
            group = read(self.layers[1], group, hand)
            special = special.index_put((b, a), group[:, 0])
        return backbone.decoder.norm(torch.cat((hand, special), 1)), prediction
