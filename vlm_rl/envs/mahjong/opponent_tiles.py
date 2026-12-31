"""Private, seat-conditioned queries over a shared public event memory.

34 faces are output coordinates. They are never additional public events.
No hidden tile IDs, synthetic slots or knowledge of the live wall is required.
"""

from math import comb, log

import torch
from torch import nn
from torch.nn import functional as F

from . import latency, safety, wu_fast
from . import rival_shape as rs
from . import table_context as tc
from . import turn_forecast as tf
from .constants import PAD_HAND
from .prospects import GOALS
from .response_decoder import CARDINALITY, token_faces
from .scoring import Scoring
from .yaku_distance import ROUTES, _counts, distances, suit_routes

FACES, COPIES = 34, 5


def random_hand_log_probs():
    """Hypergeometric reference, indexed by unseen pool, melds, unseen copies.

    Assume a uniform unseen pool only for the initial estimate. Learned
    residual logits capture selection, e.g. an opponent collecting one suit.
    """
    table = torch.full((137, 5, COPIES, COPIES), -torch.inf)
    for melds in range(5):
        size = 13 - 3 * melds
        for total in range(size, 137):
            for left in range(min(COPIES, total + 1)):
                for k in range(max(0, size - total + left), min(left, size) + 1):
                    table[total, melds, left, k] = log(
                        comb(left, k) * comb(total - left, size - k) / comb(total, size)
                    )
    return table


# 0, 1, 2, 3+ shanten or incompatible with existing melds. A route
# describes the concealed hand now, not the final yaku or inferred intention.
BINS = 5
ROUTE_LOGITS = len(GOALS) * BINS
# WJ shares the existing tenpai logit for zero. Predict 1..5 and 6+ if not ready.
SHANTEN_BINS = 6


def route_targets(obs, seat, concealed):
    exposed = obs.seats[seat].melds
    fixed = _counts({t for *_, group in exposed for t in group})
    opened = any(k != "ankan" for k, *_ in exposed)
    chi = any(k == "chi" for k, *_ in exposed)
    winds = (27 + (seat - obs.dealer) % 4, 27 + obs.round_index // 4)
    valuable = tuple(sorted({*winds, 31, 32, 33}))
    base = distances(
        concealed,
        fixed,
        valuable,
        chi=chi,
        open_simple=not opened or not (obs.game_type & 4),
    )
    flush = suit_routes(concealed, fixed, valuable, opened)
    values = list(base)
    for start in range(0, len(flush), 2 * len(ROUTES)):
        for j in (start, start + 2):
            values.append(flush[j] if flush[j + 1] else -1)
    return [min(3, d) if d >= 0 else 4 for d in values]


def seat_history_mask(events, heads, *, queries=False):
    """Run four independent history reads in a batch. Round and dora are shared.

    The sequence is round, four seats, then dora and history. Global tokens
    never mix seat events back into another seat in the next encoder layer.
    Public counts (including how many tiles are left) remain table-wide.
    """
    ids = events[..., 5].masked_fill(events[..., 6] == 0, -1)
    fixed = torch.arange(-1, 4, device=events.device).expand(len(events), -1)
    owner = torch.cat((fixed, ids), -1)
    reader = fixed[:, 1:].repeat_interleave(FACES, 1) if queries else owner
    blocked = (reader[:, :, None] != owner[:, None, :]) & (owner[:, None, :] >= 0)
    return blocked.repeat_interleave(heads, 0)


class TileReader(nn.Module):
    def __init__(
        self,
        width,
        kinds,
        *,
        opponent_shanten=False,
        rival_shape=False,
        turn_forecasts=False,
        reader_width=32,
        independent_width=False,
    ):
        super().__init__()
        self.discard, self.riichi, self.chi, self.daiminkan, self.chakan = (
            kinds.index(k) for k in ("discard", "riichi", "chi", "daiminkan", "chakan")
        )
        f = torch.arange(FACES)
        near = f[:, None] + torch.arange(-2, 3)
        valid = (near == f[:, None]) | (
            (f[:, None] < 27) & (near // 9 == f[:, None] // 9)
        )
        self.register_buffer(
            "indices", near.masked_fill(~valid, FACES), persistent=False
        )
        self.register_buffer(
            "dora",
            torch.tensor([Scoring.compute_dora_tile_type(i * 4) for i in range(FACES)]),
            persistent=False,
        )
        self.register_buffer("suits", F.one_hot(f // 9, 4).float(), persistent=False)
        # suit, rank, red, dora multiplier, unseen at -2..+2, discard number, called
        self.annotate = nn.Linear(14, width, bias=False)
        nn.init.zeros_(self.annotate.weight)
        dim = reader_width if independent_width else min(width, reader_width)
        self.face = nn.Linear(width, dim)
        self.player = nn.Linear(width, dim)
        self.local = nn.Linear(5 + 3 + 2, dim, bias=False)
        self.passage = None
        self.discard_sources = False
        self.all_rivers = False
        self.interaction = None
        self.pair_hands = False
        self.pair_opening_layers = 0
        self.export_latents = False
        self.opening = None
        self.memory = nn.Linear(width, dim)
        self.read = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.more_reads = nn.ModuleList()
        self.joint_encoder = None
        self.joint_hand = False
        self.hand_ron = None
        self.face_key = None
        self.face_mix = None
        self.register_parameter("seat_summary", None)
        self.private_read = None
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("prior", random_hand_log_probs(), persistent=False)
        self.size = nn.Linear(1, width, bias=False)
        nn.init.zeros_(self.size.weight)
        self.opponent_shanten = opponent_shanten
        self.turn_forecasts = turn_forecasts
        self.early_hand = False
        self.seat_focus = False
        self.context = None
        self.final_read = None
        self.table_read = None
        self.local_supervision = False
        self.routes = nn.Linear(
            width,
            tf.WIDTH + rs.WIDTH * rival_shape
            if turn_forecasts
            else SHANTEN_BINS
            if opponent_shanten
            else ROUTE_LOGITS,
        )
        self.count = nn.Linear(dim, COPIES)
        nn.init.zeros_(self.count.weight)
        nn.init.zeros_(self.count.bias)
        self.adjust = nn.Linear(dim, 1, bias=False)
        self.belief = nn.Linear(FACES, width, bias=False)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.belief.weight)

    def enable_face_mix(self):
        dim = self.read.embed_dim
        self.face_mix = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.mix_norm = nn.LayerNorm(dim)

    def mix_faces(self, queries):
        # Fold the seat into the batch axis. A public prediction must never
        # mix with one of the three private, blocker-aware estimates.
        x = queries.flatten(0, 1)
        update = self.face_mix(x, x, x, need_weights=False)[0]
        return self.mix_norm(x + update).reshape_as(queries)

    def join_hand(self, depth, *, encoder=None):
        if self.final_read != "unified" or self.private_read is None:
            raise ValueError("Joint hand layers require a unified reader")
        self.joint_hand = True
        width = self.read.embed_dim
        if encoder is not None:
            # Keep the first two independent attention initializations. Each
            # parameter must have a single owner for checkpointing and DDP.
            encoder.layers[0].self_attn = self.read
            if depth > 1:
                encoder.layers[1].self_attn = self.private_read
            self.joint_encoder = encoder
            self.read = self.norm = self.private_read = self.private_norm = None
            return
        # Preserve the initialization budget. The second attention now acts
        # on the whole sequence with the same isolation mask as layer one.
        if depth > 1:
            self.more_reads.append(
                nn.ModuleList((self.private_read, self.private_norm))
            )
        self.private_read = None
        self.private_norm = None
        for _ in range(depth - 2):
            self.more_reads.append(
                nn.ModuleList(
                    (
                        nn.MultiheadAttention(
                            width, self.read.num_heads, batch_first=True
                        ),
                        nn.LayerNorm(width),
                    )
                )
            )

    def _pair_tokens(self, pairs, held):
        # Token-wise only. All rivals share the MLP and keep their own masks.
        tokens = torch.cat((pairs, held), 1)
        if hasattr(self, "pair_input"):
            tokens = self.pair_input(tokens)
        return tokens

    def _insert_matchups(self, encoded, personal, n, group):
        if self.pair_opening_layers:
            # These private rows have already run through the opening layer.
            return torch.cat((encoded[:, :n], personal, encoded[:, n:]), 1)
        # Earlier layouts join the 34-face queries after the public layer.
        board, held = personal
        seats = encoded[:, group - 1 : n : group]
        me = seats[:, :1].expand(-1, 3, -1)
        pairs = self.matchup(torch.cat((me, seats[:, 1:], board), -1))
        return torch.cat(
            (encoded[:, :n], self._pair_tokens(pairs, held), encoded[:, n:]), 1
        )

    def opening_pairs(self, public, personal):
        # Use the global row and only the corresponding opponent's seat.
        # Our own points and the relative gaps are in board.
        board, held = personal
        table = public[:, :1].expand(-1, 3, -1)
        pairs = self.matchup(torch.cat((table, public[:, 2:5], board), -1))
        return torch.cat((self._pair_tokens(pairs, held), public), 1)

    @staticmethod
    def seat_limits(events, n, hand):
        """Only the matching private group, round and rival seat are keys.

        Sequence is [optional face prefix, three pairs, three hands, round,
        four seats, history...]. One forbidden-key column per rival suffices.
        """
        seats = torch.arange(1, 4, device=events.device)
        private = torch.cat((seats, seats.repeat_interleave(hand)))
        select = private[:, None] == seats
        denied = torch.cat(
            (
                ~select,
                select.new_zeros(1, 3),
                torch.arange(4, device=events.device)[:, None] != seats,
            )
        )
        keys = F.pad(denied, (0, 0, n, events.size(1)), value=True)
        return select, keys.expand(len(events), -1, -1)

    @staticmethod
    def _personal_mask(mask, n, hidden, heads, padding, scope=None):
        # Add rows and columns after the face prefix. Old queries cannot
        # read any inserted key, even via public history at the next layer.
        length = hidden.size(1)
        rows = torch.cat(
            (mask[:, :n], mask.new_zeros(len(mask), length, mask.size(2)), mask[:, n:]),
            1,
        )
        private = rows.new_ones(len(rows), rows.size(1), length)
        private[:, n : n + length] = hidden.repeat_interleave(heads, 0)[:, None]
        rows[:, n : n + length] = F.pad(padding, (n, 0)).repeat_interleave(heads, 0)[
            :, None
        ]
        result = torch.cat((rows[:, :, :n], private, rows[:, :, n:]), 2)
        if scope is not None:
            restrict, owned = scope
            denied = (restrict[:, None] & owned[:, None]).any(-1)
            result[:, n : n + length] |= denied.repeat_interleave(heads, 0)
        return result

    @staticmethod
    def _personal_factors(factors, n, length, scope=None):
        # Exact low-rank equivalent of the one-way mask for BF16 Flash.
        q, k = factors

        def insert(x, old, new):
            prefix = F.pad(x, (0, 1), value=old)
            empty = x.new_zeros(*x.shape[:2], length, x.size(-1))
            extra = F.pad(empty, (0, 1), value=new)
            return torch.cat((prefix[:, :, :n], extra, prefix[:, :, n:]), 2)

        q, k = insert(q, True, False), insert(k, False, True)
        if scope is not None:
            restrict, owned = scope
            extra = F.pad(restrict, (0, 0, n, q.size(2) - n - length))
            q = torch.cat((q, extra.expand(q.size(0), 1, -1, -1)), -1)
            k = torch.cat((k, owned[:, None]), -1)
        return q, k

    @staticmethod
    def _pair_limits(events, group, hand):
        """Three pair queries followed by three hands. Seat zero is common.

        Only the private rows have these extra constraints. Keep the factors
        separate so opening all rivers to the final public read cannot remove
        them from the pair queries as a side effect.
        """
        seats = torch.arange(1, 4, device=events.device)
        private = torch.cat((seats, seats.repeat_interleave(hand)))
        prefix = torch.arange(4, device=events.device).repeat_interleave(group)
        fixed = torch.cat((prefix, private)).expand(len(events), -1)
        owners = torch.cat((fixed, wu_fast.owners(events)), 1)
        return private[:, None] != seats, owners[..., None] == seats

    @latency.component("joint_faces")
    def joint_faces(
        self, query, public, padding, events, hand, hand_padding, personal=None
    ):
        """Self attention over faces, history and optionally the concealed hand.

        After the opening public layer, history no longer reads face keys.
        Each face block reads itself and its own history, optionally all
        rivers at the last read. Private pairs cannot feed back to either.
        """
        encoder = self.joint_encoder
        heads = (
            encoder.layers[0].self_attn if encoder is not None else self.read
        ).num_heads
        group = query.size(2)
        n = 4 * group
        hand_keys = hand.size(1) if self.joint_hand and self.face_key is None else 0
        parts = (query.flatten(1, 2), public)
        if hand_keys:
            parts = (*parts, self.memory(hand))
            padding = torch.cat((padding, hand_padding), 1)
        tokens = torch.cat(parts, 1)
        if hasattr(self, "token_input"):
            tokens = self.token_input(tokens)
        flash = hasattr(self, "token_input") and wu_fast.fused(tokens)
        if flash:
            factors = wu_fast.seat_factors(
                wu_fast.owners(events), faces=group, hand=hand_keys
            )
            prior = F.pad(padding, (n, 0))
        else:
            seat = torch.arange(4, device=tokens.device).repeat_interleave(group)
            different = seat[:, None] != seat[None, :]
            blocked = seat_history_mask(events, 1)
            # The four seat rows of the existing mask also specify exactly
            # which public keys each block of face tokens is allowed to use.
            faces = torch.cat(
                (
                    different.expand(len(tokens), -1, -1),
                    blocked[:, 1:5].repeat_interleave(group, 1),
                ),
                2,
            )
            mask = torch.cat((faces, F.pad(blocked, (n, 0), value=True)), 1)
            if hand_keys:
                # Hand rows can see the round/dora and other hand tiles.
                # Public rows, including seat zero, cannot relay a hand
                # tile or a rival estimate back to the public self reader.
                mask = F.pad(mask, (0, hand_keys, 0, hand_keys))
                mask[:, -hand_keys:, :n] = True
                mask[:, -hand_keys:, n:-hand_keys] = blocked[:, :1]
                mask[:, :group, -hand_keys:] = True
                mask[:, n:-hand_keys, -hand_keys:] = True
            mask |= F.pad(padding, (n, 0))[:, None, :]
            mask = mask.repeat_interleave(heads, 0)
        # Only face and summary queries survive the last layer. They may read
        # other rivers then, after those keys have been isolated from private
        # tiles, face estimates and other seats throughout the public encoder.
        shared = None
        if self.all_rivers:
            discard = (events[..., 0] == self.discard) | (events[..., 0] == self.riichi)
            shared = F.pad(discard, (n + 5, hand_keys)) & ~F.pad(padding, (n, 0))
        encoded = tokens
        if encoder is not None:
            scope = None
            limited = None
            if personal is not None:
                encoded = self._insert_matchups(encoded, personal, n, group)
                if self.pair_hands:
                    size = hand_padding.size(1)
                    scope = self._pair_limits(events, group, size)
                    if self.pair_opening_layers == 1:
                        limited = self.seat_limits(events, n, size)
                    hand_padding = hand_padding.repeat(1, 3)
                hidden = F.pad(hand_padding, (3, 0))
                length = hidden.size(1)
                if flash:
                    prior = torch.cat((prior[:, :n], hidden, prior[:, n:]), 1)
                    if limited is not None:
                        initial = self._personal_factors(factors, n, length, limited)
                    factors = self._personal_factors(factors, n, length, scope)
                else:
                    if limited is not None:
                        initial_mask = self._personal_mask(
                            mask, n, hidden, heads, padding, limited
                        )
                    mask = self._personal_mask(mask, n, hidden, heads, padding, scope)
                if shared is not None:
                    shared = F.pad(shared[:, n:], (n + length, 0))
            compact = (
                flash
                and scope is not None
                and not hand_keys
                and wu_fast.enabled("COMPACT_PAIRS")
            )
            history = wu_fast.pair_history(factors) if compact else None
            suffixes = {}
            for i, layer in enumerate(encoder.layers):
                seat_only = limited is not None and i == 0
                previous = encoded
                last = i == len(encoder.layers) - 1
                count = (
                    n + (3 if personal is not None else 0) if last else encoded.size(1)
                )
                if flash:
                    q, k = initial if seat_only else factors
                    if last and shared is not None:
                        if scope is None:
                            k = k & ~shared[:, None, :, None]
                        else:
                            k = torch.cat(
                                (k[..., :-3] & ~shared[:, None, :, None], k[..., -3:]),
                                -1,
                            )
                        if compact:
                            q, k = wu_fast.pair_readout((q, k))
                    elif compact and not seat_only:
                        q, k = history
                    encoded = wu_fast.block(
                        layer, encoded, prior, count, (q, k), suffixes=suffixes
                    )
                else:
                    blocked = (initial_mask if seat_only else mask)[:, :count]
                    if last and shared is not None:
                        keep = ~shared.repeat_interleave(heads, 0)[:, None]
                        if scope is None:
                            blocked = blocked & keep
                        else:
                            blocked = torch.cat(
                                (blocked[:, :n] & keep, blocked[:, n:]), 1
                            )
                    with wu_fast.precision(encoded):
                        encoded = tc.read_prefix(
                            layer, encoded, None, count, mask=blocked
                        )
            encoded = encoder.norm(encoded)
            # The auxiliary heads see the penultimate representation only.
            intermediate = F.layer_norm(previous[:, group:n], (tokens.size(-1),))
            result = (
                encoded[:, :group].unsqueeze(1),
                intermediate.unflatten(1, (3, group)),
                encoded[:, group:n].unflatten(1, (3, group)),
            )
            if self.export_latents:
                # Final layer updates only the face and seat queries.
                return (*result, previous[:, n : n + public.size(1)].detach())
            if personal is not None:
                return (*result, encoded[:, n : n + 3])
            if self.hand_ron is not None:
                # The final layer updates only face queries. Reuse its hand K/V
                # inputs after the preceding joint layers; no extra attention.
                held = F.layer_norm(previous[:, -hand_keys:], (tokens.size(-1),))
                return (*result, held)
            return result
        for read, norm in ((self.read, self.norm), *self.more_reads):
            previous = encoded
            if flash:
                with wu_fast.precision(encoded):
                    delta = wu_fast.attention(
                        read, encoded, prior, encoded.size(1), factors
                    )
            else:
                delta = read(
                    encoded, encoded, encoded, attn_mask=mask, need_weights=False
                )[0]
            encoded = norm(encoded + delta)
        own = encoded[:, :group, :].unsqueeze(1)
        local = encoded[:, group:n].unflatten(1, (3, group))
        if self.joint_hand:
            return own, previous[:, group:n].unflatten(1, (3, group)), local
        # Only the three rivals need outputs. Use the same rows for Q/K/V
        # on the prefix, with full public and private evidence in K/V.
        private = self.memory(hand)
        if hasattr(self, "token_input"):
            private = self.token_input(private)
        seq = torch.cat((encoded[:, group:], private), 1)
        allowed = torch.cat((padding, hand_padding), 1)
        if flash:
            with wu_fast.precision(seq):
                updated = seq[:, : 3 * group] + wu_fast.attention(
                    self.private_read,
                    seq,
                    F.pad(allowed, (3 * group, 0)),
                    3 * group,
                    wu_fast.private_factors(seq, group),
                )
        else:
            cross_seat = F.pad(different[group:, group:], (0, allowed.size(1)))
            updated = tc.attend_prefix(
                self.private_read,
                seq,
                F.pad(allowed, (3 * group, 0)),
                3 * group,
                mask=cross_seat,
            )
        other = self.private_norm(updated).reshape_as(local)
        return own, local, other

    def use_private_read(self, width):
        # WC: all 136 queries read public facts in parallel. Only the
        # opponents' 102 queries get a second read over owned physical tiles.
        dim = self.read.embed_dim
        self.private_read = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.private_norm = nn.LayerNorm(dim)
        self.summary = nn.Linear(dim, width, bias=False)

    def window(self, seen):
        """Fraction unseen. -1 outside the suit, 0 for all copies visible."""
        return F.pad(1 - seen, (0, 1), value=-1)[:, self.indices]

    def facts(self, ids, seen, dora):
        face = (ids - 1) % FACES
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        fields = torch.cat(
            (
                self.suits[face],
                ((face % 9 + 1) / 9).unsqueeze(-1),
                (ids > FACES).unsqueeze(-1),
                dora.gather(1, face).unsqueeze(-1),
                self.window(seen)[batch, face],
            ),
            -1,
        )
        return fields.masked_fill((ids == 0).unsqueeze(-1), 0)

    def public_fields(self, events):
        """Rebuild public counts even for a hypothetical post-discard view."""
        role, seat = events[..., 0], events[..., 5]
        ids = token_faces(events)
        thrown = (role == self.discard) | (role == self.riichi)
        calls = (role >= self.chi) & (role <= self.daiminkan)
        # A claimed discard stays in its original river. Count only new tiles
        # of the meld. An added kan contributes just the fourth copy.
        if ids.size(-1) == 1:
            duplicate = (calls & (events[..., 7] == 2))[..., None]
        else:
            pos = torch.arange(4, device=ids.device)
            duplicate = calls[..., None] & (pos == events[..., 7:8] - 2)
            duplicate |= (role[..., None] == self.chakan) & (pos > 0)
        include = (ids != 0) & ~duplicate
        face = (ids - 1) % FACES
        counts = self.suits.new_zeros(len(ids), FACES)
        counts.scatter_add_(1, face.flatten(1), include.flatten(1).to(counts.dtype))
        dora = torch.zeros_like(counts).scatter_add_(
            1, self.dora[face[..., 0]], (role == 2).to(counts.dtype)
        )
        # Mark the preceding discard only after the claim becomes public.
        called = thrown & F.pad(calls[:, 1:], (0, 1))
        seats = torch.arange(4, device=ids.device)
        index = ((seat[..., None] == seats) & thrown[..., None]).cumsum(1)
        ordinal = index.gather(-1, seat[..., None]).squeeze(-1) * thrown
        facts = self.facts(ids.flatten(1), counts / 4, dora)
        if ids.size(-1) > 1:
            facts = facts.reshape(*ids.shape, -1).sum(2)
        return torch.cat(
            (facts, (ordinal / 24).unsqueeze(-1), called.unsqueeze(-1)), -1
        ), (dora, counts / 4)

    def public(self, events):
        fields, facts = self.public_fields(events)
        return self.annotate(fields), facts

    def meld_counts(self, events):
        """Every set occupies three slots. Added kans upgrade a prior pon."""
        role = events[..., 0]
        new = (role >= self.chi) & (role < self.chakan)
        if events.size(-1) > CARDINALITY:
            new &= events[..., CARDINALITY] > 0
        return role.new_zeros(len(events), 4).scatter_add_(
            1, events[..., 5], new.long()
        )

    def local_fields(self, seen):
        # Sequence support for the queried win tile: left, middle or right.
        # This is an upper bound. A blocked sequence does not exclude
        # single/pair waits, seven pairs or thirteen orphans.
        window = self.window(seen)
        need = wu_fast.columns(window, 0, 1, 3, 4).clamp_min(0)
        sequences = torch.stack(
            (
                need[..., 0] * need[..., 1],
                need[..., 1] * need[..., 2],
                need[..., 2] * need[..., 3],
            ),
            -1,
        )
        return torch.cat(
            (window, sequences, (window[..., 2:3] > 0), (window[..., 2:3] >= 0.5)), -1
        )

    def opening_faces(self, inputs, seats, events, facts, passage, green):
        """Seat-local face keys for the public encoder. No concealed counts."""
        dora, seen = facts
        faces = inputs.face.weight[1 : 1 + FACES]
        if hasattr(inputs, "token_roles"):
            faces = faces + inputs.token_roles.face
        if green is not None:
            faces = faces + green
        public = torch.cat((self.local_fields(seen), dora[..., None]), -1)
        fields = public[:, None].expand(-1, seats.size(1), -1, -1)
        if self.passage is not None:
            if passage is None:
                passage = safety.passage_fields(events, self)
            fields = torch.cat((fields, passage[:, : seats.size(1)]), -1)
        return seats[:, :, None] + faces.unsqueeze(-3) + self.opening(fields)

    def actor_fields(self, counts, pred, ids):
        """[B, hand, 5 offsets, 23 fields]. Zeros outside the suit or at padding."""
        # A legal, exhausted face still has P(count=0)=1. Missing offsets have
        # an all-zero vector. The last three fields are P(ready) P(wait|ready).
        p = counts.detach().softmax(-1)
        q = pred.detach()[..., :35].sigmoid()
        waiting = q[..., :1] * q[..., 1:]
        by_face = torch.cat((p.transpose(1, 2).flatten(2), waiting.transpose(1, 2)), -1)
        batch = torch.arange(len(ids), device=ids.device)[:, None, None]
        fields = F.pad(by_face, (0, 0, 0, 1))[batch, self.indices[(ids - 1) % FACES]]
        return fields.masked_fill((ids == 0)[..., None, None], 0)

    def forward(
        self,
        players,
        state,
        tokens,
        public,
        facts,
        face_embedding,
        roles=None,
        green=None,
        *,
        passage=None,
        return_queries=False,
        personal=None,
    ):
        if self.early_hand and self.final_read is not None:
            raise ValueError(
                "early private attention and final read are separate experiments"
            )
        dora, public_seen, *opening = facts
        seen = public_seen if self.interaction is not None else state[:, 54:88]
        ids = tokens[:, :PAD_HAND, 1]
        hand = None
        if self.face_key is None:
            hand = face_embedding(ids) + self.annotate(
                F.pad(self.facts(ids, seen, dora), (0, 2))
            )
        # Public memory already contains the table CLS and all river/meld
        # events. Add private keys only after the public predictions.
        kv = self.memory(public)
        if opening:
            kv = kv + opening[0][:, : public.size(1)]
        prefix = 5 if self.joint_hand or self.private_read is not None else 1
        padding = F.pad(tokens[:, PAD_HAND:, 0] == 0, (prefix, 0))
        face = face_embedding.weight[1 : 1 + FACES]
        if roles is not None:
            face_tag, hand_tag = roles
            face = face + face_tag
            if hand is not None:
                hand = hand + hand_tag
        if green is not None:
            face = face + green
        face = self.face(face)

        public_fields = self.local_fields(public_seen)
        private_fields = self.local_fields(seen)

        def face_tokens(seats, fields):
            player = self.player(seats)[:, :, None]
            query = player + (face + self.local(fields))[:, None]
            if self.final_read is not None:
                # Self is the public observer. Only the other seats start with
                # our concealed blockers in their local tile/neighbour counts.
                correction = self.local(private_fields - public_fields)
                query = torch.cat((query[:, :1], query[:, 1:] + correction[:, None]), 1)
            return query, player

        def read(seats, fields, keys, mask, *, private_first=False):
            query, _ = face_tokens(seats, fields)
            if private_first:
                # Opponent queries can condition their very first read of
                # the river on private blockers. Never mix seats in attention.
                q = (
                    query[:, 1:] + self.local(private_fields - public_fields)[:, None]
                ).flatten(1, 2)
                private = self.memory(hand)
                delta = self.private_read(
                    q, private, private, key_padding_mask=ids == 0, need_weights=False
                )[0]
                rival = self.private_norm(q + delta).reshape_as(query[:, 1:])
                query = torch.cat((query[:, :1], rival), 1)
            q = query.flatten(1, 2)
            focused = (
                seat_history_mask(
                    tokens[:, PAD_HAND:], self.read.num_heads, queries=True
                )
                if self.seat_focus
                else None
            )
            delta = self.read(
                q,
                keys,
                keys,
                key_padding_mask=mask,
                attn_mask=focused,
                need_weights=False,
            )[0]
            return self.norm(q + delta).reshape_as(query)

        # Isolate the public self prediction at every attention layer.
        if self.final_read == "unified":
            q, player = face_tokens(players, public_fields)
            if opening:
                # Public face history is now contextualized. The private
                # count correction in face_tokens starts only at this depth.
                q = q + opening[0][:, -4 * FACES :].unflatten(1, (4, FACES))
            if self.passage is not None:
                if passage is None:
                    passage = safety.passage_fields(tokens[:, PAD_HAND:], self)
                q = q + self.passage(passage.to(q.dtype))
            if self.seat_summary is not None:
                # Same learned seed for every seat. The public seat identifies
                # the speaker. The last row has no face ID or tile count prior.
                summary = player + self.seat_summary
                q = torch.cat((q, summary), 2)
            private_padding = ids == 0
            if isinstance(personal, tc.MatchupHand):
                personal, private_padding = personal
            own, local, other, *context = self.joint_faces(
                q,
                kv,
                padding,
                tokens[:, PAD_HAND:],
                hand,
                private_padding,
                personal,
            )
        elif self.private_read is None:
            own = read(players[:, :1], public_fields, kv, padding)
            other = read(
                players[:, 1:],
                private_fields,
                torch.cat((kv, self.memory(hand)), 1),
                torch.cat((padding, ids == 0), 1),
            )
        elif self.early_hand:
            shared = read(players, public_fields, kv, padding, private_first=True)
            own, other = shared[:, :1], shared[:, 1:]
        else:
            shared = read(players, public_fields, kv, padding)
            own = shared[:, :1]
            local = shared[:, 1:]
            if self.final_read is None:
                difference = private_fields - public_fields
                local = local + self.local(difference)[:, None]
            q = local.flatten(1, 2)
            private = self.memory(hand)
            keys, pad = private, ids == 0
            if self.final_read == "joint":
                keys = torch.cat((kv, private), 1)
                pad = torch.cat((padding, pad), 1)
            delta = self.private_read(
                q, keys, keys, key_padding_mask=pad, need_weights=False
            )[0]
            if self.table_read is not None:
                table = self.table_read(
                    q, kv, kv, key_padding_mask=padding, need_weights=False
                )[0]
                delta = (delta + table) * 0.5
            other = self.private_norm(q + delta).reshape_as(shared[:, 1:])
        x = torch.cat((own, other), 1)
        if self.face_mix is not None:
            x = self.mix_faces(x)
            other = x[:, 1:]
        interaction = None
        summaries = x[:, :, FACES] if self.seat_summary is not None else None
        x = x[:, :, :FACES]
        if self.interaction is not None:
            summaries, interaction = self.interaction(
                summaries, x, kv, padding, passage, state[:, 4:8]
            )
        other = x[:, 1:]
        limits = torch.cat((public_seen[:, None], seen[:, None].expand(-1, 3, -1)), 1)
        n = torch.arange(COPIES, device=ids.device)
        left = (4 - 4 * limits).round().long()
        melds = self.meld_counts(tokens[:, PAD_HAND:])
        prior = self.prior[left.sum(-1, keepdim=True), melds[..., None], left]
        count = self.count(x) + prior
        expected = (count[:, 1:].detach().softmax(-1) * n).sum(-1)
        estimate = self.belief(expected / 4)
        if self.joint_hand or self.private_read is not None:
            pooled = summaries[:, 1:] if summaries is not None else other.mean(2)
            estimate = estimate + self.summary(pooled)
        result = count, self.adjust(other).squeeze(-1), estimate
        if self.hand_ron is not None:
            # Pair each physical hand tile with the same face of each rival.
            # Private hand context never enters public self predictions.
            held = context[0][:, None].expand(-1, 3, -1, -1)
            index = (ids - 1) % FACES
            matched = other.gather(2, index[:, None, :, None].expand_as(held))
            delta = self.hand_ron(torch.cat((held, matched), -1)).squeeze(-1)
            result = (*result, delta.masked_fill(ids[:, None] == 0, 0))
        if personal is not None:
            result = (*result, context[0])
        if self.local_supervision and return_queries:
            # The prior already enforces visible copy limits. Only the local
            # representation can receive gradients from this intermediate loss.
            initial = self.count(local[:, :, :FACES]) + prior[:, 1:]
            if interaction is not None:
                result = (*result, x, summaries, local, initial, interaction)
                return (*result, context[0]) if self.export_latents else result
            return (*result, x, summaries, local, initial)
        return (*result, x, summaries) if return_queries else result
