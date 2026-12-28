"""Centralized four-return critic for WU self-play and focused one-hand drills.

Relative seat zero always takes the action. Never feed table snapshots to
the policy, observer or branch executor. Rows carry face codes, not wall IDs.
"""

import torch
from torch import nn

from . import oracle_forecast
from . import table_context as tc
from .constants import PAD_HAND


@torch.no_grad()
def hands(dispatch, forecast=False):
    # See native/wu_table.hpp Output and Player. Read pre-step slots, including
    # when an ahead/rolling dispatch has newer routes than the host mirrors.
    states = torch.as_tensor(dispatch.pool.states)
    routes = getattr(dispatch, "routes", None)
    if routes is None:
        slots = torch.tensor([t.slot for t in dispatch.tables], device=states.device)
    else:
        slots = torch.as_tensor(routes)[:, 0].long()
    rows = states[:, : 258 if forecast else 152].index_select(0, slots)
    codes = encode_hands(rows)
    if not forecast:
        return codes
    dispatch.standing_source = (slots, rows)
    return oracle_forecast.packet(rows, codes, dispatch.pool, slots, dispatch.targets)


def encode_hands(rows):
    players = rows[:, 40:152].reshape(-1, 4, 28)
    relative = (rows[:, 17:18] + torch.arange(1, 4, device=rows.device)) % 4
    others = players.gather(1, relative[:, :, None].expand(-1, -1, 15))
    ids = others[:, :, 1:]
    red = ((ids == 16) | (ids == 52) | (ids == 88)) & (
        (rows[:, 25, None, None] & 2) == 0
    )
    codes = ids // 4 + 1 + 34 * red.int()
    return codes.masked_fill(
        torch.arange(PAD_HAND, device=rows.device) >= others[:, :, :1], 0
    ).to(torch.uint8)


@torch.no_grad()
def inventory(state, codes):
    """[B,34,4] concealed copies per other seat and remaining unseen copies.

    state already counts our tiles, indicators and distinct public tiles (a
    claimed discard only once). Never inspect wall order or hidden dead wall.
    """
    codes = codes.long()
    counts = state.new_zeros(len(state), 3, 34)
    counts.scatter_add_(2, (codes - 1) % 34, (codes != 0).to(state.dtype) * 0.25)
    remaining = (1 - state[:, 54:88] - counts.sum(1)).clamp_min(0)
    return torch.cat((counts.transpose(1, 2), remaining[..., None]), -1)


class Central(nn.Module):
    def __init__(self, width, forecast=False):
        super().__init__()
        # Mark the shorter reward horizon in the existing critic context token.
        # Same input sequence, transformer and Q readout for both objectives.
        self.practice_tag = nn.Parameter(torch.zeros(1, 1, width))
        self.action = nn.Linear(width, width)
        self.recipient = nn.Linear(width, width)
        self.base = nn.Linear(width, 1)
        self.scale = width**-0.5
        self.stock = nn.Linear(4, width, bias=False)
        self.forecast = oracle_forecast.Forecast(width) if forecast else None

    def board(self, table, events, tower, codes, embed, context):
        """Regroup public sets into each owner's hand, once per physical tile.

        The mover's sets already live alongside its discard pointers. The
        public river keeps the original claim link. No other seat gets actions.
        """
        n = len(events)
        roles, owner = events[..., 0], events[..., 5]
        meld = roles >= context.first_meld
        seq = events.new_zeros(n, 3, tc.HAND_CAPACITY, events.size(-1))
        seq[:, :, :PAD_HAND, 0] = (codes != 0).long()
        seq[:, :, :PAD_HAND, 1] = codes
        seq[:, :, :PAD_HAND, 5] = (codes != 0) * torch.arange(
            1, 4, device=codes.device
        )[None, :, None]
        # One pass per relative owner. A chakan's fourth member retains its
        # own timestamp and group, separate from the original claimed tile.
        for i in range(3):
            use = meld & (owner == i + 1)
            pos = (codes[:, i] != 0).sum(-1, keepdim=True) + use.long().cumsum(1) - 1
            seq[:, i].scatter_add_(
                1,
                pos.masked_fill(~use, 0)[..., None].expand_as(events),
                events.masked_fill(~use[..., None], 0),
            )
        valid = seq[..., 0] != 0
        padding = ~valid
        weights = -valid.sum(-1, keepdim=True).clamp_min(1).float().log()
        weights = weights.expand_as(valid).masked_fill(padding, -torch.inf)
        other = context.norm(embed(tower, seq.flatten(1, 2)))
        bias = table.bias.clone()
        bias[:, 5 : 5 + events.size(1)].masked_fill_(meld, -torch.inf)
        return tc.Table(
            torch.cat((table.memory, other), 1),
            torch.cat((bias, weights.flatten(1).to(bias.dtype)), 1),
        )

    def forward(self, b, choices, seats):
        # All recipients use the same function. Rotating the seat queries
        # just rotates the returns, without changing wind or turn semantics.
        kind = choices[..., 0]
        throw = (kind == 1) & (choices[..., 1] != 1)
        held = b.gather(1, choices[..., 2, None].expand(-1, -1, b.size(-1)))
        selected = torch.where(throw[..., None], held, b[:, -kind.size(1) :])
        scores = self.action(selected) @ self.recipient(seats).transpose(1, 2)
        q = self.base(seats).transpose(1, 2) + scores * self.scale
        return q.masked_fill((kind == 0)[..., None], 0)


@torch.no_grad()
def snapshot(logits, q, actions):
    if q.ndim != 3 or q.size(-1) != 4:
        raise ValueError("VRPO needs a Q vector per action")
    v = (logits.float().softmax(-1)[..., None] * q.float()).sum(1)
    chosen = q.gather(1, actions[:, None, None].expand(-1, 1, 4)).squeeze(1)
    return v, chosen.float()


@torch.no_grad()
def targets(tags, values, chosen, rewards, actor_lambda, critic_lambda):
    """VRPO, gamma=1. Stable time order within each whole match, before GAE cuts.

    rewards are in absolute seat order. Scan all seats' successive decisions,
    with forced transitions folded into the preceding decision. Two lambdas
    preserve WU's optional different actor and critic trace lengths.
    """
    key = tags // 4
    order = key.argsort(stable=True)
    match = key[order]
    seat = tags[order] % 4
    offsets = torch.arange(4, device=tags.device)
    to_abs = (offsets - seat[:, None]) % 4
    v = values.index_select(0, order).gather(1, to_abs)
    q = chosen.index_select(0, order).gather(1, to_abs)
    nxt = torch.roll(v, -1, 0)
    end = torch.cat((match[1:] != match[:-1], match.new_ones(1, dtype=torch.bool)))
    delta = rewards.index_select(0, order) + nxt.masked_fill(end[:, None], 0) - q
    # Parallel suffix scan on device. No padded [tables x longest game] or
    # CPU recurrence. Cross-match contributions are always masked out.
    trace = torch.cat((delta, delta), 1)
    factors = trace.new_tensor([actor_lambda] * 4 + [critic_lambda] * 4)
    k = 1
    while k < len(tags):
        valid = match[k:] == match[:-k]
        add = (trace[k:] * factors).masked_fill(~valid[:, None], 0)
        trace[:-k].add_(add)
        k *= 2
        factors = factors.square()
    back = (offsets + seat[:, None]) % 4
    adv = (q + trace[:, :4] - v).gather(1, seat[:, None])
    out = torch.cat((adv, (q + trace[:, 4:]).gather(1, back)), 1)
    return torch.empty_like(out).index_copy_(0, order, out)


PRACTICE_LR_FACTOR = 0.1


def practice_step(model, optimizer):
    return scheduled_step(model, optimizer, practice=True)


def _opponent_predictor(name):
    # Projections that consume detached predictions belong to the Actor.
    if name.startswith("opponents."):
        return not name.startswith(
            (
                "opponents.advice.",
                "opponents.calls.project.",
                "opponents.actor.",
                "opponents.value.",
            )
        )
    return name.startswith(
        (
            "public_state.",
            "public_inputs.",
            "public_encoder.",
            "public_in.",
            "public_out.",
            "player_forecast.discard.",
            "player_forecast.future.",
            "player_forecast.yaku.",
            "player_forecast.tsumo.",
            "opponent_scores.",
        )
    )


def scheduled_step(
    model, optimizer, *, critic_lr=None, predictor_lr=None, practice=False
):
    """Scale the actual Adam step, keeping the optimizer and saved group order.

    Scaling the loss alone largely cancels out in Adam. Build the split once
    per collection, after loading Adam on each DDP rank.
    """
    if (
        not practice
        and predictor_lr is None
        and (
            critic_lr is None
            or all(g["lr"] == critic_lr for g in optimizer.param_groups)
        )
    ):
        return optimizer.step
    critic, predictor = set(), set()
    for name, p in model.named_parameters():
        if name.startswith(("critic_", "critic.", "central.")):
            critic.add(p)
        elif predictor_lr is not None and _opponent_predictor(name):
            predictor.add(p)
    original = optimizer.param_groups
    groups = []
    for group in original:
        rate = group["lr"] if critic_lr is None else critic_lr
        if practice:
            rate *= PRACTICE_LR_FACTOR
        actor_params, critic_params, predictor_params = [], [], []
        for p in group["params"]:
            if p in critic:
                critic_params.append(p)
            elif p in predictor:
                predictor_params.append(p)
            else:
                actor_params.append(p)
        for params, lr in (
            (actor_params, group["lr"]),
            (critic_params, rate),
            (predictor_params, predictor_lr),
        ):
            if params:
                groups.append(dict(group, params=params, lr=lr))

    def step():
        optimizer.param_groups = groups
        try:
            optimizer.step()
        finally:
            optimizer.param_groups = original

    return step


REASONS = ("policy_gap", "other_up", "other_down")


@torch.no_grad()
def contrasts(logits, q, actions, v, chosen):
    """Three proposed comparisons per decision. No new synchronous host copy."""
    legal = logits.isfinite()
    own = q[..., 0].masked_fill(~legal, -torch.inf)
    best = own.argmax(1)
    fav = logits.argmax(1)
    score = (own.gather(1, best[:, None]) - own.gather(1, fav[:, None])).flatten()
    # When we sampled the Q favorite, compare against the policy favorite.
    alternative = torch.where(actions == best, fav, best)
    cols = [score, alternative]
    differences = chosen[:, 1:] - v[:, 1:]
    for sign in (1, -1):
        size, seat = (sign * differences).max(1)
        other = q.gather(2, (seat + 1)[:, None, None].expand(-1, q.size(1), 1)).squeeze(
            -1
        )
        invalid = ~legal | (
            torch.arange(q.size(1), device=q.device) == actions[:, None]
        )
        # Compare against the opposite extreme for the affected seat.
        alt = (sign * other).masked_fill(invalid, torch.inf).argmin(1)
        cols.extend((size.clamp_min(0), alt))
    return torch.stack(
        [
            (x * 1e6).clamp(0, 2e9).round().int() if i % 2 == 0 else x.int()
            for i, x in enumerate(cols)
        ],
        1,
    )
