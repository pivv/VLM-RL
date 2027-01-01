"""One public read of the four seats. No hand, action list or outcome as input."""

import torch
from torch import nn
from torch.nn import functional as F

from . import table_context as tc

# Public commitments. A silent tenpai, push and fold do not announce themselves.
SCENES = ("quiet", "reach", "chi", "pon", "open")
SEAT = 5  # next closed state (3), tsumo, conditional payment
PAIR = 10  # stance (5), switch, direct hit, payment, reversal, call
FIELDS = SEAT + 3 * PAIR
FACES = 34
TARGETS = 24  # closed, draw, price, three physical releases, three directed labels x6
ACTOR = 1 + len(SCENES) * FIELDS  # calculated next draw, then public readings
RELEASE = 4 * len(SCENES)


class Interaction(nn.Module):
    """Four queries read public seat summaries, all faces, table and visible history."""

    def __init__(self, width):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        for out in (self.layer.self_attn.out_proj, self.layer.linear2):
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
        self.seat = nn.Linear(width, len(SCENES) * SEAT)
        self.direction = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, len(SCENES) * PAIR)
        )
        # For each face, keep river, post-reach passage and temporary safety
        # separate for all three potential recipients, in source-relative order.
        self.release = nn.Sequential(
            nn.Linear(width + 12, width), nn.GELU(), nn.Linear(width, len(SCENES))
        )
        with torch.no_grad():
            self.seat.bias.view(-1, SEAT)[:, 1:4] = -3
            self.direction[-1].bias.view(-1, PAIR)[:, [6, 9]] = -3
            self.release[-1].bias.fill_(-3)
        target = (torch.arange(4)[:, None] + torch.arange(1, 4)) % 4
        self.register_buffer("target", target, persistent=False)

    def forward(self, summaries, faces, history, padding, passage, reached):
        batch = summaries.size(0)
        tokens = torch.cat((summaries, faces.flatten(1, 2), history), 1)
        mask = F.pad(padding, (4 + 4 * FACES, 0))
        seats = tc.read_prefix(self.layer, tokens, mask, 4)
        sources = seats[:, :, None].expand(-1, -1, 3, -1)
        pairs = torch.cat((sources, seats[:, self.target]), -1)
        pair = self.direction(pairs).view(batch, 4, 3, len(SCENES), PAIR)
        local = self.seat(seats).view(batch, 4, len(SCENES), SEAT)
        safety = torch.cat(
            (
                passage[..., :3].to(faces.dtype),
                reached[..., None, None].expand(-1, -1, FACES, 1).to(faces.dtype),
            ),
            -1,
        )
        flags = safety[:, self.target].transpose(2, 3).flatten(3)
        release = self.release(torch.cat((faces + seats[:, :, None], flags), -1))
        predictions = torch.cat(
            (local, pair.transpose(2, 3).flatten(3), release.transpose(2, 3)), -1
        )
        return seats, predictions


def probabilities(logits):
    """Return per-seat probabilities and scaled price estimates. Never pass latents."""
    z = logits.detach().float()
    pair = z[..., SEAT:FIELDS].unflatten(-1, (3, PAIR))
    direction = torch.cat(
        (
            pair[..., :5].softmax(-1),
            pair[..., 5:7].sigmoid(),
            F.softplus(pair[..., 7:8]),
            pair[..., 8:].sigmoid(),
        ),
        -1,
    )
    fields = torch.cat(
        (
            z[..., :3].softmax(-1),
            z[..., 3:4].sigmoid(),
            F.softplus(z[..., 4:5]),
            direction.flatten(-2),
        ),
        -1,
    )
    return fields, z[..., FIELDS:].sigmoid()


def _directions(logits):
    """Our row points to 1/2/3. Their rows point back at offsets 3/2/1."""
    pairs = logits[:, :, :2, SEAT:FIELDS].unflatten(-1, (3, PAIR))
    outbound = pairs[:, 0].transpose(1, 2)
    inbound = torch.stack([pairs[:, j, :, 3 - j] for j in range(1, 4)], 1)
    return outbound, inbound


def arena_responses(logits):
    """Self → each rival deal-in and rival → self ron and switch, quiet/reach."""
    outbound, inbound = _directions(logits)
    return (
        torch.stack((outbound[..., 6], inbound[..., 6], inbound[..., 5]), -1)
        .float()
        .sigmoid()
    )


def riichi_audit(logits, reached):
    """Read the quiet and reach scenarios in the existing audit column order."""
    outbound, inbound = _directions(logits.float())
    stance = torch.where(
        reached[..., None, None],
        inbound.new_tensor([0, 1, 0, 0, 0]),
        inbound[..., :5].softmax(-1),
    )
    outcomes = torch.cat(
        (
            outbound[..., 6:7].sigmoid(),
            inbound[..., 6:7].sigmoid(),
            F.softplus(outbound[..., 7:8]) * 8000,
            stance,
            inbound[..., 8:9].sigmoid(),
            outbound[..., 8:9].sigmoid(),
        ),
        -1,
    )
    draws = logits[:, :, :2, 3].float().sigmoid()
    switches = inbound[..., 5].sigmoid().masked_fill(reached[..., None], 0)
    return outcomes, draws[:, 0], draws[:, 1:], switches


def scenes(choices):
    kind, flag = choices[..., 0], choices[..., 1]
    return torch.where(
        (kind >= 3) & (kind <= 5), kind - 1, ((kind == 1) & (flag == 1)).long()
    ).long()


def placement(fields, choices):
    # For each action use one shared public scenario, including our own seat.
    bank = fields.transpose(1, 2).flatten(2)
    return bank.gather(1, scenes(choices)[..., None].expand(-1, -1, bank.size(-1)))


def observed(logits, linked):
    from . import wu_link

    # The interaction block also ends older Tenhou rows without rival ranks.
    data = linked[:, -wu_link.INTERACTION_WIDTH :]
    mode = data[:, 0].long()
    z = logits[
        torch.arange(len(mode), device=mode.device), :, mode.clamp_min(0)
    ].float()
    y = data[:, 1:].view(-1, 4, TARGETS).masked_fill(mode[:, None, None] < 0, -1)
    pair = z[..., SEAT:FIELDS].reshape(-1, 4, 3, PAIR)
    rel = y[..., 3:6]
    released = (rel[..., None] == torch.arange(FACES, device=y.device)).any(2)
    released = released.short().masked_fill(rel[..., :1] < 0, -1)
    return z, y, pair, y[..., 6:].reshape(-1, 4, 3, 6), released


def losses(logits, linked, weights=None):
    z, y, p, t, released = observed(logits, linked)
    parts = {}

    def add(name, cost, target):
        mask = (target >= 0).flatten(1).float()
        if weights is not None:
            mask = mask * torch.as_tensor(weights, device=mask.device)[:, None]
        mass = mask.sum()
        parts["interaction_" + name] = (
            0.1 * (cost.flatten(1) * mask).sum() / mass.clamp_min(1e-8)
        )

    def category(name, score, target):
        cost = F.cross_entropy(
            score.flatten(0, -2), target.flatten().long().clamp_min(0), reduction="none"
        )
        add(name, cost.view_as(target), target)

    def binary(name, score, target):
        add(
            name,
            F.binary_cross_entropy_with_logits(
                score, target.clamp_min(0).float(), reduction="none"
            ),
            target,
        )

    category("declaration", z[..., :3], y[..., 0])
    category("stance", p[..., :5], t[..., 0])
    binary("draw", z[..., 3], y[..., 1])
    binary("release", z[..., FIELDS:], released)
    binary("switch", p[..., 5], t[..., 1])
    binary("hit", p[..., 6], t[..., 2])
    binary("reversal", p[..., 8], t[..., 4])
    binary("call", p[..., 9], t[..., 5])
    add("draw_value", (F.softplus(z[..., 4]) - y[..., 2] / 80).square(), y[..., 2])
    add("payment", (F.softplus(p[..., 7]) - t[..., 3] / 80).square(), t[..., 3])
    return parts
