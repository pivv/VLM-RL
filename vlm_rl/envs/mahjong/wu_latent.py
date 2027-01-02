"""Public hidden states for the latent and combined Actors."""

import torch
from torch import nn
from torch.nn import functional as F

from . import calculated_hand as calc
from . import placement, ron_prices, wu_interaction, wu_suits
from . import table_context as tc


class PublicInput(nn.Module):
    """Read the last update of each public token in the Actor's token order."""

    def __init__(self, width):
        super().__init__()
        self.history = nn.Linear(width, width, bias=False)
        self.seats = nn.Linear(width, width, bias=False)
        self.faces = nn.Linear(4 * width, width, bias=False)
        # Start with a small residual on the existing factual stream.
        for layer in (self.history, self.seats, self.faces):
            nn.init.xavier_uniform_(layer.weight, gain=0.1)

    def forward(self, latent, suits):
        history, seats, faces, back = latent

        def read(x):
            return F.layer_norm(x.detach(), (x.size(-1),))

        events = self.history(read(torch.cat((history[:, :1], history[:, 5:]), 1)))
        seats = self.seats(read(seats))
        # One key per face, with all four seats in observer-relative order.
        faces = self.faces(read(faces).transpose(1, 2).flatten(2))
        if suits is not None:
            faces = wu_suits.gather(faces, back.gather(1, suits.faces), 1)
        return torch.cat((events[:, :1], seats, events[:, 1:], faces), 1)


# The same layout is used for model construction, checkpoint and Adam migration.
DROPPED = tuple(
    name + "."
    for name in (
        "actor_interaction",
        "actor_wait",
        "actor_wait_position",
        "actor_scores",
        "actor_rank_risk",
        "actor_flush",
        "actor_outside",
        "actor_concealed",
        "actor_dora",
        "actor_yaku_families",
        "actor_routes",
        "actor_meld_visibility",
        "ron_hand",
        "self_visibility",
        "tile_beliefs",
        "actor_table.prediction",
        "actions.outcomes.pending",
        "player_forecast.project",
        "player_forecast.yaku_project",
        "opponents.advice",
        "opponents.calls.project",
    )
)


def columns(model, name, n):
    """Indices in the old interaction Actor, after rank migration."""
    if name == "actor_table.river":
        # Four adjacent faces, with validity and public safety for each.
        known = 8 if model.opponents.river_risk is not None else 0
        return list(range(tc.RIVER_CONTEXT + 2 + known))
    if name == "actor_table.faces":
        prices = ron_prices.FIELDS if model.ron_distribution else 0
        return [*range(tc.FACE_FACTS), *range(tc.FACE_FIELDS, n - prices)]
    return _COLUMNS[name](n)


_COLUMNS = {
    "actor_decoder.forecast.project": lambda n: [
        *range(calc.QUOTE_END),
        *range(calc.EXPOSURE.stop, calc.FACTS),
        *range(calc.INPUTS, calc.INPUTS + placement.WIDTH),
        *range(calc.INPUTS + placement.WIDTH + 3, n),
    ],
    "actor_decision": lambda n: [
        *range(6),
        *(6 + 5 * i + j for i in range(3) for j in range(3)),
    ],
    "actor_passage": lambda n: list(range(n - wu_interaction.RELEASE)),
    "actions.outcomes.routes": lambda n: list(range(n - 3)),
    "actions.outcomes.belief": lambda n: [0, 1, 2, *range(5, n)],
}


INPUTS = (*_COLUMNS, "actor_table.river", "actor_table.faces")


def trim(model, name, value):
    indices = columns(model, name.removesuffix(".weight"), value.size(1))
    return value[:, indices].contiguous()


def remove_probabilities(model):
    for prefix in DROPPED:
        parent, _, key = prefix[:-1].rpartition(".")
        setattr(model.get_submodule(parent), key, None)
    for name in INPUTS:
        layer = model.get_submodule(name)
        layer.weight = nn.Parameter(trim(model, name, layer.weight.detach()))
        layer.in_features = layer.weight.size(1)
    model.actor_decoder.forecast.facts_only = True


def install(model, width):
    """Attach latent projections, trimming probability inputs only in latent-only runs."""
    if model.latent_only:
        remove_probabilities(model)
    model.opponents.tiles.export_latents = True
    model.actor_latent = PublicInput(width)
