"""One contextual token per distinct lead set, including currently blocked sets."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from vlm_rl.envs.dalmuti import JESTER, plays
from vlm_rl.group_attention import GroupReadout


class GroupBatch(NamedTuple):
    features: torch.Tensor  # [B,G,4] anchor, size, joker count, playable now
    members: torch.Tensor  # [B,G,H] physical-card weights, sum to the set size
    indices: torch.Tensor  # [B,A] 1-based index, 0 for non-plays and padding


@lru_cache(maxsize=4096)
def _sets(hand):
    """Only hand-dependent data is cached. Equal cards are exchangeable."""
    groups = plays(hand, ())
    features = []
    weights = []
    for action in groups:
        cards = action.cards
        features.append((cards[0], len(cards), cards.count(JESTER)))
        # Two out of five identical cards use 2/5 of each, never an arbitrary pair.
        share = {r: cards.count(r) / hand.count(r) for r in set(cards)}
        weights.append([share.get(r, 0.0) for r in hand])
    return (
        {a: i for i, a in enumerate(groups, 1)},
        np.asarray(features, dtype=np.int64),
        np.asarray(weights, dtype=np.float32),
    )


def group_batch(observations, lengths, device):
    """The environment's current choices, including their order, remain authoritative."""
    data = [_sets(o.hand) for o in observations]
    shape = (len(data), max(len(index) for index, _, _ in data))
    features = np.zeros((*shape, 4), dtype=np.int64)
    members = np.zeros((*shape, lengths[2]), dtype=np.float32)
    indices = np.zeros((len(data), lengths[-1]), dtype=np.int64)
    for i, (obs, (index, fields, weights)) in enumerate(
        zip(observations, data, strict=True)
    ):
        features[i, : len(index), :3] = fields
        members[i, : len(index), : len(obs.hand)] = weights
        for j, action in enumerate(obs.choices):
            if action.kind == "play":
                group = index[action]
                indices[i, j] = group
                features[i, group - 1, 3] = 1
    return GroupBatch(
        *(torch.from_numpy(a).to(device) for a in (features, members, indices))
    )


class GroupAttention(nn.Module):
    """Read the cards in each set, then relate alternative sets by self-attention."""

    def __init__(self, width):
        super().__init__()
        self.size = nn.Embedding(15, width, padding_idx=0)  # up to twelve + two jokers
        self.wild = nn.Embedding(3, width)
        self.legal = nn.Embedding(2, width)
        self.core = GroupReadout(width)
        self.register_load_state_dict_pre_hook(_load_first_run)

    def forward(self, state, hand, rank_embedding, groups):
        anchor, size, wild, playable = groups.features.unbind(-1)
        queries = (
            rank_embedding(anchor)
            + self.size(size)
            + self.wild(wild)
            + self.legal(playable)
        )
        return self.core(state, hand, queries, groups.members, groups.indices)


def _load_first_run(module, state, prefix, *args):
    """The first scratch league used flat names before extracting GroupReadout."""
    if prefix + "cards.in_proj_weight" not in state:
        return
    for name in module.core.state_dict():
        old = name.replace("read.", "cards.").replace("member_sum.", "card_sum.")
        state[prefix + "core." + name] = state.pop(prefix + old)
