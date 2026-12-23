from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from experiments.dalmuti import attention_policy
from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_token_probe import (
    GROUPS,
    FixedActor,
    decode,
    mask_group,
    mean_features,
    readout,
    score_stats,
)


@pytest.mark.parametrize("name", ["ste", "sample", "split"])
@torch.inference_mode()
def test_probe_reproduces_policy_and_fixed_head_depends_only_on_legal_tree(name):
    torch.manual_seed(122)
    model = attention_policy(
        {"architecture": "dual", "context": name, "width": 16, "layers": 1}
    ).eval()
    observations = list(openings(9, 410))
    x = model._inputs(observations)
    features, weights = readout(model, x)
    fixed = FixedActor(model, mean_features(model, observations))
    p = decode(fixed.head, x, features, weights)
    torch.testing.assert_close(p, model(x)[0].softmax(-1))
    expected = (model.conditional.heads(features) * weights).sum(0).mean(0)
    torch.testing.assert_close(model.conditional.heads(fixed.features)[0], expected)

    # Force the same action tree at different observations.
    obs = [replace(o, choices=observations[0].choices) for o in observations]
    batch = fixed._inputs(obs)
    constant = fixed(batch)[0]
    torch.testing.assert_close(constant, constant[:1].expand_as(constant))
    assert not torch.allclose(model(batch)[0], constant, atol=1e-7, rtol=1e-7)
    assert p.masked_select(x.ids.lt(0)).count_nonzero() == 0


@pytest.mark.parametrize("name", ["ste", "sample"])
@torch.inference_mode()
def test_mask_excludes_keys_at_all_layers_and_gate(name):
    torch.manual_seed(18)
    model = attention_policy(
        {"architecture": "dual", "context": name, "width": 16, "layers": 1}
    ).eval()
    x = model._inputs(list(openings(8, 401)))
    tokens, pad = model.state_tokens(x)
    head = deepcopy(model)
    head.actor = torch.nn.Identity()
    for key, group in GROUPS.items():
        hidden, mask = mask_group(tokens, pad, key)
        assert mask[:, group].all() and not mask.all(1).any()
        before = readout(model, x, hidden, mask)
        altered = tokens.clone()
        altered[:, group] = torch.randn_like(altered[:, group]) * 20
        after = readout(model, x, altered, mask)
        torch.testing.assert_close(before, after)
        p = decode(head, x, *before)
        torch.testing.assert_close(p.sum(1), torch.ones(len(tokens)))
        assert p.masked_select(x.ids.lt(0)).count_nonzero() == 0


def test_common_logit_offset_does_not_count_as_relative_preference():
    logits = torch.arange(32).float()[None] + torch.arange(3).float()[:, None]
    for stats in score_stats(logits).values():
        assert max(stats["std"]) > 0
        assert max(stats["centered_std"]) == 0
