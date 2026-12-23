import pytest
import torch

from experiments.dalmuti import attention_policy
from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_actor_layers import (
    centered_components,
    decode,
    head_stats,
    layers,
    variation,
)
from experiments.dalmuti_token_probe import readout


@torch.inference_mode()
@pytest.mark.parametrize("context", ["ste", "sample"])
def test_actor_diagnostic_matches_pre_mask_scores_and_fixed_route(context):
    torch.manual_seed(92)
    policy = attention_policy(
        {"architecture": "dual", "context": context, "width": 16, "layers": 2}
    ).eval()
    x = policy._inputs(list(openings(8, 564)))
    h, weights = readout(policy, x)
    rng = torch.get_rng_state()
    stats = layers(policy, x)
    torch.testing.assert_close(stats["gelu"], (h * weights).sum(0))
    torch.testing.assert_close(
        stats["logits"], (policy.conditional.heads(h) * weights).sum(0)
    )
    fixed = layers(policy, x, slot=1)
    t = policy.towers
    tokens, pad = policy.state_tokens(x)
    state = t.first(tokens, src_key_padding_mask=pad)
    actor = t.actor_state(state, pad, t.route(state, pad)[3][:, 1:2])
    torch.testing.assert_close(fixed["block_2"], actor)
    torch.testing.assert_close(fixed["critic"], stats["critic"])
    assert torch.equal(rng, torch.get_rng_state())


def test_offsets_have_no_effect_and_constant_features_have_zero_variation():
    head = torch.nn.Linear(32, 32)
    with torch.no_grad():
        head.weight.copy_(torch.eye(32))
    assert head_stats(head)["leading_fraction"] == pytest.approx(1 / 28)
    offsets = torch.arange(4).repeat_interleave(torch.tensor([2, 13, 14, 3])).float()
    assert centered_components(offsets).abs().max() == 0
    assert variation(torch.ones(80, 32))["relative_sd"] == 0
    assert variation(torch.ones(80, 32))["effective_rank"] == 0


def test_decodability_is_distinct_from_feature_scale():
    train = torch.arange(40, dtype=torch.float64).view(-1, 1)
    x = train[::2] + 0.5
    scores = decode(
        1 + 1e-6 * train, 1 + 1e-6 * x, train.expand(-1, 3), x.expand(-1, 3)
    )
    assert min(scores.values()) > 0.99
    assert variation(1 + 1e-6 * x)["relative_sd"] < 0.0001
