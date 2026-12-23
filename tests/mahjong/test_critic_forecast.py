from copy import deepcopy

import pytest
import torch

from vlm_rl.envs.mahjong import hand_forecast as hf

from .test_hand_forecast import model, views
from .test_recipe import config


def test_value_variant_keeps_reference_initialization_and_actor_only_path():
    baseline = model()
    p = model("forecast_critic")
    x = p._inputs(views())
    for key, tensor in baseline.state_dict().items():
        torch.testing.assert_close(p.state_dict()[key], tensor, atol=0, rtol=0)
    torch.testing.assert_close(p(x), baseline(x))
    with pytest.raises(ValueError, match="strategy slots"):
        model("forecast_critic", strategy_slots=4)
    first, second = [
        config("public_players_" + name) for name in ("forecast", "forecast_critic")
    ]
    assert all(first[k] == second[k] for k in first if k not in ("architecture", "out"))
    with torch.no_grad():
        head = p.critic_forecast
        for layer in (head.read.out_proj, head.players, head.risk):
            layer.weight.normal_()
    logits, v = p(x)
    assert not torch.allclose(v, baseline(x)[1])
    torch.testing.assert_close(logits, baseline(x)[0])
    with torch.no_grad():
        p.critic_forecast.register_forward_pre_hook(
            lambda *_: pytest.fail("critic during inference")
        )
        actor, _ = p(x, actor_only=True)
    torch.testing.assert_close(logits, actor)


def test_value_uses_both_forecasts_without_backpropagating_to_actor_or_heads():
    p = model("forecast_critic")
    x = p._inputs(views())
    head = p.critic_forecast
    with torch.no_grad():
        head.read.out_proj.weight.copy_(torch.eye(16))
    _, v = p(x)
    v.sum().backward()
    for layer in (head.players, head.risk, head.prospects, head.read.out_proj):
        assert layer.weight.grad.abs().sum() > 0
    for name, param in p.named_parameters():
        if not name.startswith(("critic", "opponents.value")):
            assert param.grad is None, name
    # Each direct prediction path affects V after its own weights are nonzero.
    with torch.no_grad():
        for layer in (head.players, head.risk, head.prospects):
            alt = deepcopy(p)
            layer.weight.add_(0.03 * layer.weight.grad.sign())
            assert not torch.allclose(alt(x)[1], p(x)[1])


def test_critic_reads_the_legal_set_and_ignores_padding_and_order():
    p = model("forecast_critic")
    x = p._inputs(views())
    head = p.critic_forecast
    choices = x[2]
    with torch.no_grad():
        head.read.out_proj.weight.copy_(torch.eye(16))
        _, _, prediction = p(x, forecast_predictions=True)
    scale = p.actor_decoder.forecast.scale
    encoded = torch.randn((len(choices), 24, 16))
    features = prediction.features.clone().requires_grad_()
    v = head(encoded, choices, features, scale)
    order = torch.arange(choices.size(1) - 1, -1, -1)
    torch.testing.assert_close(
        v, head(encoded, choices[:, order], features[:, order], scale)
    )
    edited = features.detach().clone()
    edited[choices[..., 0] == 0] = 999
    torch.testing.assert_close(v, head(encoded, choices, edited, scale))
    edited[0, 0, hf.WIN] += 0.5
    assert not torch.allclose(v[0], head(encoded, choices, edited, scale)[0])
    v.sum().backward()
    assert features.grad is None
    # A single sample and a batch with more padding give the same value.
    torch.testing.assert_close(
        p(x)[1][1], p(p._inputs(views()[1:2]))[1][0], atol=1e-6, rtol=1e-5
    )


def test_pass_and_each_call_have_prospects_but_abort_is_resolved():
    from experiments.mahjong_yao9 import opening
    from play.mahjong.table import Table

    from .test_open_yaku import pon_offer
    from .test_riichi_kan import added_kan, after_riichi

    chi = Table((), 0)
    chi.play(5)
    kan = Table((), 0)
    kan.play(8)
    kan.play(0)
    tables = [
        chi,
        pon_offer(31),
        kan,
        after_riichi(27),
        added_kan(),
        opening(21100, 13),
    ]
    assert [t.choices[1].kind for t in tables] == [
        "chi",
        "pon",
        "daiminkan",
        "ankan",
        "chakan",
        "yao9",
    ]
    p = model("forecast_critic")
    with torch.no_grad():
        x = p._inputs([t.observation for t in tables])
        _, _, prediction = p(x, forecast_predictions=True)
    assert prediction.active[:, 0].all()
    assert prediction.active[:-1, 1].all()
    assert not prediction.active[-1, 1]
    assert not prediction.features[-1, 1].any()
    for i in (hf.HAN, hf.POINTS):
        assert (prediction.features[..., i][prediction.active] > 0).all()
