"""W and W0 differ only in the auxiliary loss. Both still use V for PPO."""

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo, mahjong_recipe
from vlm_rl.rollout import PolicyStep, Rollout

from .test_call_heads import offered_views
from .test_grouped_responses import nine
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


def batch():
    return [*offered_views(), nine(), deal(READY, [31]).observation]


def test_one_schema_separate_projection_parameters_and_masked_outputs():
    p = policy("W")
    data = p._inputs(batch())
    seen = []

    def record(_m, args, kwargs):
        # Feature activations and trainable embeddings differ. The source tables
        # and all rule-derived fields have exactly the same storage.
        seen.append(
            [args[i] for i in (1, 2, 3, 6)]
            + [kwargs[k] for k in ("visibility", "unseen", "riichi_delta")]
        )

    hooks = [
        m.register_forward_pre_hook(record, with_kwargs=True)
        for m in (p.actions, p.critic_features.actions)
    ]
    try:
        logits, v, q, hist = p(data, action_values=True, value_logits=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(seen) == 2
    for a, b in zip(*seen, strict=True):
        assert a is b
    assert p.critic_inputs.face.weight.data_ptr() != p.face.weight.data_ptr()
    assert (
        p.critic_features.actions.outcomes.project.weight.data_ptr()
        != p.actions.outcomes.project.weight.data_ptr()
    )
    assert q.shape == logits.shape and torch.isfinite(q).all()
    assert (q[~torch.isfinite(logits)] == 0).all()
    assert torch.unique(q[2, :4]).numel() == 4
    torch.testing.assert_close(p(data, actor_only=True)[0], logits)
    torch.testing.assert_close(p(data)[1], v)
    assert hist.shape == (len(q), 193)
    assert torch.isfinite(v).all()
    with pytest.raises(ValueError, match="aligned critic"):
        p(data, actor_only=True, action_values=True)


def test_q_gradients_stop_at_actor_and_prediction_boundaries():
    p = policy("W")
    data = p._inputs(batch())
    logits, v, q = p(data, action_values=True)
    before = logits.detach().clone()
    q.square().sum().backward()
    grads = {n for n, w in p.named_parameters() if w.grad is not None}
    assert all(n.startswith("critic") for n in grads)
    for w in (
        p.critic_features.q[-1].weight,
        p.critic_encoder.layers[0].self_attn.in_proj_weight,
        p.critic_inputs.flag.weight,
        p.critic_inputs.state.weight,
        p.critic_features.actions.outcomes.project.weight,
        p.critic_forecast.prospects.weight,
        p.critic_forecast.rank_project.weight,
        p.critic_forecast.risk.weight,
    ):
        assert w.grad is not None and w.grad.norm() > 0
    assert p.critic.linear.weight.grad is None
    with torch.no_grad():
        p.critic_features.q[-1].bias.add_(10)
        after, value, changed = p(data, action_values=True)
        torch.testing.assert_close(before, after)
        torch.testing.assert_close(value, v)
        assert not torch.allclose(changed, q)
    p.zero_grad(set_to_none=True)
    p(data)[0].log_softmax(-1)[:, 0].sum().backward()
    assert not any(
        w.grad is not None for n, w in p.named_parameters() if n.startswith("critic")
    )


def test_gap_supervision_uses_the_two_tested_arms_and_raw_point_scale():
    q = torch.tensor(
        [[0.9, 0.2, 0.7], [0.3, 0.4, 0.8], [0.7, 0.8, 0.9]], requires_grad=True
    )
    # The sampled move can be action 0. This drill only tested 1 and 2.
    pairs = [cf.Comparison(1, 2, 15000), cf.Comparison(0, 1, 0), None]
    loss = cf.q_gap_sum(q, pairs, scale=50000)
    assert loss.item() == pytest.approx(0.2**2 + 0.1**2)
    loss.backward()
    torch.testing.assert_close(
        q.grad, torch.tensor([[0.0, -0.4, 0.4], [-0.2, 0.2, 0], [0, 0, 0]])
    )
    assert cf.q_gap_sum(q, [None] * 3, scale=50000).item() == 0


def test_ppo_preserves_old_policy_and_targets_with_or_without_q():
    p = policy("W")
    control = policy("W0")
    torch.testing.assert_close(p.state_dict(), control.state_dict())

    def config(name):
        cmd = mahjong_recipe.command(
            "public_players_forecast_critic", "train", experiment=name
        )
        d = mahjong_ppo.training_config(mahjong_ppo.parse_args(cmd[4:])[1])
        return {k: v for k, v in d.items() if k not in ("out", "q_weight")}

    assert config("W") == config("W0")
    obs = [p.encode(o) for o in batch()]
    with torch.no_grad():
        logits, v = p(p._inputs(obs))
    paths = [
        Rollout((PolicyStep(o, 0, 0.2, float(lp), float(val)),), 0.0, True, False)
        for o, lp, val in zip(obs, logits.log_softmax(-1)[:, 0], v, strict=True)
    ]
    supervision = {("branch", id(obs[2])): cf.Comparison(1, 2, 8000)}
    results = []
    for model, weight in ((p, mahjong_recipe.Q_WEIGHT), (control, 0.0)):
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        torch.manual_seed(19)
        metrics = mahjong_ppo.minibatch_update(
            model,
            opt,
            paths,
            1,
            64,
            0.8,
            supervision=supervision,
            value_lambda=0.95,
            branch_weight=0.1,
            q_weight=weight,
        )
        results.append(metrics)
    for key in ("actor", "critic", "branch_loss", "entropy", "approx_kl"):
        assert results[0][key] == pytest.approx(results[1][key])
    assert results[0]["q_loss"] > 0 and results[0]["q_gap_loss"] > 0
    assert "q_loss" not in results[1]
    assert control.critic_features.q[-1].weight.grad is None
    assert p.critic_features.q[-1].weight.grad.norm() > 0
