"""WD reads every action at matching positions in the actor and Q towers."""

import torch

from experiments import mahjong_lq, mahjong_ppo, mahjong_recipe
from experiments.mahjong_mixed import load
from vlm_rl.envs.mahjong.call_heads import INCOMING_ACTIONS
from vlm_rl.envs.mahjong.constants import PAD_HAND

from .test_action_critic import batch
from .test_riichi_kan import READY, added_kan, after_riichi, deal
from .test_t_inputs import policy


def capture(modules, tape):
    return [
        m.register_forward_hook(lambda _, args, out: tape.append(out)) for m in modules
    ]


def test_direct_riichi_has_no_extra_attention_and_reads_the_exact_discard_slot():
    p = policy("WD")
    x = p._inputs([deal(READY, [31]).observation])
    c = x[2][0]
    reach = (c[:, 1] == 1).nonzero().flatten()
    assert len(reach) > 1
    reads, outputs = [], []
    hooks = capture([p.discard, p.critic_features.q.discard], outputs)
    for decoder in (p.actor_decoder.decoder, p.critic_decoder):
        hooks.append(
            decoder.layers[-1].self_attn.register_forward_pre_hook(
                lambda _, args: reads.append(args[0].size(1))
            )
        )
    try:
        logits, _, q = p(x, action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert reads == [PAD_HAND, PAD_HAND]
    actor, critic = outputs
    for i in reach:
        slot = c[i, 2]
        (j,) = ((c[:, 2] == slot) & (c[:, 1] == -1)).nonzero().flatten()
        # Risk and open-hand bias projections are initialized at zero.
        pair = logits[0, [j, i]]
        torch.testing.assert_close(pair.logsumexp(0), actor[0, slot - 1, 0])
        torch.testing.assert_close(pair[1] - pair[0], actor[0, slot - 1, 1])
        torch.testing.assert_close(q[0, [j, i]], critic[0, slot - 1])
        grad = torch.autograd.grad(pair[1] - pair[0], actor, retain_graph=True)[0]
        assert grad.nonzero().tolist() == [[0, int(slot - 1), 1]]
    (logits[0, reach].sum() + q[0, reach].sum()).backward()
    for proj in (p.actions, p.critic_features.actions):
        assert proj.riichi_delta.weight.grad.norm() > 0
    for decoder in (p.actor_decoder.decoder, p.critic_decoder):
        assert decoder.declaration[1].weight.grad.norm() > 0


def test_responses_and_pass_use_identical_physical_votes_with_independent_q():
    p = policy("WD")
    obs = batch()[:-1] + [
        after_riichi(20).observation,
        after_riichi(27).observation,
        added_kan().observation,
    ]
    x = p._inputs(obs)
    outputs = []
    hooks = capture([p.response_decoder.output, p.critic_features.q.response], outputs)
    try:
        logits, v, q = p(x, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    assert q.shape == logits.shape and q.isfinite().all()
    assert (q[~logits.isfinite()] == 0).all()
    actor, critic = outputs
    assert actor.shape == critic.shape
    for i, o in enumerate(obs):
        for j, action in enumerate(o.choices[1:], 1):
            if not logits[i, j].isfinite():
                continue
            da = torch.autograd.grad(
                logits[i, j] - logits[i, 0], actor, retain_graph=True
            )[0]
            dq = torch.autograd.grad(q[i, j] - q[i, 0], critic, retain_graph=True)[0]
            assert da.abs().sum() > 0
            torch.testing.assert_close(da, dq)
            if action.kind == "yao9":
                assert dq[i].abs().sum(-1).nonzero().flatten().tolist() == [0]
            if action.kind == "ron":
                assert dq[i, len(o.hand) + 1, INCOMING_ACTIONS.index("ron")] == 1
    with torch.no_grad():
        p.critic_features.q.response.bias[INCOMING_ACTIONS.index("pass")] += 0.75
        new_logits, new_v, new_q = p(x, action_values=True)
        torch.testing.assert_close(logits, new_logits)
        torch.testing.assert_close(v, new_v)
        torch.testing.assert_close(new_q - q, 0.75 * (x[2][..., 0] == 2).float())


def test_q_updates_only_critic_and_does_not_read_the_value_summary():
    p = policy("WD")
    x = p._inputs(batch())
    logits, v, q = p(x, action_values=True)
    q.square().sum().backward()
    assert all(
        k.startswith("critic")
        for k, param in p.named_parameters()
        if param.grad is not None
    )
    assert p.critic_forecast.read.in_proj_weight.grad is None
    for m in (
        p.critic_features.q.discard,
        p.critic_features.q.response,
        p.critic_features.q.risk,
        p.critic_features.q.readout,
        p.critic_features.q.open_bias,
        p.critic_decoder.declaration[1],
    ):
        assert m.weight.grad.norm() > 0
    p.zero_grad(set_to_none=True)
    (-logits.log_softmax(-1)[:, 0].mean()).backward()
    assert all(
        not k.startswith("critic")
        for k, param in p.named_parameters()
        if param.grad is not None
    )
    with torch.no_grad():
        torch.testing.assert_close(logits, p(x, actor_only=True)[0])
        torch.testing.assert_close(v, p(x)[1])
        p.critic_forecast.read.out_proj.bias[0] += 1
        torch.testing.assert_close(q, p(x, action_values=True)[-1])


def test_wd_seed_schedule_and_checkpoint_are_distinct_from_wc(tmp_path):
    def config(name):
        cmd = mahjong_recipe.command(
            "public_players_forecast_critic", "train", experiment=name
        )
        return mahjong_ppo.training_config(mahjong_ppo.parse_args(cmd[4:])[1])

    wc, wd = config("WC"), config("WD")
    assert wc["out"] != wd["out"]
    assert wc | {"tile_heads": True, "out": wd["out"]} == wd
    assert not mahjong_ppo.compatible_resume(wc, wd, completed=72)
    assert mahjong_lq.plan("WD")["targets"]["WD"] == 388
    assert mahjong_lq.matches_at(388, "WD") == 1024
    p = policy("WD")
    old = policy("WC").state_dict()
    for k, v in p.state_dict().items():
        if k in old:
            torch.testing.assert_close(v, old[k], atol=0, rtol=0)
    path = tmp_path / "wd.pt"
    torch.save({"config": wd, "policy": p.state_dict()}, path)
    restored = load(path)
    with torch.no_grad():
        x = p._inputs(batch())
        torch.testing.assert_close(
            p(x, action_values=True), restored(x, action_values=True)
        )


def test_we_and_wf_share_initialization_and_only_remove_direct_biases():
    from experiments.mahjong_forecast_probe import ablate

    we, wf = policy("WE"), policy("WF")
    a, b = we.state_dict(), wf.state_dict()
    removed = {
        "opponents.actor.weight",
        "opponents.value.weight",
        "open_hand.bias.weight",
        "critic_features.q.risk.weight",
        "critic_features.q.open_bias.weight",
    }
    assert a.keys() - b.keys() == removed
    for key, value in b.items():
        torch.testing.assert_close(a[key], value, atol=0, rtol=0)
    x = we._inputs(batch())
    with torch.inference_mode():
        expected = wf(x, action_values=True)
        torch.testing.assert_close(we(x, action_values=True), expected)
        for key in removed:
            a[key].fill_(0.5)
        actual = we(x, action_values=True)
        assert all(
            not torch.allclose(u, v) for u, v in zip(actual, expected, strict=True)
        )
        with ablate(we, "direct_biases", x):
            torch.testing.assert_close(we(x, action_values=True), expected)
        with ablate(wf, "direct_biases", x):
            torch.testing.assert_close(wf(x, action_values=True), expected)


def test_pooled_value_and_forecast_order():
    for name in ("WE", "WF"):
        p = policy(name)
        assert p.critic_forecast.read is None
        assert p.critic_forecast.norm is None
        x = p._inputs(batch())
        events, tiles, pooled = [], [], []
        hooks = capture([p.critic_decoder.layers[-1]], tiles)
        hooks.append(
            p.critic.register_forward_pre_hook(
                lambda _, args, log=pooled: log.append(args[0])
            )
        )
        for tower, start, decoder, injection in (
            ("actor", p.encoder, p.actor_decoder.decoder, p.actor_decoder.forecast),
            ("critic", p.critic_encoder, p.critic_decoder, p.critic_forecast.prospects),
        ):
            assert len(decoder.layers) == 3
            for label, module in (
                ("hand", start),
                ("table", decoder.layers[0].multihead_attn),
                ("forecast", injection),
                ("self1", decoder.layers[1]),
                ("self2", decoder.layers[2]),
            ):
                hooks.append(
                    module.register_forward_hook(
                        lambda _, args, out, key=(tower, label), log=events: log.append(
                            key
                        )
                    )
                )
        try:
            _, v = p(x)
        finally:
            for hook in hooks:
                hook.remove()
        assert events == [
            (tower, label)
            for tower in ("actor", "critic")
            for label in ("hand", "table", "forecast", "self1", "self2")
        ]
        valid = (x[1][:, :PAD_HAND, 0] != 0).unsqueeze(-1)
        mean = (tiles[0] * valid).sum(1) / valid.sum(1)
        torch.testing.assert_close(pooled[0], p.critic_decoder.norm(mean))
        v.sum().backward()
        assert p.critic_forecast.prospects.weight.grad.norm() > 0
        assert p.critic_table.prediction.weight.grad.norm() > 0
        assert p.actor_decoder.forecast.predict[-1].weight.grad is None
        assert p.encoder.layers[0].self_attn.in_proj_weight.grad is None


def test_we_wf_hand_forecast_is_a_supervised_head_on_actor_features():
    # The hand predictor sees the intermediate actor representation. A
    # detached prediction doesn't detach the input to its supervised loss.
    for name in ("WE", "WF"):
        p = policy(name)
        x = p._inputs(batch())
        logits, _, prediction = p(x, forecast_predictions=True)
        assert not prediction.features.requires_grad
        assert not prediction.placement_features.requires_grad
        early = p.encoder.layers[0].self_attn.in_proj_weight
        late = p.actor_decoder.decoder.layers[-1].self_attn.in_proj_weight
        predictor = p.actor_decoder.forecast.predict[-1].weight
        actor_grad = torch.autograd.grad(
            logits.log_softmax(-1)[:, 0].sum(),
            (early, late, predictor),
            retain_graph=True,
            allow_unused=True,
        )
        assert actor_grad[0].norm() > 0 and actor_grad[1].norm() > 0
        assert actor_grad[2] is None
        # Trace one active discard's win loss. No outcome enters the inputs.
        row, choice = prediction.active.nonzero()[0]
        loss = torch.nn.functional.softplus(-prediction.logits[row, choice, 0])
        loss.backward()
        assert early.grad.norm() > 0 and predictor.grad.norm() > 0
        assert late.grad is None
        assert p.critic_encoder.layers[0].self_attn.in_proj_weight.grad is None
