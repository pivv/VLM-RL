"""WC: hand queries, public observer isolation and prediction dependence."""

import torch

from experiments.mahjong_forecast_probe import ablate
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.table_context import group_bias, summarize

from .test_action_critic import batch
from .test_riichi_kan import deal
from .test_t_inputs import policy


def test_padding_and_group_priors():
    roles = torch.tensor([[2, 3, 4, 3, 5, 6, 0]])
    weights = group_bias(roles, 3, 5, torch.float32).softmax(-1)[0]
    for start, end in [(0, 1), (1, 5), (5, 6), (6, 9), (9, 11)]:
        torch.testing.assert_close(weights[start:end].sum(), torch.tensor(0.2))
    assert weights[-1] == 0
    rows = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert summarize(rows, torch.tensor([[False, False, True]]))[0, 0].item() == 2


def test_only_hand_slots_read_facts_and_predictions_once_per_tower():
    p = policy("WC")
    x = p._inputs(batch())
    calls, hands, tables = [], [], []

    def hook(_, args):
        calls.append((args[0].size(1), args[1].size(1)))

    decoders = p.actor_decoder.decoder, p.critic_decoder
    hooks = []
    for layer in (p.encoder, p.critic_encoder):
        hooks.append(
            layer.register_forward_pre_hook(
                lambda _, args: hands.append(args[0].size(1))
            )
        )
    for decoder in decoders:
        assert len(decoder.layers) == 3
        for layer in decoder.layers:
            hooks.append(
                layer.self_attn.register_forward_pre_hook(
                    lambda _, args: hands.append(args[0].size(1))
                )
            )
            if hasattr(layer, "multihead_attn"):
                hooks.append(layer.multihead_attn.register_forward_pre_hook(hook))
    for table in [p.actor_table, p.critic_table]:
        hooks.append(
            table.register_forward_hook(lambda _, args, out: tables.append(out))
        )
    try:
        logits, v, q = p(x, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    # A conditional riichi read reuses the final layer with one query.
    assert hands == [PAD_HAND] * 4 + [1] + [PAD_HAND] * 4
    assert calls == [(PAD_HAND, 5 + x[1].size(1) - PAD_HAND)] * 2
    torch.testing.assert_close(tables[0].bias, tables[1].bias)
    assert torch.isfinite(v).all() and torch.isfinite(q).all()
    torch.testing.assert_close(logits, p(x, actor_only=True)[0])
    v.square().sum().backward(retain_graph=True)
    assert p.critic_table.prediction.weight.grad.norm() > 0
    assert p.critic_inputs.state.weight.grad.norm() > 0
    assert p.actor_table.prediction.weight.grad is None
    p.zero_grad(set_to_none=True)
    (-logits.log_softmax(-1)[:, 0].mean()).backward()
    assert p.state.weight.grad.norm() > 0
    assert p.actor_table.seat.weight.grad.norm() > 0
    assert p.actor_table.prediction.weight.grad.norm() > 0
    assert p.critic_table.prediction.weight.grad is None
    assert p.opponents.tiles.private_read.in_proj_weight.grad is None


@torch.inference_mode()
def test_public_seats_and_queries_never_read_our_hand():
    p = policy("WC")
    games = [deal([f] * 4 + [0, 3, 10, 13, 17, 18, 21, 23, 30], [33]) for f in (7, 25)]
    for t in games:
        while t.choices[0].kind != "discard":
            t.play(0)
    x = p._inputs([t.observation for t in games])
    reader = p.opponents.tiles
    reader.count.weight.normal_()
    records = []

    def capture(_, args, out):
        records.append((args[0], args[1], out[0]))

    hooks = [
        layer.register_forward_hook(capture)
        for layer in (reader.read, reader.private_read)
    ]
    try:
        _, _, pub, counts = p(x, public_predictions=True, count_predictions=True)
    finally:
        for h in hooks:
            h.remove()
    assert len(records) == 2
    assert records[0][0].shape == (2, 136, 32)
    assert records[0][1].size(1) == x[1].size(1) - PAD_HAND + 5
    assert records[1][0].shape == (2, 102, 32)
    assert records[1][1].size(1) == PAD_HAND
    for values in (*records[0], pub, counts[:, 0]):
        torch.testing.assert_close(values[0], values[1])
    assert not torch.equal(records[1][2][0], records[1][2][1])
    assert counts[1, 1:, 25].softmax(-1)[:, 0].eq(1).all()


@torch.inference_mode()
def test_seat_estimate_ablation_preserves_exact_fields_and_legal_moves():
    p = policy("WC")
    x = p._inputs(batch())
    captured = []
    handle = p.actor_table.register_forward_hook(
        lambda _, args, out: captured.append(out)
    )
    try:
        normal = p(x)
        with ablate(p, "seat_estimates", x):
            masked = p(x)
        torch.testing.assert_close(p(x), normal)
    finally:
        handle.remove()
    a, b = captured[:2]
    torch.testing.assert_close(a.memory[:, 0], b.memory[:, 0])
    torch.testing.assert_close(a.memory[:, 5:], b.memory[:, 5:])
    assert not torch.equal(a.memory[:, 1:5], b.memory[:, 1:5])
    assert b.memory[:, 1:5].abs().sum() > 0
    assert torch.equal(normal[0].isfinite(), masked[0].isfinite())
    with ablate(p, "critic_events", x):
        torch.testing.assert_close(p(x)[0], normal[0])


@torch.inference_mode()
def test_logit_shortcut_uses_only_nine_probabilities_after_the_actor():
    p = policy("WC")
    x = p._inputs(batch())
    saved = []
    hooks = [
        layer.register_forward_pre_hook(lambda _, args: saved.append(args[0]))
        for layer in (p.opponents.actor, p.opponents.advice)
    ]
    try:
        _, v = p(x)
    finally:
        for h in hooks:
            h.remove()
    prob, full = saved
    assert prob.size(-1) == 9 and full.size(-1) == 15
    torch.testing.assert_close(prob, full[..., :9])
    torch.testing.assert_close(full[..., 12:15], prob[..., 6:9] * full[..., 9:12])
    # Keep conditional riichi odds fixed and make the discard correction
    # nonzero even in the untrained policy.
    p.opponents.actor.weight[0, 6:] = 1
    live, _ = p(x)
    with ablate(p, "discard_bias", x):
        plain, value = p(x)
    torch.testing.assert_close(v, value)
    c = x[2]
    live_rows = c[..., 0] == 1
    expected = prob[..., 6:9].sum(-1).gather(1, (c[..., 2] - 1).clamp_min(0))
    torch.testing.assert_close(
        live[live_rows] - plain[live_rows], expected[live_rows], atol=1e-6, rtol=1e-5
    )
    assert expected[live_rows].max() > 0
    torch.testing.assert_close(live[~live_rows], plain[~live_rows])


@torch.no_grad()
def test_pre_norm_residuals_keep_inputs_when_attention_and_ffn_are_zero():
    for variant in ("WR", "WC"):
        p = policy(variant)
        layers = [
            *p.public_encoder.layers,
            *p.encoder.layers,
            *p.critic_encoder.layers,
            *p.actor_decoder.decoder.layers,
            *p.critic_decoder.layers,
        ]
        x = torch.randn(2, PAD_HAND, 96)
        memory = torch.randn(2, 9, 96)
        for layer in layers:
            assert layer.norm_first
            branches = [layer.self_attn.out_proj, layer.linear2]
            cross = getattr(layer, "multihead_attn", None)
            if cross is not None:
                branches.append(cross.out_proj)
            for projection in branches:
                projection.weight.zero_()
                projection.bias.zero_()
            y = layer(x, memory) if cross is not None else layer(x)
            torch.testing.assert_close(y, x, atol=0, rtol=0)
