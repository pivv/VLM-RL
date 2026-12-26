"""WS keeps the two decision towers aligned without a private forecasting tower."""

from contextlib import ExitStack

import pytest
import torch

from experiments.mahjong_mixed import load, policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_parallel import View, merge
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import response_decoder as rd
from vlm_rl.envs.mahjong import table_context as tc
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import KINDS

from .test_action_critic import batch
from .test_full_hand import called
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def ws():
    return policy("WS")


@pytest.mark.parametrize("recipe", ["WS", "WT"])
def test_same_sources_and_separate_weights(recipe, tmp_path):
    ws = policy(recipe)
    cfg = wk_config(recipe)
    assert cfg["width"] == 128 and not cfg["opponent_history"]
    assert cfg["normal_only_predictors"] and cfg["local_supervision"]
    assert ws.hand_observer is None and ws.opponents.tiles.final_read == "unified"
    assert ws.opponents.tiles.seat_focus and ws.seat_focus
    assert sum(p.numel() for p in ws.calibration.parameters()) == 16
    views = [*batch(), called("pon").observation, called("chakan").observation]
    x = ws._inputs([View(ws).encode(o) for o in views])
    inputs, tables, hands, sizes = [], [], [], []
    with ExitStack() as hooks:
        for encoder, table, proj, decoder in (
            (
                ws.encoder,
                ws.actor_table,
                ws.actor_decoder.forecast,
                ws.actor_decoder.decoder,
            ),
            (
                ws.critic_encoder,
                ws.critic_table,
                ws.critic_forecast.early,
                ws.critic_decoder,
            ),
        ):
            hooks.enter_context(
                encoder.register_forward_pre_hook(
                    lambda m, args, kw: hands.append(
                        (args[0], kw["src_key_padding_mask"])
                    ),
                    with_kwargs=True,
                )
            )
            hooks.enter_context(
                table.register_forward_hook(lambda m, args, y: tables.append(y))
            )
            hooks.enter_context(
                proj.project.register_forward_pre_hook(
                    lambda m, args: inputs.append(args[0])
                )
            )
            for layer in decoder.layers:
                hooks.enter_context(
                    layer.self_attn.register_forward_pre_hook(
                        lambda m, args: sizes.append(tuple(v.size(1) for v in args[:3]))
                    )
                )
        a, v, q = ws(x, action_values=True)
    torch.testing.assert_close(*inputs)
    torch.testing.assert_close(*tables)
    torch.testing.assert_close(*hands)
    assert not inputs[0].requires_grad
    h = tc.HAND_CAPACITY
    n = h + tables[0].bias.size(1)
    assert sizes == [(n, n, n), (n, n, n), (h, n, n)] * 2
    assert torch.equal(a.isfinite(), x[2][..., 0] != 0)
    for left, right in (
        (ws.encoder, ws.critic_encoder),
        (ws.token_roles, ws.critic_inputs.token_roles),
        (ws.actor_decoder.forecast, ws.critic_forecast.early),
        (ws.actor_table, ws.critic_table),
        (ws.actor_decoder.decoder, ws.critic_decoder),
        (ws.actions, ws.critic_features.actions),
    ):
        weights = dict(right.named_parameters())
        if left is ws.actions:
            weights.update(
                {
                    "readout." + k: v
                    for k, v in ws.critic_features.q.readout.named_parameters()
                }
            )
        assert dict(left.named_parameters()).keys() == weights.keys()
        for name, u in left.named_parameters():
            w = weights[name]
            assert u.data_ptr() != w.data_ptr()
            torch.testing.assert_close(u, w)
    for output, other in ((a[:, 0], ws.critic_inputs), (v, ws), (q[:, 0], ws)):
        grads = torch.autograd.grad(
            output.sum(),
            (
                ws.calibration.weight,
                ws.public_state.weight,
                ws.public_inputs.token_roles.wind.weight,
                other.token_roles.wind.weight,
            ),
            allow_unused=True,
            retain_graph=True,
        )
        assert all(g is None for g in grads)
    checkpoint = tmp_path / "ws.pt"
    torch.save({"config": cfg, "policy": ws.state_dict()}, checkpoint)
    torch.testing.assert_close((a, v, q), load(checkpoint)(x, action_values=True))
    torch.testing.assert_close(a, ws(x, actor_only=True)[0])


def test_final_hand_read_is_exact_for_outputs_and_gradients(ws):
    full = policy_from_config(wk_config("WS") | {"table_fusion": "joint"}).eval()
    full.load_state_dict(ws.state_dict())
    x = ws._inputs([*batch(), called("daiminkan").observation])

    def run(p):
        a, v, q = p(x, action_values=True)
        g = torch.autograd.grad(
            a[:, 0].sum() + v.sum() + q[:, 0].sum(),
            (
                p.actor_table.faces.weight,
                p.critic_table.faces.weight,
                p.actor_decoder.decoder.layers[-1].self_attn.in_proj_weight,
                p.critic_decoder.layers[-1].self_attn.in_proj_weight,
            ),
        )
        assert all(t.norm() > 0 for t in g)
        return (a, v, q), g

    a, g = run(full)
    b, h = run(ws)
    torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(g, h, rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("kind", ["chi", "pon", "daiminkan", "ankan", "chakan"])
def test_link_the_actual_copy_and_preserve_both_roles(ws, kind):
    o = called(kind).observation
    x = ws._inputs([o])
    layout = tc.full_hand(x[1], ws.opponents.tiles)
    events = x[1][:, PAD_HAND:]
    links = rd.claim_links(events)
    hand_ids = rd.claim_links(layout.tokens)
    count = int(kind != "ankan")
    assert (hand_ids > 0).sum() == count
    assert (links > 0).sum() == 2 * count
    if count:
        thrown = events[(links > 0) & ~layout.own_events]
        member = layout.tokens[hand_ids > 0]
        assert member[0, 7] == 2
        assert thrown[0, 1] == member[0, 1]
        assert thrown[0, 5] == member[0, 8]
        assert thrown[0, rd.GROUP] == hand_ids.max()
        assert thrown[0, 6] > member[0, 6]
    public, (_, seen) = ws.opponents.tiles.public_fields(events)
    observed = set(o.indicators)
    for e in o.history:
        observed.update(e.tiles)
    assert (seen[0] * 4).tolist() == torch.bincount(
        torch.tensor([t // 4 for t in observed]), minlength=34
    ).tolist()
    fields = tc.detail_fields(x[0], events, ws.opponents.tiles, public[..., :0])
    torch.testing.assert_close(public[..., -2:], fields.events)
    captured = []
    with ExitStack() as hooks:
        for table in (ws.actor_table, ws.critic_table):
            hooks.enter_context(
                table.register_forward_hook(lambda m, args, y: captured.append(y.bias))
            )
        ws(x)
    for bias in captured:
        assert torch.equal(
            bias[:, 5:-34].isfinite(), (events[..., 0] != 0) & ~layout.own_events
        )


def test_dealer_winds_and_river_order(ws):
    state = torch.zeros(4, 89)
    state[:, 8:12] = torch.eye(4)
    winds = tc.seat_winds(state)
    assert winds.tolist() == [[0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1], [1, 2, 3, 0]]
    t = called("pon")
    for _ in range(13):
        t.play(0)
    state, tokens, *_ = ws._inputs([t.observation])
    events = tokens[:, PAD_HAND:]
    facts, _ = ws.opponents.tiles.public_fields(events)
    fields = tc.detail_fields(state, events, ws.opponents.tiles, facts[..., :0])
    torch.testing.assert_close(facts[..., -2:], fields.events)
    for seat in range(4):
        mask = (events[0, :, 5] == seat) & (
            (events[0, :, 0] == KINDS.index("discard"))
            | (events[0, :, 0] == KINDS.index("riichi"))
        )
        age = events[0, mask, 6]
        assert (age[1:] < age[:-1]).all()
        assert (facts[0, mask, -2] * 24).round().tolist() == list(
            range(1, len(age) + 1)
        )


def test_discard_calibration_only_on_chosen_fresh_cut_and_visible_quote(ws):
    obs = [ws.encode(v) for v in [deal(READY, [33]).observation, *batch()]]
    x = ws._inputs(obs)
    fields = []
    with ws.calibration.register_forward_pre_hook(
        lambda m, args: fields.append(args[0])
    ):
        pred = ws(x, observer_only=True)[-1]
    assert pred.details is None and pred.logits.shape[-1] == 1
    assert not pred.calibration_mask[x[2][..., 0] != 1].any()
    o = obs[0]
    options = pred.calibration_mask[0].nonzero().flatten().tolist()
    assert len(options) > 1
    quotes = 0
    for i in options:
        rows = o.outcomes[o.outcomes[:, yd.PARENT] == i + 1]
        row = rows[0]
        raw = [
            row[yd.SHANTEN],
            row[yd.CLOSED],
            row[yd.REACHED],
            row[yd.YAKUHAI],
            row[yd.FURITEN],
            *row[yd.IMPROVING : yd.IMMEDIATE],
            o.state[19],
            o.state[4:8].sum(),
            o.state[8],
            o.candidates[i, -1],
        ]
        torch.testing.assert_close(
            fields[0][0, i] * torch.tensor(calc.SCALES),
            torch.tensor(raw, dtype=torch.float32),
        )
        wins = [r for r in rows if r[yd.MODE] in (yd.RON, yd.TSUMO) and r[yd.UNSEEN]]
        if wins:
            quotes += 1
            expected = sum(
                float(r[yd.POINTS]) * r[yd.UNSEEN] * 100 for r in wins
            ) / sum(r[yd.UNSEEN] for r in wins)
            assert float(pred.features[0, i, hf.POINTS]) == pytest.approx(expected)
    assert quotes
    target = hf.Target(
        (1,) + (0,) * (hf.YAKU.stop - 1), 1, 0, (0,) * 34, (34,) * 3, (0,) * 3
    )
    parts = hf.losses(
        pred, [options[0]] + [0] * (len(obs) - 1), [target] + [None] * (len(obs) - 1)
    )
    assert "forecast_opponent_time" in parts and "forecast_goal" not in parts
    g = torch.autograd.grad(parts["forecast_win"], pred.logits)[0]
    assert g.nonzero().tolist() == [[0, options[0], 0]]
    assert g[0, options[0], 0] < 0


def test_parallel_metrics_do_not_count_calls_as_discards():
    stats = merge(
        [
            {
                "forecast_samples": 5,
                "forecast_calibration_samples": 1,
                "forecast_win_rate": 1.0,
            },
            {
                "forecast_samples": 5,
                "forecast_calibration_samples": 3,
                "forecast_win_rate": 0.0,
            },
        ]
    )
    assert stats["forecast_samples"] == 10 and stats["forecast_win_rate"] == 0.25
