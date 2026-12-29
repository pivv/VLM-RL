"""The existing seat reader stays blind to the private matchup tokens."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.mahjong_wu_diagnostics import Predictions
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import (
    overtake,
    placement,
    preview_reuse,
    wu_fast,
    wu_link,
    wu_resident,
)
from vlm_rl.envs.mahjong import yaku_distance as yd

from .test_riichi_kan import READY, deal
from .test_wu_ftt import build, cli, mixed, options, ppo, setup


def build_policy(*switches):
    cfg = ppo.training_config(build(setup("--ftt-model", *switches)))
    return mixed.policy_from_config(cfg).eval()


def read(model, x):
    return model(
        x,
        actor_only=True,
        predictions=True,
        public_predictions=True,
        count_predictions=True,
        wait_predictions=True,
    )


def test_private_matchups_never_feed_back(monkeypatch):
    model = build_policy()
    x = model._inputs([deal(READY, [31]).observation, deal(READY, [33]).observation])
    reader = model.opponents.tiles
    lengths = []
    handles = [
        layer.norm1.register_forward_pre_hook(
            lambda _, args: lengths.append(args[0].size(1))
        )
        for layer in reader.joint_encoder.layers
    ]
    with torch.no_grad():
        before = read(model, x)
        for handle in handles:
            handle.remove()
        assert lengths == [4 * 35 + 3 * (1 + 18) + x[1].size(1) - 14 + 5] * 3
        model.opponents.responses.face.weight.normal_(std=10)
        after = read(model, x)
        for i in (0, 2, 3, 4):
            torch.testing.assert_close(before[i], after[i])
        a, b = (r[-1].response_logits for r in (before, after))
        assert a.shape == (2, 3, 2, 8)
        torch.testing.assert_close(a, b)
        assert not torch.allclose(before[-1].matchup_logits, after[-1].matchup_logits)
        # CPU SDPA exercises the same factored mask as CUDA Flash.
        monkeypatch.setattr(wu_fast, "fused", lambda x: True)
        fast = read(model, x)
        torch.testing.assert_close(b, fast[-1].response_logits, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(after[2], fast[2], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("fused", [False, True])
def test_private_groups_see_only_round_and_rival_until_third_layer(monkeypatch, fused):
    from .test_grouped_responses import chi_table

    table = chi_table()
    table.play(1)
    model = build_policy()
    x = model._inputs([table.observation])
    reader = model.opponents.tiles
    events = x[1][0, 14:]
    cut = (events[:, 0] == reader.discard).nonzero()[0, 0].item()
    meld = (events[:, 0] == reader.chi).nonzero()[0, 0].item()
    rival = events[cut, 5].item()
    assert rival and events[meld, 5] == 0
    # Inspect direct edges by differentiating only the current attention
    # residual with respect to that layer's inputs. The seat may itself
    # carry a summary of its own river from an earlier layer.
    monkeypatch.setattr(wu_fast, "fused", lambda _: fused)
    layers = [*model.public_encoder.layers, *reader.joint_encoder.layers]
    before, after = [], []
    if fused:
        # The fused FFN uses functional layer_norm and bypasses norm2 hooks.
        block = wu_fast.block

        def capture(layer, tokens, *args, **kwargs):
            result = block(layer, tokens, *args, **kwargs)
            if layer in layers:
                before.append(tokens)
                after.append(result)
            return result

        monkeypatch.setattr(wu_fast, "block", capture)
        read(model, x)
    else:
        handles = [
            norm.register_forward_pre_hook(
                lambda _, args, store=store: store.append(args[0])
            )
            for layer in layers
            for norm, store in ((layer.norm1, before), (layer.norm2, after))
        ]
        try:
            read(model, x)
        finally:
            for handle in handles:
                handle.remove()
    assert len(before) == len(after) == 4
    for i, (src, dst) in enumerate(zip(before, after)):
        n = 0 if i == 0 else 4 * 35
        public = n + 3 * 19
        own_hand = n + 3 + (rival - 1) * 18
        pair = n + rival - 1
        queries = [pair, own_hand] if i < 3 else [pair]
        for query in queries:
            grad = torch.autograd.grad(dst[0, query, 0], src, retain_graph=True)[0]
            keys = grad[0].abs().sum(-1) > 0
            assert keys[public] and keys[public + 1 + rival]
            assert keys[pair] and keys[own_hand] and keys[own_hand + 1]
            # A chi's three physical tiles belong to this private hand
            # immediately. The public record remains unavailable until layer 3.
            held = int((x[1][0, :14, 0] != 0).sum())
            assert keys[own_hand + held : own_hand + held + 3].all()
            assert not keys[own_hand + held + 3 : own_hand + 18].any()
            assert keys[public + 1] == (i >= 2)
            assert keys[public + 5 + cut] == (i >= 2)
            assert keys[public + 5 + meld] == (i >= 2)
            for seat in range(1, 4):
                assert keys[public + 1 + seat] == (seat == rival)
                assert keys[n + seat - 1] == (seat == rival)
                assert keys[n + 3 + (seat - 1) * 18] == (seat == rival)
                face = 35 * seat if n else src.size(1) - (4 - seat) * 34
                assert keys[face] == (i >= 2 and seat == rival)
            if i < 2:
                assert not keys[:n].any() and not keys[public + 5 :].any()
        # A private token is never a key for a public/face query.
        public_query = 0 if n else public + 1 + rival
        grad = torch.autograd.grad(dst[0, public_query, 0], src, retain_graph=True)[0]
        assert not grad[0, n:public].any()


def test_response_gradients_observed_arm_and_metrics():
    model = build_policy()
    x = model._inputs([deal(READY, [31]).observation, deal(READY, [33]).observation])
    logits, _, pred, public, counts, profile = read(model, x)
    y = torch.full((2, wu_link.WIDTH), -1, dtype=torch.int16)
    y[:, 1204:1210] = torch.tensor([0, 2, 4, 1, 2, 0])
    y[:, 1210] = torch.tensor([0, 1])
    y[:, 1211:1217] = torch.tensor([1, 0, 0, 0, 1, 0])
    y[1, 1204] = -1
    y[:, 1217] = 52
    y[:, 1220:1223] = torch.tensor([0, 2, 4])
    y[:, 1223] = torch.tensor([0, 1])
    y[:, 1231] = torch.tensor([1, 0])
    y[0, 1232] = 80
    y[0, 1233] = 1
    y[1, 1103] = 1
    y[1, 1236] = 40
    y[1, 1239] = 0
    y[1, 1245] = 80
    y[0, 1242] = 1
    y[1, 1249] = 1
    y[:, 1225:1228] = torch.tensor([0, 1, -1])
    parts = op.losses(
        pred,
        None,
        public_logits=public,
        count_logits=counts,
        profiles=profile,
        linked=y,
        ron_safety=x[8],
    )
    out = profile.response_logits
    duel = profile.matchup_logits
    duel.retain_grad()
    out.retain_grad()
    sum(
        parts[k]
        for k in (
            "stance",
            "declaration",
            "later_hit",
            "later_ron",
            "later_points",
            "personal_stance",
            "ron_overtake",
            "hit_overtaken",
        )
    ).backward(retain_graph=True)
    assert not out.grad[0, :, 1].any() and not out.grad[1, :, 0].any()
    assert not out.grad[1, 0, 1, :5].any()
    assert duel.grad[0, 0, 0, 0] < 0 and duel.grad[0, 1, 0, 1] < 0
    assert duel.grad[0, 0, 0, 9] > 0 and duel.grad[0, 1, 0, 8] < 0
    assert not duel.grad[0, 0, 0, 8] and not duel.grad[0, 1, 0, 9]
    assert not duel.grad[0, 2, 0, 8:].any()
    assert not duel.grad[0, :, 1:].any() and not duel.grad[1, :, 0].any()
    assert model.opponents.tiles.matchup.weight.grad.abs().sum() > 0
    assert model.opponents.responses.tile.weight.grad.abs().sum() > 0
    duel.grad = None
    sum(
        parts[k]
        for k in (
            "self_draw",
            "draw_up",
            "draw_gain",
            "draw_paid",
            "draw_value",
            "draw_down",
            "rival_draw",
            "triggered",
            "switch_fold",
            "personal_declaration",
        )
    ).backward(retain_graph=True)
    assert not duel.grad[0, :, 1:].any() and not duel.grad[1, :, 0].any()
    assert (duel.grad[0, :, 0, 11] < 0).all()
    assert not duel.grad[1, :, 1, 12].any()
    assert duel.grad[1, 0, 1, 14] < 0 and duel.grad[1, 1, 1, 22] < 0
    assert duel.grad[0, 0, 0, 20] < 0 and not duel.grad[1, :, 1, 20].any()
    model.zero_grad(set_to_none=True)
    logits[0, 0].backward()
    assert model.opponents.responses.tile.weight.grad is None
    assert model.actor_style.weight.grad.abs().sum() > 0
    assert model.actor_matchup.weight.grad.abs().sum() > 0
    meter = Predictions()
    meter.add(
        (pred, public, counts, profile), y, None, x, torch.zeros(2, dtype=torch.long)
    )
    assert meter.counts["response_pressure_fold"].sum() == 2
    assert meter.counts["response_reach_fold"].sum() == 3
    assert meter.counts["response_hold_later_ron"].sum() == 3
    assert meter.report()["response_hold_points"]["n"] == 1
    assert meter.report()["response_hold_self_draw"]["n"] == 1
    assert meter.report()["response_reach_draw_value"]["n"] == 1
    assert meter.report()["response_reach_switch_fold"]["positive"] == 1
    assert meter.report()["response_hold_ron_overtake"]["n"] == 1
    assert meter.report()["response_reach_hit_overtaken"]["n"] == 1
    assert not duel.grad[0, 1:, 0, 2].any()


def test_response_batch_weights_ignore_missing_arms_and_use_per_task_mass():
    y = torch.full((4, 1251), -1, dtype=torch.int16)
    y[:, 1210] = 0
    y[:, 1223] = torch.tensor([0, 1, 4, -1])
    y[:, 1224] = 3  # no matching call ID
    y[:, 1207] = 2
    y[:, 1231] = torch.tensor([1, 0, 1, 1])
    y[0, 1211:1214] = torch.tensor([1, 0, -1])
    y[1:, 1211] = 0
    y[:, 1232] = torch.tensor([80, -1, 35, 20])
    logits = torch.randn(4, 3, 5, 23, requires_grad=True)
    profile = SimpleNamespace(
        response_logits=torch.randn(4, 3, 2, 8),
        matchup_logits=logits,
        call_ids=torch.ones(4, 1),
    )
    parts = op.Responses.losses(profile, y, weights=[1, 3, 4, 1])
    a, b = logits[0, :, 0], logits[1, :, 1]
    softplus = torch.nn.functional.softplus
    torch.testing.assert_close(
        parts["later_hit"],
        0.1 * (softplus(-a[0, 0]) + softplus(a[1, 0]) + 3 * softplus(b[0, 0])) / 5,
    )
    torch.testing.assert_close(
        parts["self_draw"],
        0.05 * (softplus(-a[:, 11].mean()) + 3 * softplus(b[:, 11].mean())) / 4,
    )
    torch.testing.assert_close(
        parts["draw_gain"], 0.05 * (softplus(a[:, 12].mean()) - 1).square()
    )
    torch.testing.assert_close(
        parts["personal_declaration"],
        -0.05 * (a[0, 17:20].log_softmax(0)[2] + 3 * b[0, 17:20].log_softmax(0)[2]) / 4,
    )
    assert parts["later_ron"] == 0
    sum(parts.values()).backward()
    assert not logits.grad[2:].any()


def test_grouped_histograms_match_individual_arms_with_censoring():
    meter, ref = Predictions(), Predictions()
    arms = op.Responses.ARMS
    chosen = torch.arange(-1, len(arms)).repeat(3)
    events = [
        (
            key,
            torch.rand(len(chosen), width),
            torch.randint(-1, 2, (len(chosen), width)),
        )
        for key, width in (("self_draw", 1), ("later_ron", 3))
    ]
    for _ in range(2):
        meter._responses(arms, chosen, events)
        for i, arm in enumerate(arms):
            for key, p, y in events:
                ref.binary(f"response_{arm}_{key}", p[chosen == i], y[chosen == i])
    torch.testing.assert_close(meter.counts, ref.counts)
    torch.testing.assert_close(meter.errors, ref.errors)


def test_matchup_hand_groups_quotes_by_slot_and_action():
    state = torch.zeros(2, 89)
    state[0, 19] = 1
    state[:, 54:88] = 1
    state[:, 58:60] = 0
    choices = torch.tensor(
        [[[1, -1, 2], [1, 1, 2], [1, 0, 3], [3, 0, 2], [0, 0, 0]]] * 2
    )
    rows = torch.zeros(2, 6, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 1, 2, 3, 4])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.MODE] = torch.tensor(
        [yd.TSUMO, yd.TSUMO, yd.RON, yd.TSUMO, 0, yd.TSUMO]
    )
    rows[..., yd.WAIT] = torch.tensor([5, 39, 5, 5, 0, 6])
    rows[..., yd.UNSEEN] = torch.tensor([3, 1, 3, 3, 0, 4])
    rows[..., yd.POINTS] = torch.tensor([20, 40, 30, 80, 0, 60])
    rows[:, 1, yd.TYPES + 8] = 1
    rows[:, 4, yd.FURITEN] = rows[:, 4, yd.POSSIBLE] = 1
    rows[:, 4, yd.DIST] = 2
    plans = torch.zeros(2, 3, 34, 4, dtype=torch.int16)
    plans[:, :, 4, 3] = 3 | 128 | 256
    plans[:, :, 4, 2] = 2
    plans[:, :, 5, 3] = 3 | 128
    slots = torch.tensor([[2, 19, 0]] * 2)
    f, own = calc.matchup_forecast(state, choices, rows, plans, slots)
    torch.testing.assert_close(
        own, calc.draw_chances(state, choices, rows, None, None)[0]
    )
    assert f.shape == (2, 14, calc.MATCHUP_FIELDS)
    assert not f[:, [0, *range(3, 14)]].any()
    a = f[0, 1]
    assert a[0] == a[calc.ARM_FIELDS] == 1
    assert a[2] == 3 / 8 and a[6] == 4 / 8 and a[8] == 25 / 80
    assert a[9 + 8] == pytest.approx(1 / 7)
    assert a[calc.ARM_FIELDS + 8] == 1
    assert f[0, 2, 2 * calc.ARM_FIELDS] == pytest.approx(1 / 3)
    assert f[0, 2, -6] == 1
    torch.testing.assert_close(a[-5:], torch.tensor([1.0, 1, 0.5, 0.5, 2 / 32]))
    assert not f[1, :, -5:].any() and not f[1, :, 6].any()


def test_rival_settlement_keeps_each_wait_payer_and_declared_cut():
    state = torch.zeros(4, 89)
    state[:, 1:4] = torch.tensor([110, 110, -5]) / 250
    state[:, 19] = 1
    state[:2, 9] = 1  # First rival is dealer.
    state[1, 17:19] = torch.tensor([2 / 5, 1 / 4])
    state[2:, 8] = 1  # We are dealer.
    state[3, 19] = 0
    choices = torch.tensor([[[1, -1, 2], [1, 1, 2], [3, 0, 1], [0, 0, 0]]] * 4)
    rows = torch.zeros(4, 7, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 1, 1, 2, 3, 0])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.MODE] = torch.tensor(
        [yd.TSUMO, yd.TSUMO, yd.RON, yd.RON, yd.TSUMO, yd.TSUMO, 0]
    )
    rows[..., yd.WAIT] = torch.tensor([5, 39, 5, 39, 5, 39, 0])
    rows[..., yd.UNSEEN] = torch.tensor([3, 1, 3, 1, 3, 1, 0])
    rows[..., yd.POINTS] = torch.tensor([27, 80, 80, 120, 80, 80, 0])
    rows[2:, :, yd.POINTS] = torch.tensor([60, 120, 120, 180, 120, 120, 0])
    rows[:, 5, yd.FOLLOWUP] = 3  # Resolved chi continuation, no extra held slot.
    flips = overtake.waits(rows, placement.overtake_thresholds(state))[0]
    s, draws = calc.rival_settlement(state, choices, rows, flips)
    assert draws[0].tolist() == [4, 3, 1, 0]
    # 2700 pays 1300/700/700. Only the red five crosses the dealer gap.
    torch.testing.assert_close(s[0, 0, :, 0] * 80, torch.tensor([79.0, 41.0, 41.0]) / 4)
    torch.testing.assert_close(s[0, 0, :, 2], torch.tensor([0.25, 0.0, 0.0]))
    # The 8000 ron must be direct. The 12000 ron can be from anyone.
    torch.testing.assert_close(s[0, 0, :, 3], torch.tensor([0.75, 0.75, 0.0]))
    torch.testing.assert_close(s[0, 0, :, 4], torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(
        s[0, 1, :, :2] * 80, torch.tensor([[40.0, 120.0], [20.0, 100.0], [20.0, 100.0]])
    )
    torch.testing.assert_close(s[0, 1, :, 2], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(s[1, 1, :, 1] * 80, torch.tensor([138.0, 118.0, 118.0]))
    torch.testing.assert_close(s[1, 1, :, 2], torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(s[2, 1, :, :2] * 80, torch.tensor([[40.0, 160.0]] * 3))
    assert not s[3, ..., :3].any() and not s[:, 3].any()
    torch.testing.assert_close(s[:, 2], s[:, 1])
    slots = calc.settlement_slots(choices, s)
    assert not slots[:, :, [0, *range(2, 14)]].any()
    torch.testing.assert_close(slots[:, :, 1], torch.cat((s[:, 0], s[:, 1]), -1))
    hands = torch.tensor([[[39], [0], [0]]] * 4)
    hidden, draws = calc.rival_settlement(state, choices, rows, flips, hands=hands)
    assert draws[0].tolist() == [3, 3, 0, 0]
    torch.testing.assert_close(hidden[0, 0, :, 0] * 80, torch.tensor([13.0, 7.0, 7.0]))
    assert not hidden[:, 0, :, 2].any() and not hidden[:, 2, :, :3].any()
    torch.testing.assert_close(hidden[..., 3:], s[..., 3:])


def test_rival_settlement_respects_tie_priority_and_dead_quotes():
    state = torch.zeros(4, 89)
    state[:, 9] = state[:, 19] = 1
    state[:, 1] = 120 / 250
    state[1, 16] = 1 / 12
    rows = torch.zeros(4, 1, 232, dtype=torch.long)
    rows[..., yd.PARENT] = rows[..., yd.KNOWN] = rows[..., yd.UNSEEN] = 1
    rows[..., yd.MODE], rows[..., yd.POINTS] = yd.TSUMO, 80
    rows[2, :, yd.KNOWN] = rows[3, :, yd.UNSEEN] = 0
    flips = overtake.waits(rows, placement.overtake_thresholds(state))[0]
    s, _ = calc.rival_settlement(state, torch.tensor([[[1, 0, 1]]] * 4), rows, flips)
    assert s[:, 0, 0, 2].tolist() == [0, 1, 0, 0]
    assert not s[2:].any()


def test_rival_settlement_reaches_only_each_private_prediction_and_both_towers():
    from vlm_rl.envs.mahjong import oracle_forecast as oracle
    from vlm_rl.envs.mahjong import vrpo, wu_table

    model = build_policy()
    assert model.rival_settlement and not model.oracle_predictor
    response = model.opponents.responses
    private = response.tile, response.threshold
    actor = model.actor_decoder.forecast.project
    critic = model.critic_calculation.project
    layers = dict(zip((*private, actor, critic), (10, 5, 12, 12), strict=True))
    assert all(not p.weight[:, -n:].count_nonzero() for p, n in layers.items())
    assert not any(
        key in model.state_dict() for key, _ in calc.SETTLEMENT_COLUMNS.values()
    )
    tables = [deal(READY, [31]), deal(READY, [33])]
    x = model._inputs([t.observation for t in tables])
    rows = torch.stack(
        [torch.as_tensor(wu_table.Lane.from_table(t)._snap) for t in tables]
    )
    packet = oracle.packet(rows, vrpo.encode_hands(rows))
    kw = {
        "action_values": True,
        "vector_q": True,
        "predictions": True,
        "wait_predictions": True,
    }
    wait = model((*x, packet), **kw)[3]
    wait.matchup_logits.square().sum().backward()
    assert all(p.weight.grad[:, -layers[p] :].abs().sum() > 0 for p in private)
    assert actor.weight.grad is None and critic.weight.grad is None
    model.zero_grad(set_to_none=True)
    actions, _, _, _, values = model((*x, packet), **kw)
    (values.sum() + actions[:, 0].sum()).backward()
    assert all(p.weight.grad[:, -layers[p] :].abs().sum() > 0 for p in (actor, critic))
    assert all(p.weight.grad is None for p in private)

    with torch.no_grad():
        before, _, _, wait, q = model((*x, packet), **kw)
        for p in private:
            p.weight[:, -layers[p] :].normal_(std=0.1)
        _, _, _, after, same_q = model((*x, packet), **kw)
        assert not torch.equal(wait.matchup_logits, after.matchup_logits)
        assert torch.equal(wait.response_logits, after.response_logits)
        assert torch.equal(q, same_q)
        actor.weight[:, -layers[actor] :].normal_(std=0.1)
        act, _, _, _, same_q = model((*x, packet), **kw)
        assert not torch.equal(before, act) and torch.equal(q, same_q)
        critic.weight[:, -layers[critic] :].normal_(std=0.1)
        same_act, _, _, _, changed = model((*x, packet), **kw)
        assert torch.equal(act, same_act) and not torch.equal(q, changed)
        prefix = model((*x, packet[:1]), _wu_critic_rows=1, **kw)[-1]
        torch.testing.assert_close(changed[:1], prefix, rtol=1e-5, atol=1e-5)


def test_rival_settlement_requires_per_rival_hands():
    for off in ("--no-matchup-forecast", "--no-pair-hands", "--no-opponent-style"):
        assert not setup("--ftt-model", off)["rival_settlement"]
        with pytest.raises(ValueError, match="--rival-settlement requires"):
            setup("--ftt-model", off, "--rival-settlement")


def test_matchup_forecast_is_private_and_trainable():
    from .test_wu_suits import rename, sample

    model = build_policy()
    project = model.opponents.responses.forecast
    assert model.matchup_forecast and not project.weight.count_nonzero()
    obs = sample()
    x = model._inputs([obs, rename(obs, (1, 0, 2))])
    f, _ = calc.matchup_forecast(x[0], x[2], x[7], x[17], x[18])
    torch.testing.assert_close(f[0], f[1])
    with torch.no_grad():
        before = read(model, x)
        project.weight.normal_(std=0.05)
        after = read(model, x)
        for i in (2, 3, 4):
            torch.testing.assert_close(before[i], after[i], atol=0, rtol=0)
        torch.testing.assert_close(
            before[-1].response_logits, after[-1].response_logits, atol=0, rtol=0
        )
        assert (
            (before[-1].matchup_logits != after[-1].matchup_logits)
            .flatten(2)
            .any(-1)
            .all()
        )
    read(model, x)[-1].matchup_logits.square().sum().backward()
    assert project.weight.grad.abs().sum() > 0


@torch.no_grad()
@pytest.mark.parametrize("device_links", [False, True])
def test_matchup_forecast_preview_only_shares_matching_discards(device_links):
    from .test_grouped_responses import chi_table

    model = build_policy()
    model.opponents.responses.forecast.weight.normal_(std=0.1)
    model.opponents.responses.tile.weight[:, -10:].normal_(std=0.1)
    model.opponents.responses.threshold.weight[:, -5:].normal_(std=0.1)
    x = model._inputs(
        [t.observation for t in (deal(READY, [33]), deal(READY, [20]), chi_table())]
    )
    assert list(x.links) == [(0, 0, True), (1, 1, False)]
    if device_links:
        links = preview_reuse.DeviceLinks(torch.tensor([1, 2, 0]), 2, 1)
        x = preview_reuse.Inputs(x, links, x.predictions)
    a, b = read(model, x), read(model, tuple(x))
    torch.testing.assert_close(
        a[-1].matchup_logits, b[-1].matchup_logits, atol=2e-5, rtol=2e-5
    )


@pytest.mark.parametrize("prior", ["suits", "outcomes", "forecast"])
def test_upgrade_preserves_decision_and_adam_state(prior):
    if prior == "suits":
        old = setup(
            "--ftt-model",
            "--no-opponent-style",
            "--no-meld-visibility",
            "--reader-width",
            "32",
            "--no-early-faces",
            "--no-oracle-draws",
        )
        for flag in ("pair_hands", "early_faces", "action_outcomes", "oracle_draws"):
            old.pop(flag)
    elif prior == "outcomes":
        old = setup("--ftt-model", "--no-matchup-forecast")
    else:
        old = setup("--ftt-model", "--no-rival-settlement")
    old.pop("rival_settlement")
    if prior != "forecast":
        old.pop("matchup_forecast")
    unchanged = options.settings(cli("--ftt-model"), 2, old, completed=176)
    assert unchanged["matchup_forecast"] == (prior == "forecast")
    assert not unchanged["rival_settlement"]
    new = options.settings(
        cli(
            "--ftt-model",
            "--opponent-style",
            "--meld-visibility",
            "--action-outcomes",
            "--oracle-draws",
            "--matchup-forecast",
            *(["--rival-settlement"] if prior != "suits" else []),
        ),
        2,
        old,
        completed=176,
    )
    assert new["oracle_draws"] and new["matchup_forecast"] and new["action_outcomes"]
    assert (
        new["pair_hands"]
        == new["early_faces"]
        == new["rival_settlement"]
        == (prior != "suits")
    )
    if prior == "suits":
        assert new["arch"]["reader_width"] == 32
    prev, cfg = (ppo.training_config(build(s)) for s in (old, new))
    assert ppo.compatible_resume(prev, cfg, completed=176)
    assert not ppo.compatible_resume(cfg, prev, completed=176)
    source, target = (mixed.policy_from_config(c).eval() for c in (prev, cfg))
    adam = torch.optim.Adam(source.parameters())
    last = list(source.named_parameters())[-1]
    last[1].grad = torch.ones_like(last[1])
    adam.step()
    saved = {
        "config": prev,
        "policy": source.state_dict(),
        "optimizer": adam.state_dict(),
    }
    ppo.upgrade_opponent_style(target, saved)
    target.load_state_dict(saved["policy"])
    resumed = torch.optim.Adam(target.parameters())
    resumed.load_state_dict(saved["optimizer"])
    param = dict(target.named_parameters())[last[0]]
    torch.testing.assert_close(
        resumed.state[param]["exp_avg"], adam.state[last[1]]["exp_avg"]
    )
    with torch.no_grad():
        x = source._inputs([deal(READY, [31]).observation])
        a, b = read(source, x), read(target, x)
        for i in (0, 2, 3, 4):
            torch.testing.assert_close(a[i], b[i], atol=1e-5, rtol=1e-5)
        if prior != "suits":
            torch.testing.assert_close(a[-1].matchup_logits, b[-1].matchup_logits)


def test_timeline_censors_declaration_discard_and_tracks_both_directions():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    cursor = np.zeros((1, 18), np.int32)
    events = np.zeros((8, 113), np.int32)
    y = np.full((len(events), wu_link.WIDTH), -1, np.int16)
    cursor[0, 0] = len(events)
    events[:, 0] = np.arange(len(events))
    events[:, 1] = [0, 2, 0, 1, 0, 3, 3, 2]
    events[:, 2] = [2, 4, 1, 1, 4, 2, 1, 4]
    events[:, 5] = [0, 8, 0, 0, 8, 0, 0, 8]
    events[:, 100] = 15
    events[:, 105] = [-1, 0, -1, -1, 1, -1, -1, 3]
    events[[0, 2, 5], 106] = 1
    events[1, 27] = events[4, 25] = events[7, 27] = 1
    events[4, 107] = 39
    events[7, 109] = 83
    events[2, 17:21] = [2, 1, 0, 3]
    events[4, 21:25] = [0, 3, 1, 2]
    events[5, 17:21] = [0, 1, 3, 2]
    events[7, 21:25] = [0, 3, 1, 2]
    events[3, 101:103] = [1, 2]
    events[3, 98] = 1
    events[6, 99] = 8
    y[:, 1199] = 1
    wu_resident.run(pool, "wu_resolve", 1, cursor, events, y)
    assert (y[0, 1211:1220] == -1).all()
    assert y[2, 1204] == 2 and y[2, 1207] == 2 and y[2, 1220] == 1
    assert y[2, 1210:1220].tolist() == [0, 0, 0, 0, 1, 0, 0, -1, -1, -1]
    assert y[5, 1211:1220].tolist() == [0, 0, 1, 0, 0, 0, -1, -1, 83]
    assert y[5, 1223] == 1
    assert y[2, 1228:1231].tolist() == [39, -1, -1]
    assert (y[0, 1228 : wu_link.HAND_RANK] == -1).all()
    assert y[2, wu_link.HAND_RANK] == 0
    assert y[3, wu_link.HAND_RANK] == 3
    assert y[2, 1225:1228].tolist() == [1, -1, -1]
    assert y[5, 1225:1228].tolist() == [-1, -1, 1]
    assert (y[0, 1225:1228] == -1).all()


def test_each_call_reads_its_own_preview_and_compares_with_pass():
    from vlm_rl.envs.mahjong import wt_batch

    from .test_grouped_responses import chi_table
    from .test_open_yaku import pon_offer

    model = build_policy()
    with wt_batch.feature_backend("cpu"):
        x = model._inputs([t.observation for t in (chi_table(), pon_offer(31))])
        logits, _, pred, public, counts, profile = read(model, x)
    ids = profile.call_ids
    assert (ids > 0).sum(1).tolist() == [4, 2]
    assert (ids[:, 0] == 1).all()
    outcome = profile.matchup_logits
    assert not torch.allclose(outcome[0, :, 5], outcome[0, :, 6])
    labels = torch.full((2, wu_link.WIDTH), -1, dtype=torch.int16)
    labels[:, 1223:1225] = torch.tensor([[3, ids[0, 2]], [2, 1]])
    labels[:, 1211:1217] = torch.tensor([0, 1, 0, 1, 0, 0])
    labels[:, 1225:1228] = torch.tensor([0, 1, -1])
    selected, valid = op.Responses.observed_personal(outcome, ids, labels)
    assert valid.all()
    torch.testing.assert_close(selected[0], outcome[0, :, 6])
    torch.testing.assert_close(selected[1], outcome[1, :, 4])
    outcome.retain_grad()
    parts = op.losses(
        pred,
        None,
        public_logits=public,
        count_logits=counts,
        profiles=profile,
        linked=labels,
        ron_safety=x[8],
    )
    (parts["ron_overtake"] + parts["later_hit"]).backward(retain_graph=True)
    assert outcome.grad.abs().sum((1, 3)).nonzero().tolist() == [[0, 6], [1, 4]]
    model.zero_grad(set_to_none=True)
    logits[0, 1].backward()
    assert model.actor_matchup.weight.grad.abs().sum() > 0
    assert model.actor_meld_visibility.weight.grad.abs().sum() > 0
    assert model.opponents.responses.option.weight.grad is None


def test_personal_fields_keep_reversal_direction_and_the_correct_opposite_arm():
    fields = torch.randn(2, 3, 7, op.Responses.PERSONAL)
    options = op.Responses.action_fields(fields)
    for arm, other in enumerate((1, 0, 3, 2, 4, 4, 4)):
        torch.testing.assert_close(options[:, arm, :39], fields[:, :, arm].flatten(1))
        torch.testing.assert_close(
            options[:, arm, 39:], (fields[:, :, arm] - fields[:, :, other]).flatten(1)
        )
    state = torch.zeros(2, 89)
    state[0, 5] = 1
    choices = torch.tensor([[[1, 0, 1], [1, 1, 1]]] * 2)
    logits = torch.zeros(2, 3, 2, 8)
    personal = torch.randn(2, 3, 4, 10)
    _, values = op.Responses.evidence(
        logits,
        personal,
        torch.empty(2, 0, dtype=torch.long),
        state,
        torch.zeros(2, 1, 12),
        (5, 6, 7, 9),
        choices,
        torch.zeros(2, 2, dtype=torch.long),
        torch.tensor([[True, False, True]] * 2),
    )
    assert not values[:, 1, :, 9].any() and not values[:, 0, :, 10].any()
    torch.testing.assert_close(values[..., 11], values[..., 9] * values[..., 6])
    torch.testing.assert_close(values[..., 12], values[..., 10] * values[..., 5])
    assert not values[:, :, 2:].any()
    assert values[0, 0, 0, 1] == 1
    torch.testing.assert_close(values[..., 8], values[..., 5] * values[..., 7])


def test_timeline_pass_call_and_immediate_forced_cut():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    events = np.zeros((10, 113), np.int32)
    events[:, 0] = np.arange(len(events))
    events[:, 1] = [0, 0, 1, 0, 2, 0, 0, 1, 0, 1]
    events[:, 2] = [5, 1, 1, 1, 4, 6, 1, 4, 0, 1]
    events[[4, 7, 9], 5] = [8, 8, 1]
    events[[0, 5, 8], 111] = [3, 2, 1]
    events[:, 105] = -1
    events[[4, 7], 105] = 0
    events[4, 27] = events[7, 26] = 1
    events[4, 109] = 39
    events[0, 17:21] = [1, 0, 3, 2]
    events[4, 21:25] = [2, 0, 3, 1]
    events[2, 101:103] = [2, 1]
    events[9, 101:103] = [1, 2]
    events[9, 21:25] = [2, 0, 1, 3]
    cursor = np.zeros((1, 18), np.int32)
    cursor[0, 0] = len(events)
    y = np.full((len(events), wu_link.WIDTH), -1, np.int16)
    y[:, 1199] = 1
    wu_resident.run(pool, "wu_resolve", 1, cursor, events, y)
    assert y[0, 1223:1225].tolist() == [3, 3]
    assert y[0, 1212] == 1 and y[0, 1218] == 39
    assert y[0, 1204] == 1 and y[0, 1220] == 2
    assert y[5, 1223:1225].tolist() == [4, 2] and (y[5, 1211:1220] == -1).all()
    assert y[8, 1223:1225].tolist() == [2, 1] and y[8, 1220] == 1
    assert y[0, 1225:1228].tolist() == [-1, 0, -1]
    assert (y[5:, 1225:1228] == -1).all()


def test_fold_requires_a_real_tradeoff_and_common_safety():
    c = torch.tensor([[[1, 0, 1], [1, 0, 2], [1, 0, 3]]] * 3)
    rows = torch.zeros((3, 4, 232), dtype=torch.long)
    rows[:, :, 0] = torch.tensor([1, 2, 3, 0])
    rows[:, :, 15] = torch.tensor([1, 2, 1, 0])
    safe = torch.zeros((3, 14, 3), dtype=torch.uint8)
    safe[:, 1, 0] = 1
    safe[1, 1, 1] = 1
    state = torch.zeros(3, 89)
    state[:2, 5:7] = 1
    modes = op.Responses.discard_modes(c, rows, safe, state)
    assert modes.tolist() == [[0, 0, 0], [1, 2, 1], [1, 2, 1]]


def test_fixed_ron_thresholds_and_next_draw_outlook():
    from vlm_rl.envs.mahjong import calculated_hand as calc
    from vlm_rl.envs.mahjong import yaku_distance as yd

    choices = torch.tensor([[[1, 0, 1], [1, 1, 1], [3, 0, 0]]])
    rows = torch.zeros(1, 6, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 2, 2, 3, 3])
    rows[..., yd.MODE] = torch.tensor([yd.RON, yd.TSUMO] * 3)
    rows[..., yd.UNSEEN] = torch.tensor([2, 2, 2, 2, 1, 1])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.POINTS] = torch.tensor([20, 20, 39, 39, 80, 80])
    targets = torch.tensor([[[1, 39 / 80], [1, 80 / 80], [0, 0]]])
    _, threshold = op.Responses.quotes(choices, rows, targets, torch.tensor([[3]]))
    assert threshold[0, :, :, 1].tolist() == [[0, 1, 0, 0, 1], [0, 0, 0, 0, 1], [0] * 5]
    state = torch.zeros(1, 90)
    state[:, 19] = state[:, 5] = 1
    state[:, 55:88] = 1
    local = torch.full((1, 3, 35), -100.0, requires_grad=True)
    with torch.no_grad():
        local[:, :, 1] = 100
    ready = torch.tensor([[0.0, 0.5, 0.25]])
    own, rivals = calc.draw_chances(state, choices, rows, ready, local)
    torch.testing.assert_close(own, torch.tensor([[0.5, 0.5, 0.25]]))
    torch.testing.assert_close(rivals, torch.tensor([[1.0, 0.5, 0.25]]))
    assert not rivals.requires_grad
    state[:, 19] = 0
    assert not any(
        v.any() for v in calc.draw_chances(state, choices, rows, ready, local)
    )


def test_training_riichi_settlement_counts_double_ron_once_and_excludes_nonlearners():
    from collections import Counter

    counts = Counter()
    log = [
        {"seat": 0, "kind": "riichi"},
        {"seat": 1, "kind": "ron"},
        {"seat": 3, "kind": "ron"},
    ]
    wins = [{"from": 0}, {"from": 0}]
    ppo._riichi_settlement(counts, {0: (False, True), 2: (False, False)}, log, wins)
    assert counts["riichi.direct"] == 1 and not counts["riichi.later"]
    log.insert(1, {"seat": 0, "kind": "discard"})
    ppo._riichi_settlement(counts, {0: (True, True)}, log, wins)
    ppo._riichi_settlement(counts, {2: (False, False)}, log, wins)
    assert counts["riichi.first"] == 4 and counts["riichi.first_declared"] == 1
    assert counts["riichi.declared"] == 2
    assert counts["riichi.direct"] == counts["riichi.later"] == 1


def test_draw_quotes_keep_action_and_red_five_identity_with_oracle_stock():
    from vlm_rl.envs.mahjong import calculated_hand as calc
    from vlm_rl.envs.mahjong import vrpo
    from vlm_rl.envs.mahjong import yaku_distance as yd

    state = torch.zeros(2, 90)
    state[0, 19] = 1
    state[:, 54:88] = 1
    state[:, 58:60] = 0
    hands = torch.tensor([[[39, 5], [6, 0], [0, 0]]] * 2)
    stock = vrpo.inventory(state, hands)
    choices = torch.tensor([[[1, 0, 1], [1, 1, 1], [3, 0, 0]]] * 2)
    rows = torch.zeros(2, 6, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 1, 2, 3, 0])
    rows[..., yd.MODE] = torch.tensor(
        [yd.TSUMO, yd.TSUMO, yd.RON, yd.TSUMO, yd.TSUMO, 0]
    )
    rows[..., yd.WAIT] = torch.tensor([5, 39, 5, 39, 6, 0])
    rows[..., yd.UNSEEN] = torch.tensor([3, 1, 3, 1, 4, 0])
    rows[..., yd.KNOWN] = 1
    own, _ = calc.draw_chances(state, choices, rows, None, None)
    hidden = calc.oracle_draw_chances(state, choices, rows, stock, hands)
    torch.testing.assert_close(own[0], torch.tensor([4 / 8, 1 / 8, 4 / 8]))
    torch.testing.assert_close(hidden[0], torch.tensor([2 / 5, 0, 3 / 5]))
    assert not own[1].any() and not hidden[1].any()
    empty = torch.zeros_like(hands)
    torch.testing.assert_close(
        own,
        calc.oracle_draw_chances(
            state, choices, rows, vrpo.inventory(state, empty), empty
        ),
    )


def test_ftt_outcomes_change_actor_only_and_critic_reads_calculated_draws():
    from vlm_rl.envs.mahjong import oracle_forecast as oracle
    from vlm_rl.envs.mahjong import vrpo, wu_table

    from .test_grouped_responses import chi_table

    model = build_policy()
    assert model.oracle_draws and not model.oracle_predictor
    tables = [deal(READY, [31]), chi_table()]
    x = model._inputs([t.observation for t in tables])
    rows = torch.stack(
        [torch.as_tensor(wu_table.Lane.from_table(t)._snap) for t in tables]
    )
    packet = oracle.packet(rows, vrpo.encode_hands(rows))
    packet[0, 1, oracle.MAP : oracle.QUOTES] = 1
    x[17][..., 3] |= 128 | 256
    kw = {"action_values": True, "vector_q": True, "predictions": True}
    act, _, _, q = model((*x, packet), **kw)
    q.sum().backward()
    for head in (
        model.critic_features.actions.draw_encoder.switch,
        model.central.forecast.draw,
        model.critic_calculation.draw,
    ):
        assert head.weight.grad.abs().sum() > 0
    assert model.opponents.responses.future.weight.grad is None
    assert model.actor_outcomes.weight.grad is None
    with torch.no_grad():
        model.actor_outcomes.weight.normal_(std=0.1)
        model.actor_outcome_seats.weight.normal_(std=0.1)
        act, _, _, q = model((*x, packet), **kw)
        model.opponents.responses.future.bias.add_(2)
        changed, _, _, after = model((*x, packet), **kw)
        for a, b in zip(act, changed):
            assert not torch.equal(a, b)
        assert torch.equal(q, after)
        # The supervised final-rank distribution is also private to the actor.
        model.placement_head.readout.bias[3].add_(4)
        ranked, _, _, ranked_q = model((*x, packet), **kw)
        assert not torch.equal(changed, ranked)
        assert torch.equal(after, ranked_q)
        model.critic_calculation.draw.weight.normal_(std=0.1)
        model.central.forecast.draw.weight.normal_(std=0.1)
        model.critic_features.actions.draw_encoder.switch.weight.normal_(std=0.1)
        again, _, _, updated = model((*x, packet), **kw)
        assert torch.equal(ranked, again)
        assert not torch.equal(after, updated)
        prefix = model((*x, packet[:1]), _wu_critic_rows=1, **kw)[-1]
        torch.testing.assert_close(updated[:1], prefix, rtol=1e-5, atol=1e-5)


def test_personal_noten_metrics_use_selected_cut_and_known_later_outcome():
    from vlm_rl.envs.mahjong import yaku_distance as yd

    rows = torch.zeros(7, 3, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 2, 2])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.SHANTEN] = torch.tensor([0, 1, 2])
    rows[3, 2, yd.KNOWN] = 0
    rows[4, 2, yd.SHANTEN] = 0
    chosen = torch.tensor([1, 1, 0, 1, 1, 1, 1])
    labels = torch.full((7, wu_link.WIDTH), -1, dtype=torch.int16)
    labels[:, 1223] = torch.tensor([6, 7, 6, 6, 6, 6, 3])
    labels[:, 1211:1217] = torch.tensor([0, 0, 0, 1, 0, 0])
    labels[1, 1211:1217] = torch.tensor([0, 1, 0, 0, 0, 0])
    labels[5, 1211:1217] = -1
    prob = torch.tensor([0.25, 0.5]).expand(7, 3, 2)
    valid = torch.tensor([True] * 6 + [False])
    meter = Predictions()
    meter.binary("tenpai", torch.zeros(1), torch.ones(1))
    for _ in range(2):
        meter._record_noten(rows, chosen, labels, valid, prob)
    result = meter.report()
    assert result["response_push_noten_later_ron"] == {
        "n": 6,
        "positive": 2,
        "mean_p": 0.5,
        "brier": 0.25,
    }
    assert result["response_push_noten_later_hit"]["positive"] == 0
    hit = result["response_fold_noten_later_hit"]
    assert (hit["n"], hit["positive"], hit["mean_p"]) == (6, 2, 0.25)
    assert result["response_fold_noten_later_ron"]["positive"] == 0
    assert result["response_chi_noten_later_ron"]["n"] == 0


def test_partial_overtake_weights_legal_ron_copies_for_each_rival():
    choices = torch.tensor([[[1, 0, 1], [1, 1, 1]]])
    rows = torch.zeros(1, 5, 232, dtype=torch.long)
    rows[..., yd.PARENT] = torch.tensor([1, 1, 1, 2, 2])
    rows[..., yd.KNOWN] = 1
    rows[..., yd.MODE] = torch.tensor([yd.RON, yd.RON, yd.TSUMO, yd.RON, yd.RON])
    rows[..., yd.UNSEEN] = torch.tensor([3, 1, 3, 3, 1])
    rows[..., yd.POINTS] = torch.tensor([20, 39, 52, 39, 77])
    targets = torch.tensor(
        [[[1, 39 / 80, 52 / 80, 52 / 80], [1, 77 / 80, 80 / 80, 80 / 80], [0, 0, 0, 0]]]
    )
    frac, known, ready = overtake.fractions(rows, targets, 2)
    assert ready.all() and known[0, 0].all()
    assert frac[0, 0, 0].tolist() == [0.25, 0, 1]
    assert frac[0, 1, :, 0].tolist() == [1, 0.25, 0]
    _, gate = op.Responses.quotes(
        choices, rows, targets, torch.zeros(1, 0, dtype=torch.long)
    )
    torch.testing.assert_close(gate[0, :, :2, 1], frac[0, :, :, 0].T)


def test_pair_hands_keep_each_rivals_safety_and_history_private(monkeypatch):
    # A river shared by all four public reads at the very end must not
    # unmask that key for the other private matchup queries.
    model = build_policy("--reader-all-rivers")
    reader = model.opponents.tiles
    assert model.seat_focus and reader.pair_hands
    x = list(model._inputs([deal(READY, [31]).observation]))
    with torch.no_grad():
        x[8] = torch.zeros_like(x[8])
        start = read(model, x)[-1]
        x[8][:, :, 1] = 1
        end = read(model, x)[-1]
        for i in (0, 2):
            torch.testing.assert_close(
                start.matchup_logits[:, i], end.matchup_logits[:, i], rtol=0, atol=0
            )
        assert not torch.equal(start.matchup_logits[:, 1], end.matchup_logits[:, 1])
        monkeypatch.setattr(wu_fast, "fused", lambda x: True)
        fast = read(model, x)[-1]
        torch.testing.assert_close(
            end.matchup_logits, fast.matchup_logits, atol=2e-5, rtol=2e-5
        )
    events = torch.zeros(1, 4, 9, dtype=torch.long)
    events[0, :, 5] = torch.arange(4)
    events[0, :, 6] = 1
    q, k = reader._pair_limits(events, 35, 14)
    mask = (q[:, None] & k[:, None]).any(-1)[0]
    for seat in range(3):
        row = mask[seat]
        assert (mask[3 + 14 * seat : 3 + 14 * (seat + 1)] == row).all()
        assert not row[:35].any() and not row[-4]
        assert not row[185:187].any()  # round and self
        for other in range(3):
            assert row[35 * (other + 1) : 35 * (other + 2)].eq(other != seat).all()
            assert row[140 + other] == (other != seat)
            assert (
                row[143 + 14 * other : 143 + 14 * (other + 1)].eq(other != seat).all()
            )
            assert row[187 + other] == row[-3 + other] == (other != seat)
    assert not build_policy("--no-pair-hands").opponents.tiles.pair_hands


def test_classified_cuts_use_draw_as_baseline_and_prioritize_dama():
    c = torch.tensor([[[1, 0, i] for i in range(1, 6)]])
    rows = torch.zeros(1, 5, 232, dtype=torch.long)
    rows[0, :, 0] = torch.arange(1, 6)
    rows[0, :, 15] = torch.tensor([1, 2, 1, 0, 2])
    rows[0, :, 16] = 1
    safe = torch.zeros(1, 14, 3)
    safe[0, 1:3, 0] = 1
    state = torch.zeros(1, 89)
    state[0, 5] = 1
    drawn = torch.zeros(1, 14)
    drawn[0, 0] = 1
    assert op.Responses.discard_modes(c, rows, safe, state, drawn).tolist() == [
        [1, 2, 2, 3, 0]
    ]


def test_link_draw_amounts_turnaround_and_observed_call():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    cursor = np.zeros((1, 18), np.int32)
    events = np.zeros((5, 113), np.int32)
    y = np.full((5, wu_link.WIDTH), -1, np.int16)
    cursor[0, 0] = 5
    events[:, 0] = np.arange(5)
    events[:, 1] = [1, 0, 1, 1, 1]
    events[:, 2] = [1, 1, 6, 1, 3]
    events[:, 105] = -1
    events[0, 101] = 1
    events[1, 112] = 2
    events[2, 111] = 2
    events[3, 101] = 2
    events[1:4, 17:21] = [0, 1, 2, 3]
    events[4, 21:25] = [1, 0, 2, 3]
    events[4, 5] = 8
    events[4, 26] = 2
    events[4, 107:111] = [40, 80, 20, 20]
    y[:, 1199] = 1
    wu_resident.run(pool, "wu_resolve", 1, cursor, events, y)
    assert y[1, 1223] == 6 and y[1, 1231] == 0
    assert y[1, 1236:1251:3].tolist() == [40, 1, 1, 80, 1]
    assert y[2, 1231:1236].tolist() == [1, 80, -1, -1, 1]
    assert (y[2, 1236:1248] == -1).all()
    assert (y[0, 1248 : wu_link.HAND_RANK] == -1).all()
    assert y[1, wu_link.HAND_RANK] == 1 and y[2, wu_link.HAND_RANK] == 0


def test_riichi_report_reads_conditional_forecasts_for_the_same_tile(capsys):
    from experiments import mahjong_wu_rank_audit as audit
    from vlm_rl.envs.mahjong import wt_batch

    table = deal(READY, [33])
    actions = [
        {
            "index": next(
                i
                for i, c in enumerate(table.choices)
                if c.kind == kind and c.tiles == (table.observation.hand[-1],)
            )
        }
        for kind in ("riichi", "discard")
    ]
    result = {"direct": False, "won": False, "later": False, "delta": 0}
    info = {
        "actions": actions,
        "threat": "closed",
        "opponent": "test",
        "round": 0,
        "trials": [[result, result]],
    }
    with wt_batch.feature_backend("cpu"):
        audit.visibility([(table, info)], build_policy())
    stats = audit.riichi_outcomes([info])["test 전체"]
    assert stats["forecast_n"] == 1
    for name, action in zip(("declare", "hold"), actions, strict=True):
        assert 0 < stats[name + "_draw_p"] == action["self_draw"] < 1
        assert len(action["switch_after_push"]) == 3
        assert stats[name + "_switch_p"] == sum(action["switch_after_push"]) / 3
    assert "상대 직전 밀기 후 수비" in capsys.readouterr().out


def test_ftt_transformer_widths_and_public_faces_from_first_layer(monkeypatch):
    from .test_grouped_responses import chi_table

    model = build_policy()
    reader = model.opponents.tiles
    for stack, depth in (
        ([*model.encoder.layers, *model.actor_decoder.decoder.layers], 6),
        ([*model.critic_encoder.layers, *model.critic_decoder.layers], 4),
        ([*model.public_encoder.layers, *reader.joint_encoder.layers], 4),
    ):
        assert [layer.self_attn.embed_dim for layer in stack] == [192] * depth
        for block in stack:
            assert block.linear1.weight.shape == (384, 192)
            assert block.linear2.weight.shape == (192, 384)
    for decoder in (model.actor_decoder.decoder, model.critic_decoder):
        assert isinstance(decoder.alternatives.project_in, torch.nn.Identity)
        assert isinstance(decoder.alternatives.project_out, torch.nn.Identity)
    assert isinstance(model.public_in, torch.nn.Identity)
    assert isinstance(model.public_out, torch.nn.Identity)
    assert isinstance(reader.bridge, torch.nn.Identity)
    for adapter in (
        model.hand_input.adapt,
        model.critic_inputs.hand_input.adapt,
        model.actor_decoder.decoder.alternatives.board,
        model.actor_decoder.decoder.alternatives.option,
        model.critic_decoder.alternatives.board,
        model.critic_decoder.alternatives.option,
        model.public_inputs.token_input,
        reader.token_input,
        reader.pair_input,
    ):
        assert adapter.mlp[1].weight.shape == adapter.mlp[3].weight.shape == (192, 192)
    table = chi_table()
    table.play(1)
    x = model._inputs([table.observation])
    events = x[1][0, 14:]
    entered = []
    hook = model.public_in.register_forward_hook(lambda m, args, y: entered.append(y))

    # Capture each seat-local first-layer input independently for the
    # gradient check. A chi and the claimed discard have different owners.
    def first(**kwargs):
        return model._public_memory(x[0], x[1], flags=x[5], **kwargs)

    memory, (_, seen, encoded) = first(details=True)
    assert seen.sum().item() == 1
    start = memory.size(1) + 4
    assert encoded.shape == entered[0].shape == (1, start + 4 * 34, 192)
    for kind in (reader.chi, reader.discard):
        i = (events[:, 0] == kind).nonzero()[0, 0]
        owner = events[i, 5].item()
        event, face = 5 + i, start + 34 * owner
        for query, key in ((event, face), (face, event)):
            grad = torch.autograd.grad(
                encoded[0, query, 0], entered[0], retain_graph=True
            )[0]
            assert grad[0, key].abs().sum() > 0
            assert not grad[0, start + 34 * ((owner + 1) % 4)].any()
    # The public memory readout for a hypothetical self discard is all
    # that is needed. Removing three disjoint face groups is equivalent.
    with torch.no_grad():
        self_memory = first(self_only=True)
        assert entered[-1].size(1) == start + 34
        torch.testing.assert_close(self_memory[:, 1], memory[:, 1])
        monkeypatch.setattr(wu_fast, "fused", lambda _: True)
        monkeypatch.setenv("WU_PACKED_QKV", "1")
        torch.testing.assert_close(
            first(self_only=True), self_memory, atol=2e-5, rtol=2e-5
        )
        fast, (_, _, full) = first(details=True)
        torch.testing.assert_close(memory, fast, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(encoded, full, atol=2e-5, rtol=2e-5)
    hook.remove()
    narrow = setup("--ftt-model", "--predictor-width", "128")
    assert narrow["arch"]["reader_width"] == 128
    assert setup("--ftt-model", "--reader-width", "64")["arch"]["reader_width"] == 64


@pytest.mark.parametrize("early", [True, False])
def test_pair_input_mlp_runs_once_before_private_attention(early):
    model = build_policy(*([] if early else ["--no-early-faces"]))
    reader = model.opponents.tiles
    adapter = reader.pair_input
    layers = [p for p in adapter.modules() if isinstance(p, torch.nn.Linear)]
    assert len(layers) == 2
    x = model._inputs([deal(READY, [33]).observation])
    seen = []
    hook = adapter.register_forward_hook(lambda m, args, y: seen.append((args[0], y)))
    try:
        wait = read(model, x)[-1]
    finally:
        hook.remove()
    ((before, after),) = seen
    assert before.shape == (1, 3 + 54, 192)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    wait.matchup_logits.square().mean().backward()
    assert layers[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        layers[-1].weight.normal_(std=0.05)
    # Both forwards must use the same attention path for a bitwise check.
    new = read(model, x)[-1]
    assert not torch.equal(wait.matchup_logits, new.matchup_logits)
    torch.testing.assert_close(
        wait.response_logits, new.response_logits, rtol=0, atol=0
    )


@pytest.mark.parametrize("tail_steps", [None, 1, 3])
def test_merge_old_columns_and_keep_adam_clocks_across_reload(tail_steps):
    from copy import deepcopy

    from experiments.mahjong_wu_adam import SettlementAdam
    from vlm_rl.envs.mahjong import vrpo

    previous = setup("--ftt-model", "--no-rival-settlement", "--no-pair-input-mlp")
    prev = ppo.training_config(build(previous))
    old = mixed.policy_from_config(prev)
    # Recreate the original four independent Linear layers and their actual
    # parameter order. None simulates the run before enabling these inputs.
    for name, (extra, width) in calc.SETTLEMENT_COLUMNS.items():
        if tail_steps is not None:
            parent, attr, _ = extra.rsplit(".", 2)
            setattr(
                old.get_submodule(parent),
                attr,
                torch.nn.Linear(width, old.get_parameter(name).size(0), bias=False),
            )
    if tail_steps is not None:
        prev["rival_settlement"] = previous["rival_settlement"] = True
    prev.pop("pair_input_mlp", None)
    previous.pop("pair_input_mlp", None)
    prior = torch.optim.Adam(old.parameters(), lr=2e-4)
    for step in range(3):
        prior.zero_grad(set_to_none=True)
        for k, (extra, _) in calc.SETTLEMENT_COLUMNS.items():
            p = old.get_parameter(k)
            p.grad = torch.randn_like(p)
            if tail_steps and step < tail_steps:
                p = old.get_parameter(extra)
                p.grad = torch.randn_like(p)
        prior.step()
    saved = {
        "policy": old.state_dict(),
        "config": prev,
        "optimizer": deepcopy(prior.state_dict()),
    }
    if tail_steps:
        # Inference uses the model loader alone, with no resume machinery.
        review = mixed.policy_from_config(prev)
        review.load_state_dict(saved["policy"])
        for k, (extra, n) in calc.SETTLEMENT_COLUMNS.items():
            torch.testing.assert_close(
                review.get_parameter(k)[:, -n:], old.get_parameter(extra)
            )
    config = ppo.training_config(
        build(
            options.settings(
                cli("--ftt-model", "--rival-settlement", "--pair-input-mlp"),
                2,
                previous,
                completed=176,
            )
        )
    )
    assert ppo.compatible_resume(prev, config, completed=176)
    model = mixed.policy_from_config(config)
    ppo.upgrade_opponent_style(model, saved)
    model.load_state_dict(saved["policy"])
    adam = SettlementAdam(model.parameters())
    adam.load_state_dict(saved["optimizer"])
    assert len(adam._columns) == (0 if tail_steps == 3 else 4)
    if tail_steps is None:
        # A newly enabled input starts with empty moments and step zero.
        for name, (extra, width) in calc.SETTLEMENT_COLUMNS.items():
            parent, attr, _ = extra.rsplit(".", 2)
            ext = torch.nn.Linear(width, old.get_parameter(name).size(0), bias=False)
            torch.nn.init.zeros_(ext.weight)
            setattr(old.get_submodule(parent), attr, ext)
            prior.add_param_group({"params": ext.parameters()})
    rates = {"critic_lr": 1.5e-4, "predictor_lr": 1e-4}
    for practice in (False, True):
        prior.zero_grad(set_to_none=True)
        adam.zero_grad(set_to_none=True)
        for name, (extra, n) in calc.SETTLEMENT_COLUMNS.items():
            p = model.get_parameter(name)
            p.grad = torch.randn_like(p)
            old.get_parameter(name).grad = p.grad[:, :-n].contiguous()
            old.get_parameter(extra).grad = p.grad[:, -n:].contiguous()
        vrpo.scheduled_step(model, adam, practice=practice, **rates)()
        vrpo.scheduled_step(old, prior, practice=practice, **rates)()
        for name, (extra, _) in calc.SETTLEMENT_COLUMNS.items():
            joined = model.get_parameter(name)
            parts = [old.get_parameter(k) for k in (name, extra)]
            torch.testing.assert_close(joined, torch.cat(parts, 1))
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    adam.state[joined][key],
                    torch.cat([prior.state[p][key] for p in parts], 1),
                )
        saved = {
            "config": config,
            "policy": model.state_dict(),
            "optimizer": adam.state_dict(),
        }
        assert not set(saved["policy"]).intersection(
            k for k, _ in calc.SETTLEMENT_COLUMNS.values()
        )
        ppo.upgrade_opponent_style(model, saved)
        adam.load_state_dict(deepcopy(saved["optimizer"]))
