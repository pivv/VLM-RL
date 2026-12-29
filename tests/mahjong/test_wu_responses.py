"""The existing seat reader stays blind to the private matchup tokens."""

from types import SimpleNamespace

import numpy as np
import torch

from experiments.mahjong_wu_diagnostics import Predictions
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wu_fast, wu_link, wu_resident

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


def test_private_matchups_start_after_one_layer_and_never_feed_back(monkeypatch):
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
        assert lengths == [4 * 35 + 17 + x[1].size(1) - 14 + 5] * 3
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
    assert meter.report()["response_hold_ron_overtake"]["n"] == 1
    assert meter.report()["response_reach_hit_overtaken"]["n"] == 1
    assert not duel.grad[0, 1:, 0, 2].any()


def test_upgrade_preserves_decision_and_adam_state():
    old = setup("--ftt-model", "--no-opponent-style", "--no-meld-visibility")
    new = options.settings(
        cli("--ftt-model", "--opponent-style", "--meld-visibility"),
        2,
        old,
        completed=176,
    )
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
    from vlm_rl.envs.mahjong import overtake
    from vlm_rl.envs.mahjong import yaku_distance as yd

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
