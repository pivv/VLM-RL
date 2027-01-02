"""Public interaction labels, information boundary and placement migration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_recovery as recovery
from experiments import mahjong_wu_evaluation as evaluation
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_adam import SettlementAdam
from experiments.mahjong_wu_diagnostics import Predictions
from experiments.mahjong_wu_fork import fork
from experiments.run_storage import digest, write_json
from vlm_rl.envs.mahjong import calculated_hand as calc
from vlm_rl.envs.mahjong import (
    decision_tokens,
    opponents,
    placement,
    vrpo,
    wu_fast,
    wu_interaction,
    wu_link,
    wu_resident,
)

from .test_wu_ftt import build, cli, mixed, options, ppo, setup
from .test_wu_responses import READY, build_policy, deal, read


def sample(*switches):
    model = build_policy("--public-interaction", *switches)
    x = model._inputs([deal(READY, [31]).observation, deal(READY, [33]).observation])
    return model, x


@torch.no_grad()
def test_public_output_and_actor_seats(monkeypatch):
    model, x = sample()
    assert not hasattr(model.opponents, "responses")
    assert getattr(model.opponents.tiles, "matchup", None) is None
    seen = []
    model.actor_interaction.register_forward_pre_hook(
        lambda m, args: seen.append(args[0])
    )
    reader = model.opponents.tiles.interaction
    # Even after training the additional layer must not read the hand.
    reader.layer.self_attn.out_proj.weight.normal_(std=0.1)
    x = tuple(x)  # discard the preview computed before changing the weights
    first = read(model, x)[-1]
    assert first.dora.shape == (2, 4, 24)
    assert first.interaction.shape == (2, 4, 5, 69)
    assert first.matchup_logits is None
    fields, release = wu_interaction.probabilities(first.interaction)
    torch.testing.assert_close(seen[0][..., 1:], fields.flatten(2))
    assert release.shape == (2, 4, 5, 34)
    x[1][:, :14, 1] = x[1][:, :14, 1].roll(2, 1)
    x[0][:, 20:88] = 0
    again = read(model, x)[-1]
    torch.testing.assert_close(first.dora, again.dora, atol=0, rtol=0)
    torch.testing.assert_close(first.interaction, again.interaction, atol=0, rtol=0)
    monkeypatch.setattr(wu_fast, "fused", lambda _: True)
    fast = read(model, x)[-1]
    torch.testing.assert_close(
        first.interaction, fast.interaction, atol=3e-5, rtol=3e-5
    )


def test_observed_scene_only_and_independent_ppo_gradient():
    model, x = sample()
    logits, _, pred, public, counts, profile = read(model, x)
    linked = torch.full((2, wu_link.WIDTH), -1, dtype=torch.int16)
    linked[0, wu_link.HIDDEN_DORA] = torch.tensor([0, 33, 0, 0])
    linked[0, :820] = 0
    linked[0, wu_link.INTERACTION] = 1
    y = linked[0, wu_link.INTERACTION + 1 :].view(4, 24)
    y[:, :6] = torch.tensor([2, 0, -1, 34, 34, 34])
    y[0, 3] = 29
    y[2, 6:12] = torch.tensor([2, 1, 1, 80, 1, 0])
    z = profile.interaction
    z.retain_grad()
    parts = opponents.losses(
        pred,
        None,
        public_logits=public,
        count_logits=counts,
        profiles=profile,
        linked=linked,
        ron_safety=x[8],
    )
    (parts["hidden_dora"] + parts["red_owner"]).backward(retain_graph=True)
    assert model.opponents.dora.bonus.weight.grad.abs().sum() > 0
    assert model.opponents.dora.red.weight.grad.abs().sum() > 0
    assert model.opponents.tiles.count.weight.grad is None
    assert model.opponents.tiles.face.weight.grad.abs().sum() > 0
    costs = [v for k, v in parts.items() if k.startswith("interaction_")]
    assert len(costs) == 10
    sum(costs).backward(retain_graph=True)
    assert not z.grad[1].any() and not z.grad[0, :, [0, 2, 3, 4]].any()
    assert z.grad[0, 0, 1, wu_interaction.FIELDS + 29] < 0
    assert z.grad[0, 2, 1, wu_interaction.SEAT + 6] < 0
    assert model.opponents.tiles.interaction.release[-1].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    logits[0, 0].backward()
    assert model.actor_interaction.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.opponents.tiles.interaction.parameters())
    meter = Predictions()
    meter.add(
        (pred, public, counts, profile),
        linked,
        None,
        x,
        torch.zeros(2, dtype=torch.long),
    )
    scores = meter.report()
    assert scores["held_count"]["n"] == 3 * 34
    assert "wait_whole_ryanmen" in scores and "wait_pos_river" in scores
    for key in ("rival_hidden_dora", "rival_count_dora", "rival_hidden_red"):
        assert scores[key]["n"] == 3 and scores[key]["mean_y"] == pytest.approx(1 / 3)
    assert scores["interaction_release"]["n"] == 4 * 34
    assert scores["interaction_release"]["positive"] == 1
    assert scores["interaction_fold"]["positive"] == 1


def test_placement_reads_the_same_public_scenario_for_all_four_seats():
    choices = torch.tensor([[[1, 0], [1, 1], [1, -1], [2, 0], [3, 0], [4, 0], [5, 0]]])
    fields = torch.arange(20).reshape(1, 4, 5, 1)
    actual = wu_interaction.placement(fields, choices)
    assert actual[0, :, 0].tolist() == [0, 1, 0, 0, 2, 3, 4]
    assert actual[0, 2].tolist() == [0, 5, 10, 15]


def test_native_held_release_physical_copy_and_direction():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    cursor = np.zeros((1, 18), np.int32)
    events = np.zeros((7, 113), np.int32)
    cursor[0, 0] = len(events)
    events[:, 0] = np.arange(len(events))
    events[:, 1] = [0, 3, 0, 0, 0, 0, 2]
    events[:, 2] = [1, 2, 1, 1, 1, 1, 4]
    events[:, 3] = [20, 17, 8, 5, 33, 9, 0]
    events[-1, 5] = 8
    events[-1, 105] = 0
    events[-1, 27] = 1
    events[-1, 109] = 39
    events[2, 103] = 2
    events[1, 17:21] = [0, 1, 2, 3]
    events[-1, 13:17] = [3, 0, 1, 2]
    events[-1, 21:25] = [2, 1, 0, 3]
    truth = np.full((len(events), wu_link.WIDTH), -1, np.int16)
    truth[1, wu_link.INTERACTION] = 1
    row = truth[1, wu_link.INTERACTION + 1 :].reshape(4, -1)
    row[:, :9] = 0
    row[1, 0] = (1 << 4) | (1 << 8) | (1 << 9)
    row[1, 2] = 1 << 1
    wu_resident.run(pool, "wu_resolve", 1, cursor, events, truth)
    # Source 0 is at offset 1 from seat 3. Tile 5 shares a face with tile 4,
    # but it was not in the hand. Tile 9 is discarded after the horizon.
    assert truth[1, wu_link.RIVAL_FINAL].tolist() == [3, 0, 1]
    assert truth[1, wu_link.RIVAL_HAND].tolist() == [2, 1, 0]
    assert row[1, 3:6].tolist() == [2, 34, 8]
    assert row[1, 12:17].tolist() == [2, 1, 1, 39, 1]
    assert row[2, 6] == -1


@pytest.mark.parametrize(
    "public,actor_rank", [(False, False), (False, True), (True, True)]
)
def test_fork_recovery_and_optimizer(tmp_path, public, actor_rank):
    args = ("--public-interaction", "--no-actor-placement") if public else ()
    run = setup("--ftt-model", *args)
    cfg = ppo.training_config(build(run))
    old = mixed.policy_from_config(cfg)
    with torch.no_grad():
        if not public:
            old.actor_style.weight[:, -1].fill_(1.25)
    adam = SettlementAdam(old.parameters())
    for name, p in old.named_parameters():
        if name in (
            "actor_passage.weight",
            "placement_option.weight",
            "placement_head.readout.weight",
            "actor_decoder.forecast.project.weight",
        ) or name.startswith("critic_encoder.layers.0."):
            p.grad = torch.ones_like(p)
    adam.step()
    src, dst = tmp_path / "placement", tmp_path / "public"
    src.mkdir()
    (src / "fleet").touch()
    (src / "metrics.jsonl").write_text('{"iteration":1}\n{"iteration":2}\n')
    write_json(src / "run.json", run)
    (src / "grp.pt").write_bytes(b"committed")
    saved = {
        "config": cfg,
        "iteration": 1,
        "policy": old.state_dict(),
        "optimizer": adam.state_dict(),
        "self_grp": {"active": {"file": "grp.pt", "sha256": digest(src / "grp.pt")}},
    }
    recovery.commit(src, saved, False)
    (src / "grp.pt").write_bytes(b"later")
    fork(src, dst, actor_placement=actor_rank)
    assert (src / "grp.pt").read_bytes() == b"later"
    assert (dst / "grp.pt").read_bytes() == b"committed"
    with pytest.raises(ValueError):
        fork(src, dst)
    meta = review.read(dst / "run.json")
    settings = options.settings(
        cli("--critic-mode", "vrpo", "--practice-pack", "4", "--ftt-model"),
        2,
        meta,
        completed=1,
    )
    new_cfg = ppo.training_config(build(settings))
    new_cfg["out"] = str(dst)
    state = recovery.recover(dst)
    assert ppo.compatible_resume(state["config"], new_cfg, completed=1)
    assert len((dst / "metrics.jsonl").read_text().splitlines()) == 1
    assert evaluation.plan_for_run(meta, dst)[0].model == "fork-original.pt"
    assert mixed.load(dst / "models" / "fork-original.pt").public_interaction == public
    new = mixed.policy_from_config(new_cfg)
    ppo.upgrade_opponent_style(new, state)
    new.load_state_dict(state["policy"])
    opt = SettlementAdam(new.parameters())
    opt.load_state_dict(state["optimizer"])
    assert new.actor_placement == actor_rank
    if actor_rank:
        assert not hasattr(new, "placement_option")
        assert new.placement_head.readout.weight not in opt.state
        name = "actor_decoder.forecast.project.weight"
        original = dict(old.named_parameters())[name]
        p = dict(new.named_parameters())[name]
        left = calc.INPUTS + placement.WIDTH
        for a, b in (
            (p, original),
            (opt.state[p]["exp_avg"], adam.state[original]["exp_avg"]),
        ):
            torch.testing.assert_close(
                a, torch.cat((b[:, :left], b[:, left + 10 :]), 1)
            )
        if public:
            torch.testing.assert_close(
                new.actor_passage.weight, old.actor_passage.weight
            )
            torch.testing.assert_close(
                new.actor_interaction.weight, old.actor_interaction.weight
            )
        p.grad = torch.ones_like(p)
        opt.step()
        return
    assert not new.actor_interaction.weight[:, 1:].detach().any()
    torch.testing.assert_close(
        new.actor_interaction.weight[:, 0], old.actor_style.weight[:, -1]
    )
    for key, size in (
        ("actor_passage.weight", 36),
        ("placement_option.weight", calc.placement_width(0)),
        ("critic_encoder.layers.0.linear1.weight", 192),
    ):
        original = dict(old.named_parameters())[key]
        p = dict(new.named_parameters())[key]
        torch.testing.assert_close(p[:, :size], original[:, :size])
        assert not p[:, size:].any()
        torch.testing.assert_close(
            opt.state[p]["exp_avg"][:, :size], adam.state[original]["exp_avg"][:, :size]
        )
        assert not opt.state[p]["exp_avg"][:, size:].any()
        p.grad = torch.ones_like(p)
    opt.step()


def test_arena_uses_opposite_directions_and_both_scenarios():
    z = torch.zeros(2, 4, 5, 69)
    for j in range(1, 4):
        z[:, 0, 0, wu_interaction.SEAT + (j - 1) * 10 + 6] = j
        z[:, j, 1, wu_interaction.SEAT + (3 - j) * 10 + 6] = -j
        z[:, j, 1, wu_interaction.SEAT + (3 - j) * 10 + 5] = j / 2
    outcome = wu_interaction.arena_responses(z)
    assert outcome.shape == (2, 3, 2, 3)
    labels = torch.arange(1, 4, dtype=torch.float)
    torch.testing.assert_close(outcome[0, :, 0, 0], labels.sigmoid())
    torch.testing.assert_close(outcome[1, :, 1, 1], (-labels).sigmoid())
    torch.testing.assert_close(outcome[0, :, 1, 2], (labels / 2).sigmoid())
    reached = torch.tensor([[True, False, False], [False, False, False]])
    z[0, :, 1, 3] = torch.arange(4)
    values, draw, rivals, switches = wu_interaction.riichi_audit(z, reached)
    torch.testing.assert_close(values[..., :2], outcome[..., :2])
    assert values[0, 0, 1, 4] == 1 and switches[0, 0, 1] == 0
    torch.testing.assert_close(switches[1], outcome[1, ..., 2])
    torch.testing.assert_close(rivals[0, :, 1], labels.sigmoid())
    assert draw[0, 1] == 0.5


def test_native_declaration_deals_in_before_a_reply():
    pool = SimpleNamespace(cuda=False, states=np.zeros((2, 800), np.int32))
    cursor = np.zeros((1, 18), np.int32)
    cursor[0, 0] = 2
    events = np.zeros((2, 113), np.int32)
    events[1, 0] = 1
    events[1, 1] = 1
    events[:, 2] = [2, 4]
    events[-1, 5] = 8
    events[-1, 105] = 0
    events[-1, 26] = 1
    truth = np.full((len(events), wu_link.WIDTH), -1, np.int16)
    truth[0, wu_link.INTERACTION] = 1
    wu_resident.run(pool, "wu_resolve", 1, cursor, events, truth)
    assert truth[0, wu_link.INTERACTION] == -1


@pytest.mark.parametrize("joint", [False, True])
def test_actor_rank_output_uses_action_rows_and_trains_only_actor(joint):
    model, x = sample() if joint else sample("--no-joint-ranks")
    assert model.joint_ranks is joint
    assert model.actor_placement
    assert model.placement_head.readout.weight.shape == (32, 192)
    assert not hasattr(model, "placement_state")
    assert not hasattr(model, "placement_option")
    logs = []
    with model.placement_head.register_forward_hook(lambda *args: logs.append(1)):
        usual = model(x, actor_only=True)[0]
        assert not logs
        logits, _, forecast = model(x, actor_only=True, forecast_predictions=True)
        assert len(logs) == 1
    torch.testing.assert_close(logits, usual)
    torch.testing.assert_close(
        model(x, observer_only=True)[-1].rank_logits, forecast.rank_logits
    )
    assert not forecast.placement_features.requires_grad
    valid = x[2][..., 0] > 0
    assert not forecast.placement_features[~valid].any()
    for start, scores in ((9, forecast.rank_logits), (15, forecast.hand_rank_logits)):
        torch.testing.assert_close(
            forecast.placement_features[..., start : start + 4][valid],
            scores[valid].softmax(-1),
        )
    assert forecast.rival_rank_logits.shape == (*valid.shape, 3, 2, 4)
    linked = torch.full((2, wu_link.WIDTH), -1, dtype=torch.int16)
    linked[:, wu_link.RIVAL_FINAL] = torch.tensor([[1, 0, 3], [2, 3, 0]])
    linked[:, wu_link.RIVAL_HAND] = torch.tensor([[2, 1, 0], [2, 3, 1]])
    loss, metrics = placement.dual_loss(
        forecast,
        torch.tensor([0, 0]),
        torch.tensor([2, 1]),
        torch.tensor([3, 0]),
        None,
        linked,
        None,
        (),
    )
    for when in ("hand", "final"):
        mean = sum(metrics[f"seat{i}_{when}_rank_nll"] for i in (1, 2, 3)) / 3
        torch.testing.assert_close(metrics[f"rival_{when}_rank_nll"], mean)
    if joint:
        orders = forecast.rank_order_logits
        assert orders.shape == (*valid.shape, 2, 24)
        for i, (name, own, labels) in enumerate(
            (
                ("final", forecast.rank_logits, [(3, 2, 1, 4), (2, 3, 4, 1)]),
                ("hand", forecast.hand_rank_logits, [(4, 3, 2, 1), (1, 3, 4, 2)]),
            )
        ):
            all_seats = torch.cat(
                (own.unsqueeze(2), forecast.rival_rank_logits[..., i, :]), 2
            )
            sums = all_seats.softmax(-1).sum(-2)
            torch.testing.assert_close(sums, torch.ones_like(sums))
            targets = torch.tensor([placement.ORDERS.index(row) for row in labels])
            expected = torch.nn.functional.cross_entropy(orders[:, 0, i], targets)
            torch.testing.assert_close(metrics[f"order_{name}_rank_nll"], expected)
        torch.testing.assert_close(
            loss, (metrics["order_hand_rank_nll"] + metrics["order_final_rank_nll"]) / 2
        )
    else:
        assert forecast.rank_order_logits is None
        torch.testing.assert_close(
            loss, sum(v for k, v in metrics.items() if not k.startswith("seat")) / 4
        )
    loss.backward()
    assert model.placement_head.readout.weight.grad.abs().sum(1).gt(0).all()
    assert model.placement_head.readout.weight.grad.abs().sum() > 0
    assert model.encoder.layers[0].linear1.weight.grad.abs().sum() > 0
    for name, param in model.named_parameters():
        if name.startswith("critic") or vrpo._opponent_predictor(name):
            assert param.grad is None, name
    with torch.no_grad():
        model.placement_head.readout.bias[0] += 20
        changed, _, other = model(x, actor_only=True, forecast_predictions=True)
        torch.testing.assert_close(changed, usual)
        assert not torch.equal(other.placement_features, forecast.placement_features)


def test_matching_discard_and_declaration_use_distinct_final_tokens():
    choices = torch.tensor([[[1, -1, 3], [1, 1, 3], [3, 0, 1], [2, 0, 0]]])
    encoded = torch.arange(19).reshape(1, 19, 1)
    assert decision_tokens.action_rows(encoded, choices).flatten().tolist() == [
        3,
        16,
        17,
        18,
    ]


@torch.inference_mode()
def test_draw_audit_recalculates_previews_and_restores_actor(monkeypatch):
    from experiments import mahjong_wu_draw_gate as audit

    model = build_policy("--public-interaction", "--public-latent")
    views = [deal(READY, [31]).observation]
    view = views[0]
    gate = model.actions.draw_encoder
    normal = model.action_logits(views)
    selected = audit.choose_greedy(view.choices, normal[0], model)
    choice = view.choices[selected]
    move = {
        "seat": view.seat,
        "forced": False,
        "index": selected,
        "action": [choice.kind, *choice.tiles],
    }
    monkeypatch.setattr(audit, "read_game", lambda job: ({"moves": [move]}, [True] * 4))
    monkeypatch.setattr(audit, "replay_views", lambda data, moves: views)
    updates = []
    with gate.register_forward_hook(lambda *args: updates.append(1)):
        result = audit.evaluate([None], model, 1)
    assert len(updates) >= 6  # preview and actual decision in all three conditions
    assert result["전체"]["reproduced"] == 1
    assert result["리치 기회"]["tv"] > 0
    assert result["리치 기회"]["masked_tv"] > 0
    torch.testing.assert_close(model.action_logits(views), normal)


def test_latent_channels_and_detached_actor(monkeypatch):
    m = build_policy("--public-interaction", "--public-latent")
    x = tuple(m._inputs([deal(READY, [31]).observation, deal(READY, [33]).observation]))
    assert m.actor_table.prediction is m.actor_wait is m.opponents.advice is None
    assert m.actor_decision.in_features == m.critic_decision.in_features
    assert m.actor_table.faces.in_features == m.critic_table.faces.in_features
    seen = []
    with m.actor_latent.register_forward_hook(
        lambda _, args, out: seen.append((args, out))
    ):
        scores, _, *pred = read(m, x)
    (latent, suits), delta = seen[0]
    history, seats, faces, back = latent
    assert seats.shape == (2, 4, 192)
    assert history.size(1) == x[1].size(1) - 14 + 5
    assert delta.size(1) == history.size(1) + 34
    assert all(not a.requires_grad for a in latent)
    # The same physical tile can have different indices in the two networks.
    for i in range(2):
        for f in (0, 10, 26, 31):
            tile = back[i, suits.faces[i, f]]
            hidden = torch.nn.functional.layer_norm(faces[i, :, tile], (192,))
            torch.testing.assert_close(
                delta[i, -34 + f], m.actor_latent.faces(hidden.flatten())
            )
    scores[x[2][..., 0] > 0].square().sum().backward()
    for param in m.actor_latent.parameters():
        assert param.grad.abs().sum() > 0
    gate = m.actions.draw_encoder
    assert gate.project.weight.grad[:, :3].norm() > 0
    assert gate.query.weight.grad[:-1].norm() > 0
    for name, param in m.named_parameters():
        if vrpo._opponent_predictor(name):
            assert param.grad is None, name
    with torch.no_grad():
        scores, _, *pred = read(m, x)
        # Only final classifiers change. Their explicit values must not reach the Actor.
        for layer in (
            m.opponents.tiles.interaction.seat,
            m.opponents.tiles.interaction.release[-1],
            m.opponents.tiles.count,
            m.opponents.ready_wait,
            m.calibration,
            m.player_forecast.future,
        ):
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.add_(2)
        again, _, *changed = read(m, x)
        assert not torch.equal(pred[-1].interaction, changed[-1].interaction)
        torch.testing.assert_close(scores, again, rtol=0, atol=0)
        monkeypatch.setattr(wu_fast, "fused", lambda _: True)
        torch.testing.assert_close(read(m, x)[0], again, atol=1e-5, rtol=1e-5)
        monkeypatch.undo()
        for param in m.actor_latent.parameters():
            param.zero_()
        assert not torch.equal(read(m, x)[0], again)


@pytest.mark.parametrize("actor_rank", [False, True])
def test_fork_interaction_to_latent_freezes_placement(
    tmp_path, actor_rank, monkeypatch
):
    from experiments import mahjong_wu
    from vlm_rl.envs.mahjong import wu_latent

    src, public, dst = (tmp_path / d for d in ("placement", "interaction", "latent"))
    run = setup("--ftt-model")
    cfg = ppo.training_config(build(run))
    old = mixed.policy_from_config(cfg)
    adam = SettlementAdam(old.parameters())
    for name, p in old.named_parameters():
        if name in (
            "actor_passage.weight",
            "actor_decoder.forecast.project.weight",
            "actor_table.river.weight",
        ):
            p.grad = torch.randn_like(p)
    adam.step()
    src.mkdir()
    (src / "fleet").touch()
    (src / "metrics.jsonl").write_text('{"iteration":1}\n')
    write_json(src / "run.json", run)
    recovery.commit(
        src,
        {
            "config": cfg,
            "iteration": 1,
            "policy": old.state_dict(),
            "optimizer": adam.state_dict(),
        },
        False,
    )
    fork(src, public, actor_placement=actor_rank)
    control = tmp_path / "control"
    fork(public, dst, public_latent=True, placement_source=src, control_out=control)
    meta = review.read(dst / "run.json")
    reference = review.read(control / "run.json")
    assert reference["fork"] == meta["fork"]
    assert meta["fork"]["parent"] == review.read(public / "run.json")["fork"]
    assert reference["actor_placement"] and not reference["public_latent"]
    assert (
        digest(control / "models/placement.pt") == meta["fork"]["placement"]["sha256"]
    )
    assert evaluation.plan_for_run(reference, control) == evaluation.plan_for_run(
        meta, dst
    )
    base = recovery.recover(control)
    assert base["config"]["out"] == str(control)
    assert not base["config"].get("public_latent")
    base_model = mixed.policy_from_config(base["config"])
    base_model.load_state_dict(base["policy"], strict=True)
    assert base_model.actor_placement and not base_model.public_latent
    if actor_rank:
        initial = recovery.recover(public)
        torch.testing.assert_close(base["policy"], initial["policy"])
        torch.testing.assert_close(base["optimizer"], initial["optimizer"])
    frozen = dst / "models" / "placement.pt"
    assert meta["fork"]["placement"]["sha256"] == digest(frozen)
    assert meta["fork"]["placement"]["step"] == 1
    assert not mixed.load(frozen).public_interaction
    assert mixed.load(dst / "models" / "fork-original.pt").public_interaction
    plan = evaluation.plan_for_run(meta, dst)
    assert plan[0].pairs == () and len(plan) > 1
    assert any("placement" in dict(stage.pairs) for stage in plan)
    for stage in plan:
        pairs = dict(stage.pairs)
        if "previous" in pairs:
            assert pairs["placement"] == pairs["previous"]
    settings = options.settings(
        cli("--critic-mode", "vrpo", "--practice-pack", "4", "--ftt-model"),
        2,
        meta,
        completed=1,
    )
    new_cfg = ppo.training_config(build(settings))
    new_cfg["out"] = str(dst)
    saved = recovery.recover(dst)
    assert ppo.compatible_resume(saved["config"], new_cfg, completed=1)
    m = mixed.policy_from_config(new_cfg)
    assert m.actor_placement and m.public_latent
    if actor_rank:
        for parent, mode in ((control, "prob"), (dst, "latent")):
            hybrid = tmp_path / f"hybrid-{mode}"
            fork(parent, hybrid, hybrid=True)
            branch = review.read(hybrid / "run.json")
            assert branch["fork"]["input"] == mode
            assert branch["fork"]["placement"]["sha256"] == digest(
                hybrid / "models/placement.pt"
            )
            assert evaluation.plan_for_run(branch, hybrid) == plan
            restored = options.settings(
                cli("--critic-mode", "vrpo", "--practice-pack", "4", "--ftt-model"),
                2,
                branch,
                completed=1,
            )
            resumed = ppo.training_config(build(restored))
            resumed["out"] = str(hybrid)
            snapshot = recovery.recover(hybrid)
            assert ppo.compatible_resume(snapshot["config"], resumed, completed=1)
            combined = mixed.policy_from_config(resumed)
            assert combined.public_hybrid and combined.actor_placement
            combined.load_state_dict(snapshot["policy"], strict=True)
    torch.testing.assert_close(
        saved["policy"]["placement_head.readout.weight"],
        base["policy"]["placement_head.readout.weight"],
    )
    ppo.upgrade_opponent_style(m, saved)
    m.load_state_dict(saved["policy"], strict=True)
    opt = SettlementAdam(m.parameters())
    opt.load_state_dict(saved["optimizer"])
    for name, p in m.named_parameters():
        if name in ("actor_passage.weight", "actor_table.river.weight"):
            prior = dict(old.named_parameters())[name]
            for a, b in (
                (p, prior),
                (opt.state[p]["exp_avg"], adam.state[prior]["exp_avg"]),
            ):
                torch.testing.assert_close(
                    a, b if name == "actor_passage.weight" else b[:, :29]
                )
            assert "settlement_clock" not in opt.state[p]
        assert not name.startswith(wu_latent.DROPPED)
        if p in opt.state:
            assert opt.state[p]["exp_avg"].shape == p.shape
            p.grad = torch.ones_like(p)
    opt.step()

    # Starting the control later must not follow any of the three latest pointers.
    for folder in (public, dst, src):
        write_json(folder / "commit-0002.json", {"step": 2})
    write_json(dst / "arena-options.json", {"suite": "standard"})
    late = tmp_path / "late"
    monkeypatch.setattr(
        "sys.argv",
        ["wu", "fork-interaction", "--control-for", str(dst), "--out", str(late)],
    )
    mahjong_wu.main()
    assert review.read(late / "run.json")["fork"] == meta["fork"]
    assert review.read(late / "arena-options.json") == {"suite": "standard"}
    assert digest(late / "models/placement.pt") == meta["fork"]["placement"]["sha256"]
    delayed = recovery.recover(late)
    assert delayed["config"] == dict(base["config"], out=str(late))
    torch.testing.assert_close(delayed["policy"], base["policy"], rtol=0, atol=0)
    torch.testing.assert_close(delayed["optimizer"], base["optimizer"], rtol=0, atol=0)
    assert review.read(dst / "run.json") == meta
    with pytest.raises(ValueError, match="new output"):
        fork(None, late, control_for=dst)
    pointer = public / "commit-0001.json"
    write_json(pointer, dict(review.read(pointer), sha256="bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        fork(None, tmp_path / "bad", control_for=dst)
    assert not (tmp_path / "bad").exists()


@torch.no_grad()
def test_latent_preview_reuses_history_and_matches_recomputation():
    from experiments.mahjong_parallel import View
    from vlm_rl.envs.mahjong import preview_reuse
    from vlm_rl.envs.mahjong.wt_batch import encode_batch

    from .test_preview_reuse import views

    m = build_policy("--public-interaction", "--public-latent")
    x = m._inputs(encode_batch(View(m), views(0) + views(1)))
    assert isinstance(x, preview_reuse.Inputs)
    cached = m(x, predictions=True, action_values=True)
    torch.testing.assert_close(
        cached, m(tuple(x), predictions=True, action_values=True)
    )


@pytest.mark.parametrize("parent", ["prob", "latent"])
def test_hybrid_fork_keeps_parent_outputs_and_trains_both_inputs(tmp_path, parent):
    from unittest.mock import patch

    from experiments.mahjong_wu_fork import convert

    from .test_preview_reuse import views

    flags = ["--public-interaction", "--actor-placement"]
    if parent == "latent":
        flags.append("--public-latent")
    cfg = ppo.training_config(build(setup("--ftt-model", *flags)))
    model = mixed.policy_from_config(cfg).eval()
    # Exercise independent greedy previews on a unique riichi cut.
    obs = [deal(READY, [30]).observation, *views(0)[:-1], *views(1)]
    optimizer = SettlementAdam(model.parameters())
    # Exercise retained columns and emulate the older two-column draw switches.
    for key, p in model.named_parameters():
        if key.startswith(
            (
                "actor_decision.",
                "actor_table.river.",
                "actor_passage.",
                "actor_latent.",
                "actor_interaction.",
                "actions.outcomes.belief.",
                "actions.outcomes.extra.",
            )
        ) or key.endswith(".draw_encoder.switch.weight"):
            p.grad = torch.randn_like(p)
    optimizer.step()
    saved = {
        "config": cfg,
        "optimizer": optimizer.state_dict(),
        "policy": model.state_dict(),
    }
    for i, (key, p) in enumerate(model.named_parameters()):
        if key.endswith(".draw_encoder.switch.weight"):
            p.data[:, 2:].zero_()
            saved["policy"][key] = p.detach()[:, :2].clone()
            for k in ("exp_avg", "exp_avg_sq"):
                saved["optimizer"]["state"][i][k] = saved["optimizer"]["state"][i][k][
                    :, :2
                ]
    with torch.no_grad():
        before = model(model._inputs(obs), predictions=True, action_values=True)
    convert(saved, tmp_path, hybrid=True)
    child = mixed.policy_from_config(saved["config"]).eval()
    child.load_state_dict(saved["policy"], strict=True)
    assert child.public_hybrid and child.public_latent and not child.latent_only
    assert child.actor_interaction and child.actor_latent
    opt = SettlementAdam(child.parameters())
    opt.load_state_dict(saved["optimizer"])
    for param, state in opt.state.items():
        assert state["exp_avg"].shape == param.shape == state["exp_avg_sq"].shape
    old = model.actions.outcomes
    new = child.actions.outcomes
    if parent == "latent":
        torch.testing.assert_close(
            new.extra.weight[:, -3:],
            old.extra.weight[:, -3:] + old.belief.weight[:, :3],
        )
        for prev, now in (
            (old.belief.weight, new.belief.weight),
            *(
                (optimizer.state[old.belief.weight][k], opt.state[new.belief.weight][k])
                for k in ("exp_avg", "exp_avg_sq")
            ),
        ):
            assert not now[:, :5].count_nonzero()
            torch.testing.assert_close(now[:, 5:], prev[:, 3:])
    else:
        torch.testing.assert_close(new.extra.weight, old.extra.weight)
        torch.testing.assert_close(new.belief.weight, old.belief.weight)
    inputs = child._inputs(obs)
    after = child(inputs, predictions=True, action_values=True)
    torch.testing.assert_close(after, before, rtol=2e-5, atol=2e-5)
    # Drawing another white dragon gives a tied hand cut and tsumogiri.
    # Compare the preview logits before argmax, then replay the same proposed
    # cut in both policies so rounding cannot change the second-stage input.
    tied = [deal(READY, [31]).observation]
    with torch.no_grad():
        with patch.object(model, "preview_choices", wraps=model.preview_choices) as a:
            replay = tuple(model._inputs(tied))
        with patch.object(child, "preview_choices", wraps=child.preview_choices) as b:
            child._inputs(tied)
        torch.testing.assert_close(
            a.call_args.args[1], b.call_args.args[1], rtol=2e-5, atol=2e-5
        )
        torch.testing.assert_close(
            child(replay, predictions=True, action_values=True),
            model(replay, predictions=True, action_values=True),
            rtol=2e-5,
            atol=2e-5,
        )
    logits = read(child, tuple(inputs))[0]
    logits[inputs[2][..., 0] > 0].square().sum().backward()
    for layer in (
        child.actor_latent.faces,
        child.actor_interaction,
        child.actor_table.prediction,
    ):
        if parent == "latent" and layer is child.actor_table.prediction:
            continue
        assert layer.weight.grad.abs().sum() > 0
    for key, param in child.named_parameters():
        if vrpo._opponent_predictor(key):
            assert param.grad is None, key
    assert child.actions.draw_encoder.switch.weight.grad[:, 2:].abs().sum() > 0
    opt.step()


@pytest.mark.parametrize(
    "switches", [(), ("--public-latent",), ("--public-latent", "--public-hybrid")]
)
def test_all_seat_rank_resume_keeps_actor_and_adam_history(switches):
    run = setup("--ftt-model", "--public-interaction", "--no-all-seat-ranks", *switches)
    run.pop("all_seat_ranks")
    before = ppo.training_config(build(run))
    assert "all_seat_ranks" not in before
    old = mixed.policy_from_config(before).eval()
    head = old.placement_head.readout
    assert head.out_features == 8
    opt = SettlementAdam(old.parameters(), lr=0.001)
    for _ in range(3):
        for p in head.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
    saved = {
        "config": before,
        "policy": old.state_dict(),
        "optimizer": deepcopy(opt.state_dict()),
    }
    after = options.settings(cli("--ftt-model"), 2, run, completed=399)
    cfg = ppo.training_config(build(after))
    assert cfg["all_seat_ranks"] and ppo.compatible_resume(before, cfg, completed=399)
    model = mixed.policy_from_config(cfg).eval()
    ppo.upgrade_opponent_style(model, saved)
    model.load_state_dict(saved["policy"])
    migrated = SettlementAdam(model.parameters(), lr=0.001)
    migrated.load_state_dict(saved["optimizer"])
    updated = model.placement_head.readout
    for a, b in zip(head.parameters(), updated.parameters(), strict=True):
        torch.testing.assert_close(a, b[:8])
        assert not b[8:].any()
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(opt.state[a][key], migrated.state[b][key][:8])
            assert not migrated.state[b][key][8:].any()
        b.grad = torch.ones_like(b)
    opt.step()
    migrated.step()
    for a, b in zip(head.parameters(), updated.parameters(), strict=True):
        torch.testing.assert_close(a, b[:8])
        torch.testing.assert_close(b[8:], torch.full_like(b[8:], -0.001))
    x = model._inputs([deal(READY, [31]).observation])
    with torch.no_grad():
        before_logits, _, prev = old(x, actor_only=True, forecast_predictions=True)
        after_logits, _, new = model(x, actor_only=True, forecast_predictions=True)
    torch.testing.assert_close(before_logits, after_logits)
    torch.testing.assert_close(prev.placement_features, new.placement_features)
    assert prev.rival_rank_logits is None and new.rival_rank_logits is not None


@pytest.mark.parametrize(
    "switches", [(), ("--public-latent",), ("--public-latent", "--public-hybrid")]
)
def test_joint_rank_resume_reuses_four_seat_actor_and_adam(switches):
    run = setup("--ftt-model", "--public-interaction", "--no-joint-ranks", *switches)
    run.pop("joint_ranks")
    before = ppo.training_config(build(run))
    assert "joint_ranks" not in before and before["all_seat_ranks"]
    old = mixed.policy_from_config(before).eval()
    opt = SettlementAdam(old.parameters(), lr=0.001)
    old.placement_head.readout.weight.grad = torch.ones_like(
        old.placement_head.readout.weight
    )
    opt.step()
    saved = {
        "config": before,
        "policy": old.state_dict(),
        "optimizer": deepcopy(opt.state_dict()),
    }
    after = options.settings(cli("--ftt-model"), 2, run, completed=431)
    cfg = ppo.training_config(build(after))
    assert cfg["joint_ranks"] and ppo.compatible_resume(before, cfg, completed=431)
    model = mixed.policy_from_config(cfg).eval()
    ppo.upgrade_opponent_style(model, saved)
    model.load_state_dict(saved["policy"], strict=True)
    assert "placement_head.orders" not in model.state_dict()
    migrated = SettlementAdam(model.parameters(), lr=0.001)
    migrated.load_state_dict(saved["optimizer"])
    torch.testing.assert_close(
        opt.state[old.placement_head.readout.weight],
        migrated.state[model.placement_head.readout.weight],
    )
    x = model._inputs([deal(READY, [31]).observation])
    with torch.no_grad():
        old_logits, _, prev = old(x, actor_only=True, forecast_predictions=True)
        new_logits, _, new = model(x, actor_only=True, forecast_predictions=True)
    torch.testing.assert_close(old_logits, new_logits)
    assert prev.rank_order_logits is None
    assert new.rank_order_logits.shape[-2:] == (2, 24)


@pytest.mark.parametrize(
    "switches", [(), ("--public-latent",), ("--public-latent", "--public-hybrid")]
)
@pytest.mark.parametrize("prior_outside", [False, True])
def test_yaku_resume_keeps_actor_and_optimizer(switches, prior_outside):
    run = setup(
        "--ftt-model",
        "--public-interaction",
        "--no-concealed-profiles",
        "--no-dora-profiles",
        "--no-detailed-routes",
        "--outside-profiles" if prior_outside else "--no-outside-profiles",
        *switches,
    )
    run.pop("dora_profiles")
    run.pop("detailed_routes")
    run.pop("concealed_profiles")
    if not prior_outside:
        run.pop("outside_profiles")
    before = ppo.training_config(build(run))
    assert not before.get("concealed_profiles")
    old = mixed.policy_from_config(before).eval()
    opt = SettlementAdam(old.parameters(), lr=0.0002)
    probe = old.placement_head.readout.weight
    probe.grad = torch.ones_like(probe)
    opt.step()
    saved = {
        "config": before,
        "policy": old.state_dict(),
        "optimizer": deepcopy(opt.state_dict()),
    }
    after = options.settings(cli("--ftt-model"), 2, run, completed=447)
    cfg = ppo.training_config(build(after))
    assert cfg["dora_profiles"] and cfg["detailed_routes"]
    assert cfg["outside_profiles"] and cfg["concealed_profiles"]
    assert ppo.compatible_resume(before, cfg, completed=447)
    model = mixed.policy_from_config(cfg).eval()
    ppo.upgrade_opponent_style(model, saved)
    model.load_state_dict(saved["policy"], strict=True)
    migrated = SettlementAdam(model.parameters(), lr=0.0002)
    migrated.load_state_dict(saved["optimizer"])
    torch.testing.assert_close(
        opt.state[probe], migrated.state[model.placement_head.readout.weight]
    )
    x = model._inputs([deal(READY, [31]).observation])
    with torch.no_grad():
        old_logits, _, prev = old(x, actor_only=True, forecast_predictions=True)
        logits, _, current = model(x, actor_only=True, forecast_predictions=True)
        torch.testing.assert_close(old_logits, logits, rtol=0, atol=0)
    assert (prev.players.meld.outside is not None) == prior_outside
    assert prev.players.meld.concealed is None
    assert current.players.meld.concealed.shape == (1, 4, 3)
    assert not current.players.meld.concealed_probs().requires_grad
    assert current.players.meld.outside.shape == (1, 4, 4)
    assert not current.players.meld.outside_probs().requires_grad
    assert model.latent_only == (len(switches) == 1)
    if model.latent_only:
        assert model.actor_dora is None
        assert model.actor_outside is None and model.actor_concealed is None
    else:
        logits, _, current = model(x, actor_only=True, forecast_predictions=True)
        logits[0, 0].backward()
        assert model.actor_dora.weight.grad.abs().sum() > 0
        assert model.opponents.dora.red.weight.grad is None
        assert model.actor_concealed.weight.grad.abs().sum() > 0
        assert model.opponents.meld_yaku.concealed.weight.grad is None
        assert model.actor_outside.weight.grad.abs().sum() > 0
        assert model.opponents.meld_yaku.outside.weight.grad is None
        migrated.step()
    from vlm_rl.envs.mahjong import hand_forecast as hf
    from vlm_rl.envs.mahjong import wu_link

    linked = torch.full((1, wu_link.WIDTH), -1, dtype=torch.int16)
    linked[:, wu_link.CONCEALED_YAKU] = torch.tensor([[1, 2, 3, 0]])
    assert wu_link.concealed_targets(linked[:, :-8]).eq(-1).all()
    assert (
        wu_link.concealed_targets(linked[:, :-4])
        .eq(linked[:, wu_link.CONCEALED_YAKU])
        .all()
    )
    assert wu_link.dora_targets(linked[:, :-4]).eq(-1).all()
    linked[:, 1199] = 1
    linked[:, 1200:1204] = torch.tensor([0, 1 << 14, -32768, -16384], dtype=torch.int16)
    linked[:, 960:966] = 0
    linked[:, 1102] = 1
    linked[:, 1196:1199] = 0
    _, _, current = model(tuple(x), actor_only=True, forecast_predictions=True)
    assert current.players.scores is not None
    loss = hf.losses(current, [0], (), linked=linked)
    keys = ("outside", "outside_type", "sanankou", "peikou", "ryanpeikou")
    sum(loss["forecast_" + k + "_yaku"] for k in keys).backward()
    assert model.opponents.meld_yaku.concealed.weight.grad.abs().sum(-1).gt(0).all()
    assert model.opponents.meld_yaku.outside.weight.grad.abs().sum() > 0
