"""Public interaction labels, information boundary and placement migration."""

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
from vlm_rl.envs.mahjong import opponents, wu_fast, wu_interaction, wu_link, wu_resident

from .test_wu_ftt import build, cli, mixed, options, ppo, setup
from .test_wu_responses import READY, build_policy, deal, read


def sample():
    model = build_policy("--public-interaction")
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
    assert first.interaction.shape == (2, 4, 5, 69)
    assert first.matchup_logits is None
    fields, release = wu_interaction.probabilities(first.interaction)
    torch.testing.assert_close(seen[0][..., 1:], fields.flatten(2))
    assert release.shape == (2, 4, 5, 34)
    x[1][:, :14, 1] = x[1][:, :14, 1].roll(2, 1)
    x[0][:, 20:88] = 0
    again = read(model, x)[-1]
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
    assert row[1, 3:6].tolist() == [2, 34, 8]
    assert row[1, 12:17].tolist() == [2, 1, 1, 39, 1]
    assert row[2, 6] == -1


def test_fork_recovery_and_optimizer(tmp_path):
    run = setup("--ftt-model")
    cfg = ppo.training_config(build(run))
    old = mixed.policy_from_config(cfg)
    with torch.no_grad():
        old.actor_style.weight[:, -1].fill_(1.25)
    adam = SettlementAdam(old.parameters())
    for name, p in old.named_parameters():
        if name in (
            "actor_passage.weight",
            "placement_option.weight",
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
    fork(src, dst)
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
    assert not mixed.load(dst / "models" / "fork-original.pt").public_interaction
    new = mixed.policy_from_config(new_cfg)
    ppo.upgrade_opponent_style(new, state)
    new.load_state_dict(state["policy"])
    opt = SettlementAdam(new.parameters())
    opt.load_state_dict(state["optimizer"])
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
