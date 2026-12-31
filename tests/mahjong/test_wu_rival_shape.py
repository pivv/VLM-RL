"""WU current-shape labels, information boundary and saved-run upgrades."""

from copy import deepcopy

import pytest
import torch

from experiments import mahjong_wu_adam
from experiments.mahjong_wu_diagnostics import Predictions
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import oracle_forecast as oracle
from vlm_rl.envs.mahjong import rival_shape as rs
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong import wu_link

from .test_riichi_kan import READY, deal
from .test_wu_ftt import build, cli, mixed, options, ppo, setup
from .test_wu_responses import build_policy, read


def test_shanten_and_remaining_copies_exclude_missing_standing_hands():
    state = torch.zeros(2, 88)
    packet = torch.zeros(2, 4, oracle.WIDTH, dtype=torch.uint8)
    packet[:, 1:, oracle.FLAGS] = 1
    # No tenpai and no cache entry, invalid standing hand, 3+ shanten.
    packet[0, 2, oracle.FLAGS] = 0
    packet[0, 2, oracle.MAP] = 1
    packet[0, 3, oracle.DIST] = 5
    packet[0, 3, oracle.MAP : oracle.MAP + 9] = 2
    packet[1, 1:3, oracle.DIST] = torch.tensor([2, 3])
    packet[1, 1, oracle.MAP : oracle.MAP + 3] = 2
    packet[1, 2, oracle.MAP : oracle.MAP + 2] = 2
    # A known wait does not require a cache hit. Ensure the red five is
    # counted against the same pool as a plain five and public tiles.
    packet[1, 3, oracle.MAP + 4] = 1
    packet[1, 1, :2] = torch.tensor([39, 1])
    packet[1, 2, 0] = 5
    state[1, 54 + 4] = 0.5
    state[1, 54] = 0.75
    distance, improve, wait = rs.targets(state, packet)
    assert distance.tolist() == [[-1, -1, 2], [0, 1, -1]]
    assert improve.tolist() == [[-1, -1, 4], [1, 0, -1]]
    assert wait.tolist() == [[-1, -1, -1], [-1, -1, 0]]
    state[1, 54 + 4] = 0
    assert rs.targets(state, packet)[2][1, 2] == 1
    # No future draw plan in the last partial turn. A genuinely exhausted
    # structural improvement is distinct from a suppressed plan.
    packet[1, 1, oracle.MAP : oracle.QUOTES] = 0
    state[1, 55] = 1
    distance, improve, _ = rs.targets(state, packet)
    assert distance[1, :2].tolist() == [0, 1]
    assert improve[1, :2].tolist() == [-1, 0]


def test_conditioned_losses_and_detached_actor_features():
    z = torch.zeros(1, 3, rs.WIDTH, requires_grad=True)
    truth = tuple(torch.tensor([x]) for x in ([0, -1, -1], [1, -1, -1], [-1, 2, -1]))
    sum(rs.losses(z, truth).values()).backward()
    distance, improve, wait = z.grad.split(rs.BINS, -1)
    assert distance[0, 0, 0] < 0 and improve[0, 0, 1] < 0 and wait[0, 1, 2] < 0
    assert not distance[0, 1].any() and not improve[0, 1].any()
    assert not wait[0, 0].any() and not z.grad[0, 2].any()
    absent = tuple(torch.full_like(y, -1) for y in truth)
    empty = sum(rs.losses(z, absent).values())
    assert empty == 0 and empty.requires_grad
    evidence = rs.evidence(z, torch.tensor([[[0.0], [1.0], [0.5]]]))
    assert not evidence.requires_grad and evidence.shape == (1, 3, rs.FEATURES)
    assert not evidence[0, 0, -4:].any() and not evidence[0, 1, :-4].any()
    torch.testing.assert_close(evidence[0, 2], evidence[0, :2].mean(0))


def test_wu_shape_uses_only_seat_predictions_and_reports_conditional_metrics():
    model = build_policy("--rival-shape")
    x = model._inputs([deal(READY, [31]).observation])
    packet = torch.zeros(1, 4, oracle.WIDTH, dtype=torch.uint8)
    packet[:, 1:, oracle.FLAGS] = 1
    packet[:, 1, oracle.DIST] = 2
    packet[:, 2, oracle.MAP] = 1
    labels = rs.targets(x[0], packet)
    with torch.no_grad():
        model.actor_routes.weight[:, tf.WIDTH :].normal_()
    outputs = read(model, x)
    logits, _, pred, _public, counts, _profile = outputs
    y = torch.full((1, wu_link.WIDTH), -1, dtype=torch.int16)
    parts = op.losses(pred, None, count_logits=counts, linked=y, shape_labels=labels)
    assert {
        "opponent_turn_play",
        "opponent_turn_ready",
        "rival_shanten",
        "rival_copies",
    } <= parts.keys()
    assert "rival_shanten" not in op.losses(pred, None, count_logits=counts, linked=y)
    meter = Predictions()
    meter.add(
        outputs[2:], y, None, x, torch.zeros(1, dtype=torch.long), shape_labels=labels
    )
    metrics = meter.report()
    assert metrics["noten_one"]["n"] == metrics["noten_one"]["positive"] == 1
    assert metrics["ready_upto_4"]["n"] == metrics["ready_upto_4"]["positive"] == 1
    logits[0, 0].backward()
    assert model.actor_routes.weight.grad[:, tf.WIDTH :].abs().sum() > 0
    assert model.opponents.tiles.routes.weight.grad is None
    kwargs = {"action_values": True, "vector_q": True, "predictions": True}
    with torch.no_grad():
        act, _, z, q = model((*x, packet), **kwargs)
        alt, _, z2, _ = model((*x, torch.zeros_like(packet)), **kwargs)
        torch.testing.assert_close(act, alt)
        torch.testing.assert_close(z, z2)
        model.opponents.tiles.routes.bias[tf.WIDTH] += 10
        changed, _, _, q2 = model((*x, packet), **kwargs)
        torch.testing.assert_close(q, q2)
        assert not torch.allclose(act, changed)


def test_rival_shape_one_way_resume_preserves_existing_rows_and_adam_clocks():
    run = setup("--ftt-model", "--no-rival-shape")
    run.pop("rival_shape")
    assert not options.settings(cli("--ftt-model"), 2, run, completed=241)[
        "rival_shape"
    ]
    upgraded = options.settings(
        cli("--ftt-model", "--rival-shape"), 2, run, completed=241
    )
    assert options.settings(cli("--ftt-model"), 2, upgraded, completed=242)[
        "rival_shape"
    ]
    before, after = (ppo.training_config(build(r)) for r in (run, upgraded))
    assert ppo.compatible_resume(before, after, completed=241)
    assert not ppo.compatible_resume(after, before, completed=241)
    with pytest.raises(ValueError, match="rival.shape"):
        setup("--ftt-model", "--rival-shape", "--no-oracle-forecast")
    old, new = (mixed.policy_from_config(cfg).eval() for cfg in (before, after))
    names = {
        "opponents.tiles.routes.weight": 0,
        "opponents.tiles.routes.bias": 0,
        "actor_routes.weight": 1,
    }
    opt = torch.optim.Adam(old.parameters())
    for _ in range(3):
        for name in names:
            p = old.get_parameter(name)
            p.grad = torch.randn_like(p)
        opt.step()
    saved = {
        "config": before,
        "policy": old.state_dict(),
        "optimizer": deepcopy(opt.state_dict()),
    }
    ppo.upgrade_opponent_style(new, saved)
    new.load_state_dict(saved["policy"])
    with torch.no_grad():
        x = old._inputs([deal(READY, [33]).observation])
        a, b = read(old, x), read(new, x)
        for i in (0, 3, 4):
            torch.testing.assert_close(a[i], b[i])
        torch.testing.assert_close(
            a[2],
            torch.cat((b[2][..., : op.SHAPE.start], b[2][..., op.SHAPE.stop :]), -1),
        )
        assert not b[2][..., op.SHAPE].any()
    new_opt = mahjong_wu_adam.SettlementAdam(new.parameters())
    tails = {
        k: torch.zeros_like(
            new.get_parameter(k).split(
                [tf.WIDTH, new.get_parameter(k).size(dim) - tf.WIDTH], dim
            )[1]
        )
        for k, dim in names.items()
    }
    fresh = torch.optim.Adam(tails.values())
    for _ in range(2):
        new_opt.load_state_dict(saved["optimizer"])
        for k, dim in names.items():
            original, joined = old.get_parameter(k), new.get_parameter(k)
            joined.grad = torch.randn_like(joined)
            original.grad, tails[k].grad = joined.grad.split(
                [tf.WIDTH, tails[k].size(dim)], dim
            )
        opt.step()
        fresh.step()
        new_opt.step()
        for k, dim in names.items():
            torch.testing.assert_close(
                new.get_parameter(k), torch.cat((old.get_parameter(k), tails[k]), dim)
            )
        saved["optimizer"] = deepcopy(new_opt.state_dict())
