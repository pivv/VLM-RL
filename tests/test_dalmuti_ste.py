from dataclasses import replace

import pytest
import torch

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_dual import MAX_PLAYERS, DualHandPolicy
from experiments.dalmuti_goal_eval import load
from vlm_rl.envs.dalmuti import plays
from vlm_rl.intervention import Branch, GuidedStep, Segment
from vlm_rl.ppo import PPO
from vlm_rl.rollout import Original, PolicyStep, Rollout
from vlm_rl.training import Auxiliary, Batch, optimize


@pytest.fixture
def model():
    torch.manual_seed(41)
    return DualHandPolicy(context="ste", width=16, layers=1).eval()


def test_local_positions_break_ties_without_absolute_order_or_padding_effect(model):
    first, second = list(openings(2, 740))
    h = (12, 12, 7, 12, 12, 12, 13, 13)
    obs = replace(first, hand=h, choices=plays(h, ()))
    alt = replace(obs, hand=h[::-1])
    batch = model._inputs([obs, alt, second])
    tokens, pad = model.state_tokens(batch)
    start = 2 + MAX_PLAYERS
    assert model.copy_position.weight.shape == (12, 16)
    assert tokens[pad].count_nonzero() == 0
    assert not torch.allclose(tokens[0, start], tokens[0, start + 1])
    assert not torch.allclose(tokens[0, start + 6], tokens[0, start + 7])
    for values in (*model.representations(batch), *model(batch)):
        torch.testing.assert_close(values[0], values[1])
    logp, v = model(model._inputs([obs]))
    batch_logits, values = model(batch)
    torch.testing.assert_close(logp[0], batch_logits[0, : len(obs.choices)])
    torch.testing.assert_close(v[0], values[0])


def test_exact_one_hot_residual_and_temperature_only_changes_surrogate(model):
    obs = list(openings(12, 7611))
    x = model._inputs(obs)
    t = model.towers
    gate = t.gate
    tokens, padding = model.state_tokens(x)
    state = t.first(tokens, src_key_padding_mask=padding)
    g, weights, scores, candidates = t.route(state, padding)
    assert weights.shape == (12, 9)
    assert weights[:, 0].count_nonzero() == 0
    assert torch.equal(
        weights, torch.nn.functional.one_hot(scores.argmax(1), 9).float()
    )
    slots = torch.cat((gate.teacher, t.slots))
    q = t.query_norm(slots + t.update(slots)).expand(12, -1, -1)
    memory = t.state_norm(state)
    read = t.read(q, memory, memory, key_padding_mask=padding, need_weights=False)[0]
    torch.testing.assert_close(g, weights[:, None] @ gate.norm(q + read))
    torch.testing.assert_close(g, weights[:, None] @ candidates)
    logits, values = model(x)
    grad = torch.autograd.grad(logits[:, 0].sum(), gate.key.weight)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    gate.temperature = 0.5
    cold, v = model(x)
    torch.testing.assert_close((cold, v), (logits, values), rtol=0, atol=0)
    cold[:, 0].sum().backward()
    assert not torch.allclose(gate.key.weight.grad, grad, atol=1e-10)
    assert gate.teacher.grad is None
    assert model.copy_position.weight.grad.norm() > 0
    assert all(p.grad is None for p in t.critic_blocks.parameters())
    model.zero_grad()
    model(x)[1].sum().backward()
    assert all(p.grad is None for p in gate.parameters())
    assert t.slots.grad is None


def test_balancing_pushes_overused_route_down_and_excludes_teacher(model):
    scores = torch.tensor([[8.0, 5.0, 0.0, 0.0]] * 6, requires_grad=True)
    gate = model.towers.gate
    loss = gate.balance(scores)
    loss.backward()
    assert (scores.grad[:, 0] == 0).all()
    assert (scores.grad[:, 1] > 0).all()
    assert (scores.grad[:, 2:] < 0).all()
    balanced = torch.cat([torch.zeros(3, 1), torch.eye(3)], 1)
    assert abs(gate.balance(balanced)) < 1e-6
    with pytest.raises(ValueError):
        DualHandPolicy(context="ste", gate_temperature=0)


@pytest.mark.parametrize("gain", [-1, 0, 1])
def test_only_accepted_guide_updates_teacher_and_unlocks_autonomous_gate(
    model, gain, tmp_path
):
    obs = list(openings(4, 1634))
    gate = model.towers.gate
    before = gate.teacher.detach().clone()
    samples = model.act_batch(obs)
    old = Rollout(
        tuple(
            PolicyStep(o, a, 0, logp, value)
            for o, (a, logp, value) in zip(obs, samples, strict=True)
        ),
        0.0,
        True,
        False,
    )
    old_lp = [s.log_prob for s in old.steps]
    new_lp = model.evaluate(obs, [s.action for s in old.steps])[0]
    torch.testing.assert_close(new_lp.detach(), torch.tensor(old_lp))
    branch = Branch(Segment(0, 0, 1, 1), (GuidedStep(obs[0], 0, gain),), (old,), (), ())
    batch = Batch((Original(old, (), 4),), (branch,))
    optimize(
        model,
        torch.optim.Adam(model.parameters(), lr=0.001),
        batch,
        cfg=PPO(),
        aux=Auxiliary(beta_imitation=1),
        epochs=2,
    )
    assert [s.log_prob for s in old.steps] == old_lp
    assert bool(gate.ready) == (gain > 0)
    assert torch.equal(before, gate.teacher) == (gain <= 0)
    assert model.routing(obs)[:, 0].isfinite().all().item() == (gain > 0)
    torch.save(
        {"model": model.state_dict(), "attention": model.config}, tmp_path / "ste.pt"
    )
    restored = load(tmp_path / "ste.pt")
    assert restored.route_metrics(obs) == model.route_metrics(obs)
    model.zero_grad()
    model(model._inputs(obs))[0][:, 0].sum().backward()
    assert gate.teacher.grad is None


def test_guided_route_does_not_train_the_regular_slot_bank(model):
    obs = list(openings(4, 245))
    loss = -model.guided_log_prob(obs, [0] * 4).mean()
    loss.backward()
    assert model.towers.slots.grad.count_nonzero() == 0
    assert model.towers.gate.teacher.grad.norm() > 0
    assert model.towers.gate.key.weight.grad.norm() > 0
    assert model.critic.weight.grad is None
    assert not model.towers.gate.ready


def test_route_probe_excludes_forced_choices_and_compares_distinct_slots(model):
    from experiments.dalmuti_ste_probe import probe

    examples = list(openings(8, 1271))
    forced = replace(examples[0], choices=examples[0].choices[:1])
    metrics = model.route_metrics([forced] + examples)
    result = probe(model, examples)
    assert result["counts"] == metrics["counts"]
    assert result["decisions"] == sum(metrics["counts"]) == len(examples)
    assert result["effective_slots"] == pytest.approx(metrics["effective_slots"])
    assert result["runner_up_mean_tv"] > 0
    assert model.route_metrics([forced]) == {"decisions": 0}


def test_teacher_can_win_a_gate_only_after_admission(model):
    gate = model.towers.gate
    width = model.config["width"]
    q = torch.zeros((1, 9, width))
    q[0, 0, 0] = 1
    q[0, 1:, 0] = -1
    mem = q[:, :1]
    mask = torch.zeros((1, 1), dtype=torch.bool)
    with torch.no_grad():
        gate.key.weight.copy_(torch.eye(width))
        args = q, torch.zeros_like(q), mem, mask
        assert gate(*args)[1][0, 0] == 0
        gate.ready.fill_(True)
        g, selected, scores, candidates = gate(*args)
        assert selected[0, 0] == 1
        torch.testing.assert_close(g, candidates[:, :1])
        assert torch.isfinite(scores).all()
