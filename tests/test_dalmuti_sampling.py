from dataclasses import replace
from random import Random

import pytest
import torch

from experiments.dalmuti import attention_policy
from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_dual import DualHandPolicy, SampledHandPolicy
from experiments.dalmuti_goal_eval import Sampler, load
from experiments.dalmuti_league import League, LeagueEnv
from vlm_rl import ppo
from vlm_rl.rollout import collect as single


@pytest.fixture
def policy():
    torch.manual_seed(123)
    return SampledHandPolicy(width=16, layers=1, gate_temperature=0.8).eval()


def test_same_initial_parameters_and_exact_marginal(policy, tmp_path):
    torch.manual_seed(123)
    ste = DualHandPolicy(width=16, layers=1, context="ste", gate_temperature=0.8)
    torch.testing.assert_close(policy.state_dict(), ste.state_dict(), atol=0, rtol=0)
    obs = list(openings(7, 88))
    actions = [0] * len(obs)
    lp, value, _ = policy.evaluate(obs, actions)
    routes = []
    for i in range(1, 9):
        joint, values, _ = policy.evaluate_routed(obs, actions, [i] * len(obs))
        routes.append(joint)
        torch.testing.assert_close(value, values)
    torch.testing.assert_close(lp, torch.stack(routes).logsumexp(0))
    torch.testing.assert_close(value, ste(ste._inputs(obs))[1])
    (-lp.mean()).backward()
    assert all(
        p.grad.isfinite().all() for p in policy.parameters() if p.grad is not None
    )
    path = tmp_path / "sample.pt"
    torch.save({"attention": policy.config, "model": policy.state_dict()}, path)
    restored = load(path)
    assert isinstance(restored, SampledHandPolicy)
    torch.testing.assert_close(restored.evaluate(obs, actions)[0], lp)
    assert attention_policy(restored.config).config == policy.config


def test_rollout_records_joint_logp_replays_without_redraw(policy):
    league = League()
    league.publish(0, policy)
    paths = collect(policy, 240, 2, skip_passes=True, league=league)
    paths.append(
        single(LeagueEnv(league, players=4), policy, seed=245, horizon=5).rollout
    )
    steps = [s for r in paths for s in r.steps]
    obs = [s.obs for s in steps]
    actions = [s.action for s in steps]
    slots = [s.slot for s in steps]
    old = [s.log_prob for s in steps]
    assert len(set(slots)) > 1 and set(slots) <= set(range(1, 9))
    assert all(0 <= a < len(o.choices) for a, o in zip(actions, obs, strict=True))
    rng = torch.get_rng_state()
    logp, values, entropy = policy.evaluate_routed(obs, actions, slots)
    torch.testing.assert_close(logp, torch.tensor(old))
    torch.testing.assert_close(values, torch.tensor([s.value for s in steps]))
    cfg = ppo.PPO()
    loss = ppo.terms(policy, paths, cfg)
    assert torch.equal(rng, torch.get_rng_state())
    assert loss.actor.item() == pytest.approx(
        -sum(a for r in paths for a in ppo.gae(r, cfg)) / len(steps), abs=1e-6
    )
    torch.testing.assert_close(loss.entropy, entropy.mean())
    loss.actor.backward()
    assert policy.towers.gate.key.weight.grad.norm() > 0
    assert policy.towers.gate.teacher.grad is None
    partial = replace(paths[0], steps=(replace(steps[0], slot=None), steps[1]))
    with pytest.raises(ValueError, match="recorded strategy"):
        ppo.terms(policy, [partial], cfg)
    update_policy(policy, torch.optim.Adam(policy.parameters()), paths, 2, epochs=2)
    assert old == [s.log_prob for s in steps]
    assert not policy.towers.gate.ready


def test_balance_and_metrics_use_realized_choices(policy):
    obs = list(openings(8, 42))
    metrics = policy.route_metrics(obs, slots=list(range(1, 9)))
    assert metrics["counts"] == [0] + [1] * 8
    assert metrics["effective_slots"] == pytest.approx(8)
    assert policy.routing_loss(obs, slots=list(range(1, 9))).item() == pytest.approx(
        0, abs=1e-7
    )
    logits = torch.tensor([[1.0, 6.0, 2.0]] * 4, requires_grad=True)
    policy.towers.gate.balance(logits, [2] * 4).backward()
    assert (logits.grad[:, 2] > 0).all()


def test_evaluation_draws_per_table_and_snapshot_restores_opponent(policy):
    obs = list(openings(5, 25))
    seeds = list(range(5))
    rng = torch.get_rng_state()
    a = Sampler(policy, "policy", seeds)
    b = Sampler(policy, "policy", seeds)
    assert a(seeds, obs) == b(seeds[:2], obs[:2]) + b(seeds[2:], obs[2:])
    assert a.strategies[0].getstate() != Random(0 ^ 0xFEDCB).getstate()
    league = League()
    league.publish(0, policy)
    env = LeagueEnv(league, players=4)
    env.reset(8)
    snap = env.snapshot()
    result = env.step(0)
    env.restore(snap)
    assert env.step(0) == result
    assert torch.equal(rng, torch.get_rng_state())


def test_uniform_gate_has_no_state_information_even_with_full_slot_use(policy):
    from experiments.dalmuti_ste_probe import probe

    with torch.no_grad():
        policy.towers.gate.key.weight.zero_()
    metrics = probe(policy, list(openings(16, 478)))
    assert metrics["execution"]["effective_slots"] == pytest.approx(8)
    assert metrics["execution"]["largest_share"] == pytest.approx(1 / 8)
    assert metrics["execution"]["slot_state_mutual_information_nats"] == pytest.approx(
        0, abs=1e-6
    )
    assert metrics["execution"]["mean_probability"][0] == 0


def test_all_slots_includes_runner_up_and_ignores_closed_teacher(policy):
    from experiments.dalmuti_ste_probe import all_slots, probe

    obs = list(openings(8, 647))
    result = all_slots(policy, obs)
    runner_up = probe(policy, obs)
    assert result["decisions"] == len(obs)
    assert result["any_top_action_changes"] >= runner_up["runner_up_top_action_changes"]
    assert result["mean_max_tv_from_top_route"] >= runner_up["runner_up_mean_tv"]
    assert 0 < result["max_tv_from_top_route"] <= 1
