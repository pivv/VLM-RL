import math
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.distributions import Categorical

from vlm_rl.intervention import Branch, GuidedStep, Segment
from vlm_rl.ppo import PPO, gae, terms
from vlm_rl.rollout import Original, PolicyStep, Rollout
from vlm_rl.training import Auxiliary, Batch, objective


class Independent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Parameter(torch.zeros(8, 2))
        self.critic = nn.Parameter(torch.zeros(8))

    def evaluate(self, observations, actions):
        dist = Categorical(logits=self.actor[observations])
        return (
            dist.log_prob(torch.tensor(actions)),
            self.critic[observations],
            dist.entropy(),
        )


def run(obs, *rewards):
    return Rollout(
        tuple(PolicyStep(obs, 0, r, -math.log(2), 0.0) for r in rewards), 0, True, False
    )


def sample():
    original = Original(run(0, 1, 0), (), 2)
    branch = Branch(
        Segment(0, 1, 2, 1),
        (GuidedStep(1, 1, 2),),
        (run(2, 0),),
        (run(3, 1),),
        (run(4, 1),),
    )
    return Batch((original,), (branch,))


def test_only_imitation_gradient_for_guide_and_no_extra_prefix_gradient():
    model, batch = Independent(), sample()
    cfg = PPO(gamma=1)
    ref = objective(model, batch, cfg, Auxiliary())
    full = objective(model, batch, cfg, Auxiliary(beta_imitation=1))
    extra = full - ref
    # A=3. No ratio, clipping, or critic loss on deterministic guide actions.
    assert extra.item() == pytest.approx(3 * math.log(2))
    extra.backward()
    assert model.actor.grad[1].tolist() == pytest.approx([1.5, -1.5])
    assert model.actor.grad[[0, 2, 3, 4]].count_nonzero() == 0
    assert model.critic.grad.count_nonzero() == 0


def test_nonpositive_advantage_and_evaluation_samples_are_excluded():
    model, batch = Independent(), sample()
    branch = replace(batch.branches[0], controls=(run(2, 99),))
    batch = replace(batch, branches=(branch,))
    cfg = PPO()
    extra = objective(model, batch, cfg, Auxiliary(1, 1, 1, 1)) - objective(
        model, batch, cfg, Auxiliary()
    )
    extra.backward()
    assert (
        model.actor.grad[:4].count_nonzero()
        == model.critic.grad[:4].count_nonzero()
        == 0
    )
    assert model.actor.grad[4].count_nonzero() and model.critic.grad[4].count_nonzero()


@pytest.mark.parametrize("achieved", [True, False, None])
@pytest.mark.parametrize("gain", [-2, 0, 3])
def test_goal_and_return_have_separate_imitation_gates(achieved, gain):
    b = replace(
        sample().branches[0], goal_achieved=achieved, controls=(run(2, 3 - gain),)
    )
    assert Auxiliary(imitation_mode="reward").imitation_weight(b, 1) == max(0, gain)
    assert Auxiliary(imitation_mode="goal").imitation_weight(b, 1) == float(
        bool(achieved)
    )
    assert Auxiliary(imitation_mode="goal_reward").imitation_weight(b, 1) == (
        max(0, gain) if achieved else 0
    )


def test_goal_only_imitation_never_reads_controls_or_suffix_and_only_updates_actor():
    model, batch = Independent(), sample()
    b = replace(batch.branches[0], goal_achieved=True, controls=(), evaluations=())
    batch = replace(batch, branches=(b,))
    cfg = PPO(gamma=1)
    goal = Auxiliary(beta_imitation=1, imitation_mode="goal")
    # Branch.advantage would fail on the deliberately empty set of controls.
    extra = objective(model, batch, cfg, goal) - objective(
        model, batch, cfg, Auxiliary()
    )
    assert extra.item() == pytest.approx(math.log(2))
    extra.backward()
    assert model.actor.grad[1].tolist() == pytest.approx([0.5, -0.5])
    assert model.actor.grad[[0, 2, 3, 4]].count_nonzero() == 0
    assert model.critic.grad.count_nonzero() == 0
    assert goal.imitation_weight(replace(b, error="invalid action"), 1) == 0


def test_branch_means_are_independent_of_length_and_repeats():
    model, batch = Independent(), sample()
    b = batch.branches[0]
    cfg = PPO(gamma=0)
    for repeats in (1, 8):
        pair = replace(
            batch,
            branches=(
                replace(b, training=(run(4, 1), run(4, 3, 3, 3)) * repeats),
                replace(b, training=(run(5, 5),)),
            ),
        )
        extra = objective(model, pair, cfg, Auxiliary(alpha_actor=1)) - objective(
            model, batch, cfg, Auxiliary()
        )
        assert extra.item() == pytest.approx(-3.5)


def test_gae_stops_at_boundary_and_bootstraps_only_truncations():
    cfg = PPO(gamma=0.5, gae_lambda=1)
    terminal = replace(run(1, 2, 4), bootstrap=8.0)
    truncated = replace(terminal, terminated=False, truncated=True)
    assert gae(terminal, cfg) == [4, 4]
    assert gae(truncated, cfg) == [6, 8]
    assert terms(
        Independent(), [terminal, truncated], cfg
    ).actor.item() == pytest.approx(-5.5)


def test_disabled_matches_vanilla_epochs_and_log_probs_are_frozen():
    model, ref, batch = Independent(), Independent(), sample()
    cfg = PPO()
    old = tuple(s.log_prob for s in batch.originals[0].rollout.steps)
    optim, vanilla = (torch.optim.SGD(m.parameters(), lr=0.1) for m in (model, ref))
    for _ in range(3):
        optim.zero_grad()
        vanilla.zero_grad()
        objective(model, batch, cfg, Auxiliary()).backward()
        terms(ref, [batch.originals[0].rollout], cfg).combine(
            1, cfg.value_coef, cfg.entropy_coef
        ).backward()
        optim.step()
        vanilla.step()
        assert torch.equal(model.actor, ref.actor) and torch.equal(
            model.critic, ref.critic
        )
        assert tuple(s.log_prob for s in batch.originals[0].rollout.steps) == old
        assert batch.branches[0].training[0].steps[0].log_prob == -math.log(2)
