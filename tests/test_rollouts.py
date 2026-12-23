from dataclasses import replace

import pytest

from vlm_rl.intervention import Plan, Sampling, Segment, Trigger, branch
from vlm_rl.rollout import Outcome, collect
from vlm_rl.training import collect_batch


class Counter:
    def __init__(self):
        self.restored = []

    def reset(self, seed):
        self.state = (0, 0)
        return self.state

    def snapshot(self):
        return self.state

    def restore(self, snapshot, *, seed=None):
        self.restored.append((snapshot, seed))
        self.state = snapshot
        return self.state

    def valid_action(self, action):
        return action in (0, 1, 2)

    def step(self, action):
        t, x = self.state
        self.state = (t + 1, x + action)
        return Outcome(self.state, x + action, terminated=t == 4 or action == 2)


class Wait:
    def act(self, obs):
        return 0, 0.0, self.value(obs)

    def value(self, obs):
        return 0.0


def test_restore_and_conditional_returns():
    env = Counter()
    original = collect(env, Wait(), seed=0, horizon=6, save_states=True)
    requests = []

    def guide(request):
        requests.append(request)
        return Plan((1, 1))

    b = branch(
        env,
        Wait(),
        guide,
        [original],
        Segment(0, 1, 3, 1),
        sampling=Sampling(controls=3, evaluations=4, training=2),
        seed=0,
    )
    assert len(requests) == 1
    assert requests[0].observation == (1, 0)
    assert requests[0].history == original.rollout.steps[:1]
    assert [s.reward for s in original.rollout.steps] == [0] * 5
    assert [s.reward for s in b.guided] == [1, 2]
    assert len(b.controls) == 3
    assert len(b.evaluations) == 4
    assert len(b.training) == 2
    assert all(r.steps[0].obs == (1, 0) for r in b.controls)
    assert all(r.steps[0].obs == (3, 2) for r in b.evaluations + b.training)
    assert len({seed for _, seed in env.restored if seed is not None}) == 10
    assert b.advantage(0.5) == 1 + 0.5 * 2 + 0.25 * 2 + 0.125 * 2
    assert b.env_steps == 3 * 4 + 2 + 6 * 2


def test_selector_budget_warmup_and_diversity():
    o = collect(Counter(), Wait(), seed=0, horizon=5)
    config = Trigger(1, 0.05, (2, 3), budget=3, warmup_updates=1)
    assert config.select([o], update=0) == []
    assert replace(config, target=0).select([o], update=1) == []
    selected = config.select([o, o], update=1)
    assert [(s.episode, s.b, s.t) for s in selected] == [
        (0, 0, 2),
        (0, 2, 4),
        (1, 0, 2),
    ]
    assert len(config.select([o, o], update=1, key=lambda obs: obs[1])) == 1
    assert replace(config, metric="random", target=0).select([o], update=1)


@pytest.mark.parametrize("plan", [Plan((1, 9)), Plan((1,)), None])
def test_bad_plan_excluded(plan):
    batch = collect_batch(
        Counter(),
        Wait(),
        seeds=[1],
        horizon=5,
        update=0,
        trigger=Trigger(1, 0.1, (2,), warmup_updates=0),
        guide=lambda _: plan,
    )
    (b,) = batch.branches
    assert b.error and not b.training and not b.evaluations
    assert batch.env_steps == 5 + 4 * 5 + len(b.guided)
    with pytest.raises(ValueError):
        b.advantage(1.0)


def test_terminal_within_plan():
    batch = collect_batch(
        Counter(),
        Wait(),
        seeds=[1],
        horizon=5,
        update=0,
        trigger=Trigger(1, 0.1, (2,), warmup_updates=0),
        guide=lambda _: Plan((2, 1)),
    )
    (b,) = batch.branches
    assert len(b.guided) == 1 and not b.training and not b.evaluations
    assert b.advantage(0.99) == 2


def test_autonomous_without_snapshot_or_guide():
    class Plain:
        def reset(self, seed):
            return 0

        def step(self, action):
            return Outcome(1, 3.0, terminated=True)

    run = collect(Plain(), Wait(), seed=1, horizon=3)
    assert run.rollout.steps[0].reward == 3 and not run.snapshots
    with pytest.raises(ValueError, match="branchable"):
        collect_batch(
            Plain(),
            Wait(),
            seeds=[1],
            horizon=5,
            update=10,
            trigger=Trigger(1, 0.1),
            guide=lambda _: Plan(()),
        )


def test_detection_window_can_be_longer_than_guidance():
    o = collect(Counter(), Wait(), seed=0, horizon=5, save_states=True)
    trigger = Trigger(1, 0.1, (3,), warmup_updates=0, plan_length=1)
    assert [(s.b, s.t) for s in trigger.candidates([o])] == [(0, 1), (1, 2)]
    s = trigger.select([o], update=0)[0]
    result = branch(
        Counter(),
        Wait(),
        lambda req: Plan((1,) * req.horizon),
        [o],
        s,
        sampling=Sampling(),
        seed=123,
    )
    assert len(result.guided) == 1
    assert result.training[0].steps[0].obs == (1, 1)
    assert len(result.training[0].steps) == 4
    with pytest.raises(ValueError, match="fit"):
        replace(trigger, plan_length=4)
