from dataclasses import FrozenInstanceError
from random import Random

import pytest

from vlm_rl.envs.mahjong import MahjongEnv
from vlm_rl.envs.mahjong.env import random_opponent
from vlm_rl.intervention import Plan, Sampling, Trigger
from vlm_rl.training import collect_batch


@pytest.mark.parametrize("seat", range(4))
def test_match_and_replay(seat):
    env = MahjongEnv(seat=seat)
    obs = env.reset(103 + seat)
    rng = Random(4)
    assert not hasattr(obs, "mahjong_tiles")
    assert all(not hasattr(view, "hand") for view in obs.seats)
    with pytest.raises(FrozenInstanceError):
        obs.seat = 0
    with pytest.raises(ValueError):
        env.step(len(obs.choices))
    start = env.snapshot()
    assert obs == env.restore(start)
    trace = []
    for i in range(2000):
        if i == 12:
            saved = env.snapshot()
            public = obs
        index = random_opponent(obs, rng)
        result = env.step(index)
        obs = result.observation
        trace.append((index, result))
        if result.done:
            break
        assert result.reward == 0
    assert result.terminated and not obs.choices
    assert result.reward == env.snapshot().board.owari_points[seat]
    assert env.restore(saved) == public
    for action, expected in trace[12:]:
        assert env.step(action) == expected
    assert env.restore(start, seed=55) == env.restore(start, seed=77)
    with pytest.raises(ValueError):
        MahjongEnv(seat=(seat + 1) % 4).restore(saved)


def test_interleaved_instances_and_reseed():
    first, second = MahjongEnv(), MahjongEnv()
    assert first.reset(47) == second.reset(47)
    for _ in range(6):
        assert first.step(0) == second.step(0)
    snap = first.snapshot()
    first.restore(snap, seed=2)
    second.restore(snap, seed=3)
    a = [first.step(0) for _ in range(4)]
    b = [second.step(0) for _ in range(4)]
    assert a != b
    first.restore(snap, seed=3)
    assert [first.step(0) for _ in range(4)] == b


def test_mahjong_in_shared_branch_collector():
    class First:
        def act(self, obs):
            return 0, 0.0, 0.0

        def value(self, obs):
            return 0.0

    batch = collect_batch(
        MahjongEnv(),
        First(),
        seeds=[3],
        horizon=5,
        update=0,
        trigger=Trigger(0.5, 0.1, (1,), warmup_updates=0),
        guide=lambda r: Plan((len(r.observation.choices) - 1,)),
        sampling=Sampling(controls=2, evaluations=2, training=1),
    )
    (branch,) = batch.branches
    assert branch.error is None
    assert len(branch.training) == 1 and len(branch.evaluations) == 2
    assert branch.guided[0].obs == batch.originals[0].rollout.steps[0].obs
    assert all(c.truncated and len(c.steps) == 5 for c in branch.controls)


def test_simultaneous_ron_kept_across_learner_decision():
    env = MahjongEnv()
    env.reset(2)
    a = ("agari", 1, (2,))
    b = ("agari", 0, (2,))
    env._state.game.events = [b]
    assert env._responses(a, [a]) == []
    snapshot = env.snapshot()
    env._state.game.events.clear()
    assert env._responses(b, [b]) == (a, b)
    env.restore(snapshot)
    env._state.game.events.clear()
    assert env._responses(b, []) == (a,)
