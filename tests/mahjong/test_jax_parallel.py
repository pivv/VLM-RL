"""Small optional tests. No real games compiled and no network access needed."""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
optax = pytest.importorskip("optax")
pytest.importorskip("flax")
pytest.importorskip("mahjax")


class GameState(NamedTuple):
    legal_action_mask: object
    rewards: object
    terminated: object
    truncated: object
    age: object


class TwoSeats:
    def init(self, key):
        return GameState(jnp.array([True, True]), jnp.zeros(2), False, False, 0)

    def step(self, state, action, key):
        return GameState(
            state.legal_action_mask,
            jnp.array([1.0, -1.0]) * action,
            action == 1,
            False,
            state.age + 1,
        )


def test_lane_selection_rng_autoreset_and_invalid_actions():
    from vlm_rl.parallel.tables import advance, reset

    env = TwoSeats()
    tables = reset(env, jax.random.PRNGKey(3), 2)
    assert not np.array_equal(*tables.keys)
    branches = tables.select(jnp.array([0, 1, 1, 1]))
    after, info = advance(env, branches, jnp.array([0, 1, 1, -1]))
    np.testing.assert_array_equal(info.illegal, [False, False, False, True])
    np.testing.assert_array_equal(info.terminal, [False, True, True, False])
    np.testing.assert_array_equal(after.state.age, [1, 0, 0, 1])
    np.testing.assert_array_equal(after.keys[1], after.keys[2])
    np.testing.assert_array_equal(after.state.rewards[1], [0, 0])
    np.testing.assert_array_equal(info.rewards[1], [1, -1])


def test_wt_idle_lane_preserves_rng_and_rejects_invalid_actions():
    from experiments.mahjong_jax_worker import reset_lane, step_lane

    env = TwoSeats()
    seeds = jnp.array([20, 25, 20, 25], dtype=jnp.uint32)
    tables = jax.vmap(lambda seed: reset_lane(env, seed))(seeds)
    step = jax.jit(jax.vmap(lambda t, a: step_lane(env, t, a)))
    next_tables, invalid = step(tables, jnp.array([-1, 1, -2, 2]))
    np.testing.assert_array_equal(invalid, [False, False, True, True])
    np.testing.assert_array_equal(next_tables.state.age, [0, 1, 0, 0])
    for i in (0, 2, 3):
        np.testing.assert_array_equal(next_tables.keys[i], tables.keys[i])
    assert not np.array_equal(next_tables.keys[1], tables.keys[1])
    # No terminal reset inside a WT batch. Seats finish at different times.
    held, invalid = step(next_tables, jnp.array([0, 0, 0, 0]))
    np.testing.assert_array_equal(invalid, [False, True, False, False])
    np.testing.assert_array_equal(held.keys[1], next_tables.keys[1])


def test_resume_recovers_learner_environment_and_rng(tmp_path):
    from flax.training.train_state import TrainState

    from experiments.mahjong_jax import restore, snapshot
    from vlm_rl.parallel.tables import advance, reset

    env = TwoSeats()
    key = jax.random.PRNGKey(61)
    initial = reset(env, key, 2)
    before = TrainState.create(
        apply_fn=None, params={"x": jnp.array(1.0)}, tx=optax.adam(0.1)
    )
    args = {"grads": {"x": jnp.array(0.25)}}
    trained = before.apply_gradients(**args)
    tables, _ = advance(env, initial, jnp.array([1, 0]))
    snapshot(tmp_path, 5, trained, tables, key)
    step, learner, live, restored = restore(tmp_path, before, initial, key + 1)
    assert step == 5

    def next_update(model, table, rng):
        actions = jax.random.randint(rng, (2,), 0, 2)
        return jax.tree.leaves(
            (model.apply_gradients(**args), advance(env, table, actions))
        )

    for a, b in zip(
        next_update(trained, tables, key),
        next_update(learner, live, restored),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_interleaved_payments_forced_events_and_boundaries():
    from vlm_rl.parallel.ppo import Path, estimates

    def batch(items):
        return jnp.array(items)[:, None]

    # Seat 0's payment on a forced turn must flow to its earlier decision.
    # Next game is cut short, then another incomplete rollout with no payment.
    p = Path(
        None,
        batch([[1, 1], [1, 1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]]),
        batch([0, 1, 1, 0, 0, 0, 0]),
        None,
        None,
        batch([2.0, 3.0, 99.0, 1.0, 10.0, 12.0, 20.0]),
        batch(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [4.0, -4.0],
                [8.0, -8.0],
                [100.0, -100.0],
                [2.0, -2.0],
                [0.0, 0.0],
            ]
        ),
        batch([False, False, False, True, False, False, False]),
        batch([False, False, False, False, True, False, False]),
        None,
    )
    a, target, valid = estimates(p, 0.5, 1.0)
    np.testing.assert_array_equal(
        valid[:, 0], [True, True, False, True, False, True, False]
    )
    np.testing.assert_allclose(a[valid], [6.5, -15.0, 7.0, 10.0])
    np.testing.assert_allclose(target[valid], [12.0, -12.0, 8.0, 22.0])


def test_histogram_clamps_both_ends_and_normalizes():
    from vlm_rl.parallel.ppo import histogram

    centers = jnp.linspace(-1.92, 1.92, 193)
    p = histogram(jnp.array([-3.0, -1.92, 0.0, 1.92, 3.0]), centers)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(p.argmax(-1), [0, 0, 96, 192, 192])
    np.testing.assert_allclose(p[0], p[1])
    np.testing.assert_allclose(p[-2], p[-1])


def test_kan_dora_visible_only_when_discard_becomes_the_decision():
    from vlm_rl.parallel.mahjong import discard_indicators

    r = SimpleNamespace(
        deck=jnp.arange(136),
        n_kan_doras=jnp.int32(0),
        dora_indicators=jnp.array([9, -1, -1, -1, -1]),
    )
    discard = jnp.zeros(87, bool).at[0].set(True)
    state = SimpleNamespace(
        round_state=r,
        players=SimpleNamespace(n_kan=jnp.array([1, 0, 0, 0])),
        terminated=jnp.bool_(False),
        truncated=jnp.bool_(False),
        legal_action_mask=discard,
    )
    visible, extra = discard_indicators(state)
    assert int(extra) == 7
    np.testing.assert_array_equal(visible, [9, 7, -1, -1, -1])
    for other in [37, 73, 74, 84]:
        state.legal_action_mask = discard.at[other].set(True)
        visible, extra = discard_indicators(state)
        assert int(extra) == -1
        np.testing.assert_array_equal(visible, r.dora_indicators)
