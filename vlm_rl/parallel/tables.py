"""Functional batches of turn-based games. All large arrays stay on device."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Tables(NamedTuple):
    state: object
    keys: jax.Array  # one independent environment RNG per table

    def select(self, indices):
        """Copy lanes for a branch. Repeated indices also copy future game RNG."""
        return jax.tree.map(lambda array: array[indices], self)


class Step(NamedTuple):
    rewards: jax.Array  # [batch, seats], in the original game's units
    terminal: jax.Array
    truncated: jax.Array
    illegal: jax.Array


def reset(env, key, size):
    def lane(i):
        game, carry = jax.random.split(jax.random.fold_in(key, i))
        return Tables(env.init(game), carry)

    return jax.vmap(lane)(jnp.arange(size))


def advance(env, tables, actions):
    """Apply simultaneous table actions. Keep the last settlement before reset."""
    state, keys = tables
    legal = state.legal_action_mask
    valid = (actions >= 0) & (actions < legal.shape[1])
    valid &= legal[jnp.arange(actions.size), actions.clip(0, legal.shape[1] - 1)]
    # Never let negative indices silently act as a legal last action. The caller
    # rejects the entire update on any invalid sample.
    actions = jnp.where(valid, actions, jnp.argmax(legal, axis=1))
    next_keys, game_keys, reset_keys = jnp.swapaxes(
        jax.vmap(lambda k: jax.random.split(k, 3))(keys), 0, 1
    )
    new = jax.vmap(env.step)(state, actions, game_keys)
    info = Step(new.rewards, new.terminated, new.truncated, ~valid)
    done = info.terminal | info.truncated

    def restart():
        fresh = jax.vmap(env.init)(reset_keys)
        return jax.tree.map(
            lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
            fresh,
            new,
        )

    state = jax.lax.cond(done.any(), restart, lambda: new)
    return Tables(state, next_keys), info


def benchmark(env, tables, key, steps):
    """Time rule execution and legal sampling, with no model or weights."""

    def one(carry, _):
        t, rng = carry
        rng, sample = jax.random.split(rng)
        mask = t.state.legal_action_mask
        action = jax.random.categorical(sample, jnp.where(mask, 0.0, -jnp.inf))
        t, result = advance(env, t, action)
        return (t, rng), jnp.stack(
            (
                result.terminal.sum(),
                result.truncated.sum(),
                result.illegal.sum(),
                (mask.sum(-1) > 1).sum(),
            )
        )

    end, counts = jax.lax.scan(one, (tables, key), None, length=steps)
    return end, counts.sum(0)
