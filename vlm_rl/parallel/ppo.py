"""JAX implementation of the repository's clipped PPO and histogram value loss.

The simulator is the only owner of hidden state. The model gets seat views,
and the optimizer gets decisions and rewards only, never full game states.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from .tables import advance


class Path(NamedTuple):
    obs: object
    legal: jax.Array
    player: jax.Array
    action: jax.Array
    old_logp: jax.Array
    value: jax.Array
    rewards: jax.Array
    terminal: jax.Array
    truncated: jax.Array
    illegal: jax.Array


def evaluate(apply, params, obs, mask, centers):
    logits, hist = apply(params, obs)
    logp = jax.nn.log_softmax(jnp.where(mask, logits, -1e9))
    return logp, jax.nn.softmax(hist) @ centers, hist


def pick(x, ids):
    return jnp.take_along_axis(x, ids[..., None], axis=-1)[..., 0]


def collect(env, apply, params, tables, key, steps, centers, reward_scale):
    def step(carry, _):
        live, rng = carry
        rng, sample = jax.random.split(rng)
        obs = jax.vmap(env.observe)(live.state)
        mask = live.state.legal_action_mask
        lp, v, _ = evaluate(apply, params, obs, mask, centers)
        a = jax.random.categorical(sample, lp)
        new, info = advance(env, live, a)
        path = Path(
            obs,
            mask,
            live.state.current_player,
            a,
            pick(lp, a),
            v,
            info.rewards / reward_scale,
            info.terminal,
            info.truncated,
            info.illegal,
        )
        return (new, rng), path

    return jax.lax.scan(step, (tables, key), None, length=steps)


def estimates(path, policy_lambda, value_lambda):
    """Undiscounted, seat-local GAE for interleaved decisions.

    Accumulate payments even on other seats' turns. At an unfinished window
    the last decision of each seat has no next seat value and is excluded.
    Its observed V still bootstraps the preceding decision. Forced events
    contribute payments but do not add an extra lambda decay.
    """
    zero = jnp.zeros_like(path.rewards[0])
    initial = (zero, zero, zero, zero, jnp.zeros_like(zero, dtype=bool))

    def step(carry, inputs):
        seat, v, reward, end, cut, choice = inputs
        pending, bootstrap, a, b, known = carry
        boundary = (end | cut)[:, None]
        known = jnp.where(boundary, end[:, None], known)
        pending = reward + jnp.where(boundary, 0.0, pending)
        delta = pending + jnp.where(boundary, 0.0, bootstrap) - v[:, None]
        new_a = delta + policy_lambda * jnp.where(boundary, 0.0, a)
        new_b = delta + value_lambda * jnp.where(boundary, 0.0, b)
        update = (seat[:, None] == jnp.arange(zero.shape[1])) & choice[:, None]
        valid = update & known
        a = jnp.where(update, jnp.where(valid, new_a, 0.0), a)
        b = jnp.where(update, jnp.where(valid, new_b, 0.0), b)
        carry = (
            jnp.where(update, 0.0, pending),
            jnp.where(update, v[:, None], bootstrap),
            a,
            b,
            known | update,
        )
        return carry, (pick(a, seat), pick(b, seat) + v, valid.any(-1))

    inputs = (
        path.player,
        path.value,
        path.rewards,
        path.terminal,
        path.truncated,
        path.legal.sum(-1) > 1,
    )
    _, result = jax.lax.scan(step, initial, inputs, reverse=True)
    return jax.lax.stop_gradient(result)


def histogram(targets, centers):
    spacing = centers[1] - centers[0]
    edges = jnp.concatenate((centers - spacing / 2, centers[-1:] + spacing / 2))
    y = targets.clip(centers[0], centers[-1])
    p = jnp.diff(jax.scipy.special.ndtr((edges - y[:, None]) / (0.75 * spacing)))
    return p / p.sum(-1, keepdims=True)


def update(
    learner,
    path,
    key,
    centers,
    *,
    minibatch,
    epochs,
    entropy_coef,
    policy_lambda=0.8,
    value_lambda=0.95,
    clip=0.2,
):
    adv, targets, valid = estimates(path, policy_lambda, value_lambda)
    n = jnp.maximum(1, valid.sum())
    adv = adv - (adv * valid).sum() / n
    adv = adv / jnp.sqrt((adv**2 * valid).sum() / n + 1e-8)
    rows = jax.tree.map(
        lambda x: x.reshape((-1, *x.shape[2:])),
        (path.obs, path.legal, path.action, path.old_logp, adv, targets, valid),
    )

    def loss(params, batch):
        obs, legal, actions, old, advantage, target, keep = batch
        lp, _, hist = evaluate(learner.apply_fn, params, obs, legal, centers)
        ratio = jnp.exp(pick(lp, actions) - old)
        policy = -jnp.minimum(
            ratio * advantage, ratio.clip(1 - clip, 1 + clip) * advantage
        )
        critic = optax.softmax_cross_entropy(hist, histogram(target, centers))
        entropy = -(jnp.exp(lp) * lp).sum(-1)
        raw = jnp.stack((policy, critic, entropy)) @ keep.astype(jnp.float32)
        obj = raw[0] + 0.5 * raw[1] - entropy_coef * raw[2]
        return obj / jnp.maximum(keep.sum(), 1), raw

    def optimize(state, ix):
        batch = jax.tree.map(lambda x: x[ix], rows)
        (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(state.params, batch)
        state = jax.lax.cond(
            batch[-1].any(), lambda: state.apply_gradients(grads=grad), lambda: state
        )
        return state, stats

    ix = jax.vmap(lambda k: jax.random.permutation(k, valid.size))(
        jax.random.split(key, epochs)
    )
    new, stats = jax.lax.scan(optimize, learner, ix.reshape(-1, minibatch))
    actor, critic, entropy = stats.sum(0) / (epochs * n)
    return new, {
        "valid": valid.sum(),
        "actor": actor,
        "critic": critic,
        "entropy": entropy,
        "finished": path.terminal.sum(),
        "truncated": path.truncated.sum(),
        "illegal": path.illegal.sum(),
        "payments": (path.rewards != 0).any(-1).sum(),
    }
