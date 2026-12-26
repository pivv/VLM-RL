"""Single-device batched MahJax state owner for the WT collector.

Keep JAX and PyTorch in separate interpreters (CUDA 12 and 13 respectively).
Only trusted parent/child processes share the inherited anonymous socket.
"""

import sys
from multiprocessing.connection import Connection

import jax
import jax.numpy as jnp
import numpy as np

from vlm_rl.parallel.mahjong import discard_indicators, make_game
from vlm_rl.parallel.tables import Tables


def reset_lane(env, seed):
    key, future = jax.random.split(jax.random.PRNGKey(seed))
    return Tables(env.init(key), future)


def step_lane(env, table, action):
    """-1 holds an entire lane including its future wall key."""
    state, key = table
    future, draw = jax.random.split(key)
    active = action != -1
    safe = jnp.clip(action, 0, state.legal_action_mask.size - 1)
    valid = (safe == action) & state.legal_action_mask[safe] & ~state.terminated
    after = Tables(env.step(state, safe, draw), future)
    updated = jax.tree.map(
        lambda new, old: jnp.where(active & valid, new, old), after, table
    )
    return updated, active & ~valid


def view(table):
    state = table.state
    r = state.round_state
    return {
        "seat": state.current_player,
        "legal": state.legal_action_mask,
        "done": state.terminated,
        "truncated": state.truncated,
        "scores": r.score,
        "round": r.round,
        "honba": r.honba,
        "remaining": r.next_deck_ix - r.last_deck_ix + 1,
        "dora": discard_indicators(state)[0],
        "hand": state.players.hand_with_red[state.current_player],
    }


def serve(pipe, platform):
    if jax.default_backend() != platform:
        raise RuntimeError(f"Expected {platform}, got {jax.devices()}")
    env = make_game()
    reset = jax.jit(jax.vmap(lambda seed: reset_lane(env, seed)))
    step = jax.jit(jax.vmap(lambda t, a: step_lane(env, t, a)))
    read = jax.jit(jax.vmap(view))
    pipe.send(str(jax.devices()[0]))
    while (request := pipe.recv()) is not None:
        kind, data = request
        if kind == "reset":
            tables = reset(jnp.asarray(data, dtype=jnp.uint32))
            walls = True
        elif kind == "step":
            actions, walls = data
            tables, invalid = step(tables, jnp.asarray(actions, dtype=jnp.int32))
        else:
            raise ValueError(kind)
        frame = read(tables)
        if kind == "step":
            frame["illegal"] = invalid
        # Only the environment adapter needs the wall at a deal. Never send
        # it to the model, the PPO buffer, or logging.
        if walls:
            frame["deck"] = tables.state.round_state.deck
        host = jax.device_get(frame)
        if np.any(host["truncated"]) or np.any(host.get("illegal", False)):
            raise RuntimeError("Illegal or truncated MahJax transition")
        pipe.send(host)


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as conn:
        serve(conn, sys.argv[2])
