"""Generate deterministic single-hand or hanchan traces for conformance testing."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vlm_rl.parallel.mahjong import make_game
from vlm_rl.parallel.tables import reset


def traces(seed, size, steps, mode="single"):
    """Stress calls on alternating tables, keep other hands closed to test riichi."""
    env = make_game(mode)
    start = reset(env, jax.random.PRNGKey(seed), size)
    ids = jnp.arange(env.num_actions)
    closed = jnp.arange(size) % 2 == 0

    def move(tables, _):
        s, keys = tables
        next_keys, actions, walls = jnp.swapaxes(
            jax.vmap(lambda k: jax.random.split(k, 3))(keys), 0, 1
        )
        draw = s.round_state.last_draw
        # Use shanten only to exercise rule branches. This is a test driver.
        view = jax.vmap(env.observe)(s)
        shanten = view["discard_shanten"].min(-1)
        face = jnp.where(ids == 71, draw[:, None], ids)
        face = jnp.where(face >= 34, 4 + (face - 34) * 9, face)
        distance = jnp.take_along_axis(shanten, face.clip(0, 33), axis=1)
        noise = jax.vmap(lambda k: jax.random.uniform(k, (env.num_actions,)))(actions)
        score = jnp.where((ids < 37) | (ids == 71), -distance, 0.0)
        score = jnp.where((ids == 73) | (ids == 74), 10.0, score)
        score = jnp.where((ids == 72) | (ids == 85), 5.0, score)
        score = jnp.where(((ids >= 37) & (ids <= 70)) | (ids == 77), 4.0, score)
        score = jnp.where(ids == 84, jnp.where(closed[:, None], 3.0, -1.0), score)
        action = jnp.argmax(
            jnp.where(s.legal_action_mask, score + noise, -jnp.inf), axis=-1
        )
        new = jax.vmap(env.step)(s, action, walls)
        return type(tables)(new, next_keys), {
            "seat": s.current_player,
            "hand": s.players.hand_with_red,
            "wall": s.round_state.deck,
            "round": s.round_state.round,
            "honba": s.round_state.honba,
            "sticks": s.round_state.kyotaku,
            "legal": s.legal_action_mask,
            "action": action,
            "remaining": s.round_state.next_deck_ix - s.round_state.last_deck_ix + 1,
            "dora": view["dora_indicators"],
            "native_dora": s.round_state.dora_indicators,
            "done": new.terminated,
            "scores": new.round_state.score,
            "rewards": new.rewards,
        }

    _, rows = jax.lax.scan(move, start, None, length=steps)
    return dict(
        rows, deck=start.state.round_state.deck, dealer=start.state.current_player
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1138)
    ap.add_argument("--mode", choices=("single", "half"), default="single")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = jax.jit(lambda seed: traces(seed, args.size, args.steps, args.mode))(
        args.seed
    )
    data = jax.device_get(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data, seed=args.seed, mode=args.mode)
    print("complete", data["done"].any(axis=0).sum(), "/", args.size)


if __name__ == "__main__":
    main()
