"""Single-device vectorized self-play. Uses MahJax rules and our own Transformer."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training.train_state import TrainState

from vlm_rl.parallel import ppo
from vlm_rl.parallel.mahjong import make_game, tokenize
from vlm_rl.parallel.model import Policy
from vlm_rl.parallel.tables import benchmark, reset


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=("cpu", "gpu"))
    p.add_argument("task", choices=("bench", "features", "train", "resume"))
    p.add_argument("--out", type=Path, default=Path("runs/mj-jax-ppo"))
    p.add_argument("--tables", type=int, default=32)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--mode", choices=("single", "east", "half"), default="half")
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--save-every", type=int, default=4)
    p.add_argument("--native-dora", action="store_true")
    p.add_argument("--tile-context", action="store_true")
    a = p.parse_args(argv)
    if (
        min(a.tables, a.steps, a.updates, a.width, a.minibatch, a.epochs, a.save_every)
        < 1
    ):
        p.error("sizes must be positive")
    if a.task == "bench" and a.tile_context:
        p.error("bench only runs the environment, use features to time the encoder")
    if a.width % 4 or (
        a.task in ("train", "resume") and a.tables * a.steps % a.minibatch
    ):
        p.error("width must be divisible by 4 and rollout size by minibatch")
    return a


def snapshot(folder, iteration, train, tables, key):
    # MahJax structs aren't Flax structs. Save ordered leaves and reconstruct
    # with the pinned version's tree definition on restore.
    record = (iteration, train, jax.tree.leaves(tables), key)
    tmp = folder / "latest.tmp"
    tmp.write_bytes(serialization.to_bytes(jax.device_get(record)))
    tmp.replace(folder / "latest.msgpack")


def restore(folder, train, tables, key):
    leaves, tree = jax.tree.flatten(tables)
    i, train, leaves, key = serialization.from_bytes(
        (0, train, leaves, key), (folder / "latest.msgpack").read_bytes()
    )
    return (
        int(i),
        jax.device_put(train),
        jax.device_put(tree.unflatten(leaves)),
        jax.device_put(key),
    )


def train(args, env, tables, key):
    config = {
        k: v for k, v in vars(args).items() if k not in ("task", "out", "save_every")
    }
    if not args.tile_context:
        config.pop("tile_context", None)
    cfg_file = args.out / "config.json"
    if args.task == "resume":
        if json.loads(cfg_file.read_text()) != config:
            raise ValueError("resume requires the same training configuration")
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        cfg_file.write_text(json.dumps(config, indent=2) + "\n")

    batch_tokens = jax.vmap(lambda o: tokenize(o, tile_features=args.tile_context))
    net = Policy(args.width)
    centers = jnp.linspace(-1.92, 1.92, net.bins)

    def apply(params, obs):
        return net.apply(params, batch_tokens(obs))

    def initialize(k, table):
        return net.init(k, batch_tokens(jax.vmap(env.observe)(table)))

    key, init_key = jax.random.split(key)
    params = jax.jit(initialize)(init_key, tables.select(jnp.array([0])).state)
    print("parameters", sum(a.size for a in jax.tree.leaves(params)))
    batches = args.tables * args.steps // args.minibatch * args.epochs
    lr = optax.linear_schedule(3e-4, 3e-5, max(1, args.updates * batches - 1))
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    train = TrainState.create(apply_fn=apply, params=params, tx=tx)
    iteration = 0
    if args.task == "resume":
        iteration, train, tables, key = restore(args.out, train, tables, key)
    else:
        snapshot(args.out, 0, train, tables, key)
    draw = jax.jit(
        lambda p, t, k: ppo.collect(env, apply, p, t, k, args.steps, centers, 500.0)
    )
    optimize = jax.jit(
        lambda s, b, k, c: ppo.update(
            s,
            b,
            k,
            centers,
            minibatch=args.minibatch,
            epochs=args.epochs,
            entropy_coef=c,
        )
    )
    for i in range(iteration + 1, args.updates + 1):
        start = perf_counter()
        key, opt_key = jax.random.split(key)
        (tables, key), path = draw(train.params, tables, key)
        coef = 0.03 - 0.025 * (i - 1) / max(1, args.updates - 1)
        train, stats = optimize(train, path, opt_key, jnp.float32(coef))
        stats = {k: v.item() for k, v in jax.device_get(stats).items()}
        if stats["illegal"] or not all(map(math.isfinite, stats.values())):
            raise RuntimeError(f"invalid rollout or loss at update {i}")
        seconds = perf_counter() - start
        stats.update(
            iteration=i,
            steps=args.tables * args.steps,
            seconds=seconds,
            steps_per_second=args.tables * args.steps / seconds,
        )
        print(json.dumps(stats), flush=True)
        (args.out / f"step-{i:05}.json").write_text(json.dumps(stats, indent=2) + "\n")
        if i % args.save_every == 0 or i == args.updates:
            snapshot(args.out, i, train, tables, key)


def main():
    args = parse()
    devices = jax.local_devices()
    if devices[0].platform != args.device:
        raise RuntimeError(f"requested {args.device}, found {devices[0]}")
    env = make_game(args.mode, local_dora=not args.native_dora)
    key, init_key = jax.random.split(jax.random.PRNGKey(args.seed))
    tables = jax.jit(lambda k: reset(env, k, args.tables))(init_key)
    print(
        "device",
        tables.keys.device,
        "action_mask",
        tables.state.legal_action_mask.shape,
    )
    if args.task == "features":
        # Time the exact same observed hands with and without extra decision
        # features. Synchronize every batch and exclude compilation.
        obs = jax.jit(jax.vmap(env.observe))(tables.state)
        for enabled in (False, True):

            def build(o, enabled=enabled):
                return tokenize(o, tile_features=enabled)

            run_features = jax.jit(jax.vmap(build))
            result = jax.block_until_ready(run_features(obs))
            durations = []
            for _ in range(args.updates):
                start = perf_counter()
                jax.block_until_ready(run_features(obs))
                durations.append(perf_counter() - start)
            from statistics import median

            sec = median(durations)
            print(
                json.dumps(
                    {
                        "tile_context": enabled,
                        "batch_shape": list(result.objects.shape),
                        "batch_ms": 1000 * sec,
                        "us_per_table": 1e6 * sec / args.tables,
                        "tables_per_second": args.tables / sec,
                    }
                ),
                flush=True,
            )
        return
    if args.task != "bench":
        return train(args, env, tables, key)
    run = jax.jit(lambda t, k: benchmark(env, t, k, args.steps))
    for i in range(args.updates):
        start = perf_counter()
        (tables, key), counts = run(tables, key)
        games, cuts, illegal, choices = jax.device_get(counts).tolist()
        if illegal:
            raise RuntimeError("illegal simulated action")
        elapsed = perf_counter() - start
        print(
            json.dumps(
                {
                    "iteration": i + 1,
                    "includes_compile": i == 0,
                    "finished": games,
                    "truncated": cuts,
                    "illegal": illegal,
                    "choices": choices,
                    "seconds": elapsed,
                    "steps_per_second": args.tables * args.steps / elapsed,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
