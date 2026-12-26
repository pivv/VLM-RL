"""Native MahJax throughput with uniform legal actions and its released PPO network."""

import argparse
import json
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import mahjax
from mahjax.baselines.ppo_feature import features
from mahjax.baselines.ppo_network import ActorCritic
from mahjax.wrappers.auto_reset_wrapper import auto_reset


def measure(args, mode):
    policy = mode in ("ppo", "fp32", "forward")
    env = mahjax.make("red_4p", round_mode="half")
    play = jax.vmap(auto_reset(env.step, env.init))
    net = ActorCritic(
        env.num_actions,
        dtype=jnp.float32 if mode in ("fp32", "forward") else jnp.bfloat16,
    )
    key = jax.random.PRNGKey(args.seed)
    state = jax.jit(jax.vmap(env.init))(jax.random.split(key, args.tables))
    params = {}
    if policy:
        first = jax.tree.map(lambda t: t[0], state)
        params = net.init(
            jax.random.fold_in(key, 1), features(env.observe(first))[None]
        )
    bins = jnp.linspace(-3, 3, net.num_bins)
    if mode == "forward":
        # One dispatch per batch, pre-encoded input, both heads, no rollout scan.
        inputs = jax.vmap(lambda row: features(env.observe(row)))(state)
        run = jax.jit(net.apply)
        samples = []
        for i in range(args.repeats + 1):
            start = perf_counter()
            for _ in range(args.steps):
                outputs = jax.block_until_ready(run(params, inputs))
            if i:
                samples.append((perf_counter() - start) * 1000 / args.steps)
        if not all(jnp.isfinite(x).all() for x in outputs):
            raise RuntimeError("invalid network output")
        sizes = {
            k: sum(t.size for t in jax.tree.leaves(v))
            for k, v in params["params"].items()
        }
        return {
            "ms_per_batch": median(samples),
            "ms_per_step": median(samples) / args.tables,
            "parameters": sizes,
            "samples_ms_per_batch": samples,
        }

    def rollout(weights, states, rng):
        def one(s, k):
            sample, draw = jax.random.split(k)
            legal = s.legal_action_mask
            if mode != "rules":
                inputs = jax.vmap(lambda row: features(env.observe(row)))(s)
            if policy:
                logits, values = net.apply(weights, inputs)
                value = (jax.nn.softmax(values) * bins).sum(-1)
            else:
                logits, value = (
                    jnp.zeros_like(legal, dtype=float),
                    jnp.zeros(args.tables),
                )
                if mode == "features":
                    # Force materialization work without a network, using the
                    # same actions and environment path as the rules probe.
                    value = inputs.astype(jnp.float32).sum(axis=(1, 2))
            lp = jax.nn.log_softmax(jnp.where(legal, logits, -jnp.inf))
            action = jax.random.categorical(sample, lp)
            new = play(s, action, jax.random.split(draw, args.tables))
            valid = jnp.take_along_axis(legal, action[:, None], axis=1).all()
            return new, (
                action,
                value,
                valid,
                new.terminated.sum(),
                new.truncated.sum(),
            )

        return jax.lax.scan(one, states, jax.random.split(rng, args.steps))

    run = jax.jit(rollout)
    elapsed = []
    for i in range(args.repeats + 1):
        # Identical shape and complete synchronization, including compilation warm-up.
        k = jax.random.fold_in(key, 2)
        start = perf_counter()
        _, data = jax.block_until_ready(run(params, state, k))
        if i:
            elapsed.append(perf_counter() - start)
        _, value, valid, done, truncated = data
        if not valid.all() or truncated.any() or not jnp.isfinite(value).all():
            raise RuntimeError("invalid native rollout")
    seconds = median(elapsed)
    return {
        "seconds": seconds,
        "steps_per_second": args.tables * args.steps / seconds,
        "parameters": sum(x.size for x in jax.tree.leaves(params)),
        "finished_matches": int(done.sum()),
        "samples": elapsed,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("platform", choices=("cpu", "gpu"))
    p.add_argument("--tables", type=int, default=8)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=1000570000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("rules", "features", "ppo", "fp32", "forward"),
        default=["rules", "ppo"],
    )
    args = p.parse_args()
    if (
        min(args.tables, args.steps, args.repeats) <= 0
        or jax.default_backend() != args.platform
    ):
        p.error("check backend and positive counts")
    print(json.dumps(dict(device=str(jax.devices()[0]), **vars(args))), flush=True)
    for mode in args.modes:
        print("mahjax-" + mode, json.dumps(measure(args, mode)), flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
