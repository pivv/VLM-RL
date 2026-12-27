"""Isolated benchmark of the unmodified upstream MahJax PPO example."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

REV = "f4f1b8003878abdcd7ba842c568b557aa7ecb7e1"
SOURCE = Path("runs/refs/mahjax-f4f1b800/examples/ppo")
DIGESTS = {
    "feature.py": "04928f9195fca82426037e7ce2f7e6822ffecb88ba1cbb6f0490550ef25dc3d6",
    "network.py": "e3dc98e9faedcff521136170bdcc03c20cc2a08b754d167327e32c3ec22b95fb",
    "ppo.py": "6110ec834c5033d0dfa1e4466ffdad82ed368335ee4202fadf455b79380c3441",
}


def source(folder, fetch=False):
    for name, digest in DIGESTS.items():
        path = folder / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not fetch:
            raise ValueError(
                f"Missing or changed {path}. Run compare-speed --prepare on the connected node."
            )
        from urllib.request import urlopen

        url = f"https://raw.githubusercontent.com/nissymori/mahjax/{REV}/examples/ppo/{name}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected upstream file {name}")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def run(args):
    import importlib.metadata

    import jax
    import jax.numpy as jnp
    import mahjax
    import numpy as np

    if (
        len(jax.local_devices()) != args.devices
        or jax.default_backend() != args.platform
    ):
        raise ValueError(
            f"Expected {args.devices} {args.platform} devices. JAX found {jax.local_devices()}"
        )
    source(args.source)
    version = importlib.metadata.version("mahjax")
    if version != "0.4.1":
        raise ValueError(f"Expected mahjax 0.4.1, found {version} at {mahjax.__file__}")
    batch = args.tables * args.devices
    if batch * args.steps % args.minibatch or args.minibatch % args.devices:
        raise ValueError(
            "Global minibatch must divide the rollout and split evenly across devices"
        )
    sys.path.insert(0, str(args.source.resolve()))
    # The official example constructs its config from sys.argv at import.
    sys.argv = [
        "ppo.py",
        f"num_envs={batch}",
        f"num_steps={args.steps}",
        f"minibatch_size={args.minibatch}",
        f"seed={args.seed}",
    ]
    p = importlib.import_module("ppo")
    if Path(p.__file__).resolve() != (args.source / "ppo.py").resolve():
        raise RuntimeError("wrong MahJax PPO import")
    key, weights_key, deal_key = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    env = jax.pmap(jax.vmap(p.env.init))(
        jax.random.split(deal_key, (args.devices, args.tables))
    )
    params = p.network.init(
        weights_key, p.features(p.env.observe(p.env.init(deal_key)))[None]
    )
    opt = p.optax.adamw(p.switch(p.cfg.lr, p.cfg.lr_final), eps=1e-5)
    learner = p.TrainState.create(apply_fn=p.network.apply, params=params, tx=opt)
    learner = jax.tree.map(lambda x: jnp.stack([x] * args.devices), learner)
    jax.block_until_ready((learner, env))
    probe = jax.pmap(p.rollout, axis_name="gpu")
    learn = jax.pmap(p.update, axis_name="gpu")

    # Replay recorded actions with the original environment keys. Separately
    # replay network inputs and the categorical sampler on the same observations.
    # These timed probes are standalone experiments, not additive components.
    @jax.pmap
    def environment(state, actions, rng):
        def tick(s, args):
            action, k = args
            next_key = jax.random.split(k)[1]
            obs = jax.vmap(p.env.observe)(s)
            nxt = jax.vmap(p.env_step)(
                s, action, jax.random.split(next_key, args_tables)
            )
            return nxt, (obs, nxt.terminated, nxt.rewards)

        return jax.lax.scan(tick, state, (actions, jax.random.split(rng, args_steps)))

    @jax.pmap
    def inference(params, obs, legal, rng):
        def tick(carry, inputs):
            view, mask, k = inputs
            logits, value = p.network.apply(params, jax.vmap(p.features)(view))
            logp = p.log_policy(logits, mask)
            action = jax.random.categorical(jax.random.split(k)[0], logp)
            return carry, (
                action,
                p.select(logp, action),
                (jax.nn.softmax(value) * p.BINS).sum(1),
            )

        return jax.lax.scan(
            tick, None, (obs, legal, jax.random.split(rng, args_steps))
        )[1]

    args_tables, args_steps = args.tables, args.steps
    agreements = []
    samples = {}
    warmup = {}
    matches = []

    def timed(name, i, fn, *inputs):
        print(
            f"MahJax {name}  " + ("컴파일 및 예열" if not i else f"{i}/{args.repeats}"),
            flush=True,
        )
        t0 = perf_counter()
        out = jax.block_until_ready(fn(*inputs))
        elapsed = perf_counter() - t0
        if not i:
            warmup[name] = elapsed
        else:
            samples.setdefault(name, []).append(elapsed)
        return out

    # Keep the reference train_step intact. Isolate collection and update
    # in a second pass, where materializing transitions costs extra memory.
    for split in (False, True):
        ts, states, rng = learner, env, key
        for i in range(args.repeats + 1):
            rng, k = jax.random.split(rng)
            keys = jax.block_until_ready(jax.random.split(k, args.devices))
            if split:
                a, b = jax.block_until_ready(
                    jax.vmap(jax.random.split)(keys).swapaxes(0, 1)
                )
                previous = states
                states, transitions = timed("rollout", i, probe, ts.params, states, a)
                old_params = ts.params
                ts, metrics = timed("update", i, learn, ts, transitions, b)
                env_result = timed(
                    "env_observe_step", i, environment, previous, transitions.action, a
                )
                _, done, rewards = env_result[1]
                if not bool(jnp.all(done == transitions.done)) or not bool(
                    jnp.all(rewards / p.REWARD_SCALE == transitions.reward)
                ):
                    raise RuntimeError(
                        "MahJax replay changed the terminal flags or rewards"
                    )
                del env_result, done, rewards
                choices, _, _ = timed(
                    "features_policy_sample",
                    i,
                    inference,
                    old_params,
                    transitions.obs,
                    transitions.legal,
                    a,
                )
                if i:
                    agreements.append(float((choices == transitions.action).mean()))
                    matches.append(int(transitions.done.sum()))
                del transitions
            else:
                ts, states, metrics = timed(
                    "train_step", i, p.train_step, ts, states, keys
                )
            if not all(
                np.isfinite(np.asarray(metrics[k])).all()
                for k in ("policy_loss", "value_loss", "entropy")
            ):
                raise RuntimeError(
                    "nonfinite MahJax losses. Very short rollouts or tiny minibatches "
                    "can leave no known GAE targets. Retry with --steps 256 --minibatch 2048."
                )
    rows = batch * args.steps
    return {
        "revision": REV,
        "mahjax": version,
        "jax": jax.__version__,
        "devices": [d.device_kind for d in jax.devices()],
        "per_device": args.tables,
        "horizon": args.steps,
        "minibatch": args.minibatch,
        "rows": rows,
        "seed": args.seed,
        "parameters": sum(x.size for x in jax.tree.leaves(params)),
        "samples": samples,
        "cold_seconds": warmup,
        "split_matches": matches,
        "probe_action_agreement": agreements,
        "median_seconds": {k: median(v) for k, v in samples.items()},
    }


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--source", type=Path, default=SOURCE)
    cmd.add_argument("--devices", type=int, default=2)
    cmd.add_argument("--platform", choices=["cpu", "gpu"], default="gpu")
    cmd.add_argument("--tables", type=int, default=1024)
    cmd.add_argument("--minibatch", type=int, default=2048)
    cmd.add_argument("--steps", type=int, default=256)
    cmd.add_argument("--repeats", type=int, default=4)
    cmd.add_argument("--seed", type=int, default=1222)
    cmd.add_argument("--result", type=Path, required=True)
    args = cmd.parse_args()
    if min(args.devices, args.tables, args.minibatch, args.steps, args.repeats) < 1:
        cmd.error("Expected positive sizes and repeats")
    data = run(args)
    args.result.write_text(json.dumps(data, allow_nan=False, indent=2))
    print(data["median_seconds"], flush=True)


if __name__ == "__main__":
    main()
