"""Compare state attention on a matched sequence of 4-8 player deals."""

import argparse
import json
import resource
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch

from experiments.dalmuti_attention import HAND_POOL_MODES, TableAttention
from experiments.dalmuti_league import League, LeagueEnv
from vlm_rl import ppo
from vlm_rl.envs.dalmuti import PASS, DalmutiEnv
from vlm_rl.rollout import collect_many
from vlm_rl.training import routing_loss


def update_policy(
    policy,
    optimizer,
    trajectories,
    microbatch,
    epochs=2,
    *,
    invalid_coef=0.0,
    reply_legality_coef=0.0,
):
    """Accumulate exact transition means, keeping each GAE trace intact."""
    # Score a deal with no decisions normally, but assign no PPO credit to
    # the arbitrary strategy sampled for its sole forced pass.
    trajectories = [
        t
        for t in trajectories
        if len(t.steps) != 1 or t.steps[0].obs.choices != (PASS,)
    ]
    if not trajectories:
        return 0.0
    config = ppo.PPO(gamma=1.0)
    total = sum(len(t.steps) for t in trajectories)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        balance = routing_loss(policy, trajectories)
        if balance is not None:
            balance.backward()
        for i in range(0, len(trajectories), microbatch):
            chunk = trajectories[i : i + microbatch]
            terms = ppo.terms(policy, chunk, config)
            loss = terms.combine(1, config.value_coef, config.entropy_coef)
            if invalid_coef:
                obs = [step.obs for path in chunk for step in path.steps]
                loss = loss + invalid_coef * policy.invalid_loss(obs)
            if reply_legality_coef:
                steps = [s for path in chunk for s in path.steps]
                loss = loss + reply_legality_coef * policy.reply_legality_loss(
                    [s.obs for s in steps], [s.slot for s in steps]
                )
            (loss * (sum(len(t.steps) for t in chunk) / total)).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return norm.item()


class DecisionEnv(DalmutiEnv):
    """At gamma=1, skipping forced passes preserves points but shortens GAE time."""

    _opening = False

    def reset(self, seed):
        self._opening = True
        try:
            return super().reset(seed)
        finally:
            self._opening = False

    def _advance(self):
        obs = super()._advance()
        # Occasionally the learner can only pass for the entire deal. reset()
        # has no done flag, so retain one real pass to deliver the final outcome.
        first = self.snapshot() if self._opening and obs.choices == (PASS,) else None
        while obs.choices == (PASS,):
            self._state.game.play(0)
            obs = super()._advance()
        if first is not None and not obs.choices:
            return self.restore(first)
        return obs


class LeagueDecisionEnv(DecisionEnv, LeagueEnv):
    """Keep the same learner decision clock in self-play."""


def collect(
    policy, seed, count, offset=0, skip_passes=False, league=None, save_states=False
):
    # No snapshots or guide in pure PPO. Rotate N across batches.
    sizes = iter(4 + (offset + j) % 5 for j in range(count))

    def factory():
        players = next(sizes)
        if league is not None:
            cls = LeagueDecisionEnv if skip_passes else LeagueEnv
            return cls(league, players=players)
        return (DecisionEnv if skip_passes else DalmutiEnv)(players)

    data = collect_many(factory, policy, range(seed, seed + count), 643, save_states)
    assert all(t.rollout.terminated for t in data)
    return data if save_states else [t.rollout for t in data]


def scores(paths):
    places = [(len(t.steps[0].obs.order), t.steps[-1].reward) for t in paths]
    return {
        "score": fmean(p / (n - 1) for n, p in places),
        "first": fmean(p == n - 1 for n, p in places),
        "by_players": {
            n: round(fmean(p / (n - 1) for k, p in places if k == n), 4)
            for n in sorted({k for k, _ in places})
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("architecture", choices=["unified", "split"])
    p.add_argument(
        "--group-attention",
        action="store_true",
        help="Read and compare all potential lead sets",
    )
    p.add_argument(
        "--hand-pool",
        choices=HAND_POOL_MODES,
        default="none",
        help="Add the hand token sum to the selected heads",
    )
    p.add_argument(
        "--play-features",
        action="store_true",
        help="Expose legal set sizes and recent public rank usage to the state encoder",
    )
    p.add_argument(
        "--seat-features",
        action="store_true",
        help="Explicit active seats, trick opener and unchallenged leader",
    )
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument(
        "--microbatch",
        type=int,
        default=2,
        help="Complete trajectories per backward pass",
    )
    p.add_argument("--evaluate", type=int, default=100)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--skip-passes",
        action="store_true",
        help="Advance through forced learner passes",
    )
    p.add_argument("--opponents", choices=["random", "league"], default="random")
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=128)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--resume",
        type=Path,
        help="Continue to --updates with the same architecture and schedule",
    )
    p.add_argument("--out", type=Path, default=Path("runs/dalmuti-compare"))
    args = p.parse_args()
    if (
        min(
            args.updates,
            args.episodes,
            args.microbatch,
            args.evaluate,
            args.interval,
            args.threads,
        )
        < 1
    ):
        p.error("all counts must be positive")
    if args.seed < 0 or args.updates * args.episodes >= 2**32:
        p.error("use nonnegative seeds and fewer than 2**32 deals")
    if args.snapshot_every < 1 or args.pool_size < 2:
        p.error("invalid league settings")
    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        p.error("CUDA is not visible to PyTorch")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    policy = (
        TableAttention(
            args.architecture,
            args.width,
            args.layers,
            play_features=args.play_features,
            seat_features=args.seat_features,
            hand_pool=args.hand_pool,
            group_attention=args.group_attention,
        )
        .to(args.device)
        .eval()
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    args.out.mkdir(exist_ok=True, parents=True)
    stem = f"{args.architecture}-{args.width}x{args.layers}-{args.seed}"
    if args.play_features:
        stem += "-play"
    if args.seat_features:
        stem += "-seats"
    if args.hand_pool != "none":
        stem += f"-hand-{args.hand_pool}"
    if args.group_attention:
        stem += "-groups"
    previous = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            state["attention"] != policy.config
            or state["seed"] != args.seed
            or state["skip_passes"] != args.skip_passes
            or state.get("episodes", args.episodes) != args.episodes
        ):
            p.error("checkpoint and training settings do not match")
        policy.load_state_dict(state["model"])
        previous = state["update"]
        if previous >= args.updates:
            p.error("updates must exceed resumed update")
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            if gpu and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
        else:
            print(
                json.dumps({"warm_start": previous, "optimizer_reset": True}),
                flush=True,
            )
            torch.manual_seed(args.seed + previous)
    league = League(args.pool_size) if args.opponents == "league" else None
    stored = state.get("league") if args.resume else None
    if stored is not None:
        if (
            league is None
            or stored["capacity"] != args.pool_size
            or stored["interval"] != args.snapshot_every
        ):
            p.error("resume with the saved league settings")
        league.load_models(stored["models"], policy)
    elif league is not None:
        league.publish(previous, policy)
    elapsed = 0.0
    steps = 0

    def report(**fields):
        print(
            json.dumps(
                dict(
                    model=stem,
                    device=args.device,
                    **fields,
                    rss_mib=round(
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                    ),
                    peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1)
                    if gpu
                    else None,
                )
            ),
            flush=True,
        )

    report(
        opponents=args.opponents,
        params=sum(p.numel() for p in policy.parameters()),
        episodes=args.episodes,
        threads=args.threads,
        microbatch=args.microbatch,
        skip_passes=args.skip_passes,
    )
    for update in range(previous + 1 if previous else 0, args.updates + 1):
        if update:
            start = perf_counter()
            offset = (update - 1) * args.episodes
            batch = collect(
                policy,
                args.seed + offset,
                args.episodes,
                offset,
                args.skip_passes,
                league,
            )
            rollout_sec = perf_counter() - start
            norm = update_policy(policy, optimizer, batch, args.microbatch)
            if league and update % args.snapshot_every == 0:
                league.publish(update, policy)
            if gpu:
                torch.cuda.synchronize()
            duration = perf_counter() - start
            elapsed += duration
            steps += sum(len(t.steps) for t in batch)
            report(
                update=update,
                pool=list(league.models) if league else [],
                train_seconds=round(elapsed, 3),
                decisions=steps,
                seconds=round(duration, 3),
                rollout_sec=round(rollout_sec, 3),
                grad=round(norm, 4),
            )
        if update % args.interval == 0 or update == args.updates:
            with torch.random.fork_rng(devices=[0] if gpu else []):
                torch.random.default_generator.manual_seed(997)
                if gpu:
                    torch.cuda.manual_seed(997)
                paths = []
                for i in range(0, args.evaluate, 50):
                    paths.extend(
                        collect(
                            policy,
                            2**32 + args.seed + i,
                            min(50, args.evaluate - i),
                            i,
                            args.skip_passes,
                        )
                    )
            report(eval_update=update, eval_games=len(paths), **scores(paths))
            torch.save(
                {
                    "model": policy.state_dict(),
                    "league": league.state(args.snapshot_every) if league else None,
                    "attention": policy.config,
                    "optimizer": optimizer.state_dict(),
                    "episodes": args.episodes,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if gpu else None,
                    "update": update,
                    "seed": args.seed,
                    "skip_passes": args.skip_passes,
                },
                args.out / f"{stem}-{update}.pt",
            )


if __name__ == "__main__":
    main()
