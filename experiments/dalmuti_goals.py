"""One manager action per Dalmuti deal, with a goal-conditioned PPO worker."""

import argparse
import json
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical

from experiments.dalmuti import attention_policy
from experiments.dalmuti_attention import HAND_POOL_MODES, TableAttention
from experiments.dalmuti_compare import (
    DecisionEnv,
    LeagueDecisionEnv,
    collect,
    scores,
    update_policy,
)
from experiments.dalmuti_factors import ORDERS, PRIORS
from experiments.dalmuti_league import League
from vlm_rl import ppo
from vlm_rl.envs.dalmuti import JESTER
from vlm_rl.rollout import PolicyStep, Rollout
from vlm_rl.transformer import DiscreteActorCritic


class Worker(TableAttention):
    """Keep the goal outside the game. PPO replays the sampled ID at each step."""

    def __init__(self, config, goals):
        super().__init__(**config)
        width = config["width"]
        self.goal = nn.Embedding(goals, width)
        nn.init.normal_(self.goal.weight, std=0.5)

    def _inputs(self, observations):
        states, goals = zip(*observations, strict=True)
        return super()._inputs(states), torch.tensor(goals, device=self.readout.device)

    def forward(self, inputs):
        board, ids = inputs
        return super().forward(board, goal=self.goal(ids))


class Manager(DiscreteActorCritic):
    def __init__(self, config, goals):
        super().__init__()
        self.worker = Worker(config, goals)
        self.actor = nn.Linear(config["width"], goals)
        self.critic = nn.Linear(config["width"], 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def _inputs(self, observations):
        return TableAttention._inputs(self.worker, observations)

    def forward(self, inputs):
        h = self.worker.encode(inputs)
        return self.actor(h), self.critic(h).squeeze(-1)

    def opponent_input(self, obs, rng, goals):
        """Keep the choice on the table, never on the shared frozen model."""
        key = (obs.hand_number, obs.seat)
        if key not in goals:
            logits, _ = self(self._inputs([obs]))
            p = logits[0].softmax(0).tolist()
            goals[key] = rng.choices(range(len(p)), p)[0]
        return self.worker, (obs, goals[key])


class GoalLeagueEnv(LeagueDecisionEnv):
    """Each frozen opponent samples once per deal, even for repeated generations."""

    def reset(self, seed):
        self.opponent_goals = {}
        return super().reset(seed)

    def _opponent_input(self, obs, rng):
        manager, _ = super()._opponent_input(obs, rng)
        return manager.opponent_input(obs, rng, self.opponent_goals)

    def snapshot(self):
        return super().snapshot(), self.opponent_goals.copy()

    def restore(self, snapshot, *, seed=None):
        state, goals = snapshot
        obs = super().restore(state, seed=seed)
        self.opponent_goals = goals.copy()
        return obs


@torch.no_grad()
def deals(model, seed, count, offset=0, *, force=None, league=None):
    """First observation is the first learner turn, possibly revolution or tax."""
    sizes = [4 + (offset + i) % 5 for i in range(count)]
    envs = [
        GoalLeagueEnv(league, players=n) if league is not None else DecisionEnv(n)
        for n in sizes
    ]
    initial = [env.reset(seed + i) for i, env in enumerate(envs)]
    obs = initial.copy()
    plans = model.act_batch(initial)
    ids = [a for a, _, _ in plans] if force is None else [force] * count
    paths = [[] for _ in initial]
    active = list(range(count))
    while active:
        inputs = [(obs[i], ids[i]) for i in active]
        samples = model.worker.act_batch(inputs)
        ongoing = []
        for i, x, (a, logp, v) in zip(active, inputs, samples, strict=True):
            out = envs[i].step(a)
            paths[i].append(PolicyStep(x, a, out.reward, logp, v))
            obs[i] = out.observation
            if out.truncated:
                raise RuntimeError("expected complete deals")
            if not out.terminated:
                ongoing.append(i)
        active = ongoing
    # Gamma=1 and one terminal reward. Each manager trace has one transition.
    workers = [Rollout(tuple(path), 0.0, True, False) for path in paths]
    if force is not None:
        return [], workers
    managers = [
        Rollout(
            (PolicyStep(o, g, sum(s.reward for s in path), lp, v),), 0.0, True, False
        )
        for o, (g, lp, v), path in zip(initial, plans, paths, strict=True)
    ]
    return managers, workers


def update(model, optimizer, managers, workers, microbatch, epochs=2):
    if not managers or len(managers) != len(workers):
        raise ValueError("need one sampled strategy per deal")
    cfg = ppo.PPO(gamma=1.0)
    total = sum(len(r.steps) for r in workers)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        upper = ppo.terms(model, managers, cfg)
        upper.combine(1, cfg.value_coef, cfg.entropy_coef).backward()
        for i in range(0, len(workers), microbatch):
            part = workers[i : i + microbatch]
            lower = ppo.terms(model.worker, part, cfg)
            weight = sum(len(r.steps) for r in part) / total
            (weight * lower.combine(1, cfg.value_coef, cfg.entropy_coef)).backward()
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return norm.item()


@torch.no_grad()
def evaluate(model, seed, count, league=None):
    managers = []
    for i in range(0, count, 50):
        n = min(50, count - i)
        if isinstance(model, Manager):
            managers.extend(deals(model, seed + i, n, i, league=league)[0])
        else:
            managers.extend(collect(model, seed + i, n, i, True, league))
    result = scores(managers)
    if hasattr(model, "legal_log_mass") and getattr(model, "decoder", None) is None:
        obs = [s.obs for path in managers for s in path.steps]
        masses = torch.cat(
            [
                model.legal_log_mass(model._inputs(obs[i : i + 64]))
                for i in range(0, len(obs), 64)
            ]
        )
        result.update(
            raw_invalid_mass=float((-masses.expm1()).mean()),
            invalid_loss=float(-masses.mean()),
        )
    if getattr(model, "ste", False):
        result["routes"] = model.route_metrics(
            [s.obs for path in managers for s in path.steps],
            slots=[s.slot for path in managers for s in path.steps]
            if hasattr(model, "act_routed_batch")
            else None,
        )
    if isinstance(model, Manager):
        steps = [p.steps[0] for p in managers]
        logits, _ = model(model._inputs([s.obs for s in steps]))
        prob = logits.softmax(-1)
        result.update(
            entropy=Categorical(logits=logits).entropy().mean().item(),
            most_used=float(prob.mean(0).max()),
            goal_counts=torch.tensor([s.action for s in steps])
            .bincount(minlength=logits.size(1))
            .tolist(),
        )
    return result


def fork_film(checkpoint, model):
    """Add just the identity FiLM parameters to a sampled Decoder run."""
    cfg = checkpoint["attention"]
    if "strategy_film" in cfg or model.config != dict(cfg, strategy_film=True):
        raise ValueError("expected a matching Decoder checkpoint without FiLM")
    base = attention_policy(cfg)
    params = list(dict(base.named_parameters()))
    added = {
        k: v for k, v in model.state_dict().items() if k.startswith("decoder.film.")
    }
    if not added or list(dict(model.named_parameters())) != params + list(added):
        raise ValueError("FiLM must only append parameters to the existing optimizer")
    # Adam restores by position. New indices have no moments until their first step.
    (group,) = checkpoint["optimizer"]["param_groups"]
    if group["params"] != list(range(len(params))):
        raise ValueError("expected a single Adam group in model order")
    result = dict(checkpoint, attention=model.config, model=checkpoint["model"] | added)
    result["optimizer"] = dict(
        checkpoint["optimizer"],
        param_groups=[dict(group, params=list(range(len(params) + len(added))))],
    )
    if pool := checkpoint.get("league"):
        result["league"] = dict(
            pool, models={k: v | added for k, v in pool["models"].items()}
        )
    return result


def large_leads(paths):
    """Count all opportunities, including leads where the learner chose a different rank."""
    chances = taken = 0
    for path in paths:
        for step in path.steps:
            obs = step.obs
            if obs.table or JESTER in obs.hand or len(obs.choices) < 2:
                continue
            if obs.choices[0].kind != "play":
                continue
            size = max(Counter(obs.hand).values())
            if size >= 6:
                chances += 1
                taken += len(obs.choices[step.action].cards) == size
    return {"opportunities": chances, "max_played": taken}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goals", type=int, default=16, help="0 for vanilla PPO")
    p.add_argument(
        "--group-attention",
        action="store_true",
        help="Read and compare all potential lead sets",
    )
    p.add_argument(
        "--hand-pool",
        choices=HAND_POOL_MODES,
        default="none",
        help="Add the hand token sum to the playing policy's selected heads",
    )
    p.add_argument("--learned-slots", type=int, default=0)
    film = p.add_mutually_exclusive_group()
    film.add_argument(
        "--strategy-film",
        action="store_true",
        help="Train the Decoder with strategy FiLM from initialization",
    )
    film.add_argument(
        "--film-from",
        type=Path,
        help="Fork a sampled Decoder into a separate run with identity strategy FiLM",
    )
    p.add_argument(
        "--exploration-epsilon",
        type=float,
        default=0.0,
        help="Uniform legal move mass in sampled PPO training (excluded from evaluation)",
    )
    p.add_argument(
        "--decoder-layers",
        type=int,
        default=0,
        help="Submission query blocks for sampled A/B (0 keeps the original head)",
    )
    p.add_argument(
        "--dual-context",
        choices=("concat", "split", "ab", "ste", "sample"),
        help="Hand towers (concat/split) or separate A/B Transformers (ab/ste/sample)",
    )
    p.add_argument(
        "--gate-temperature", type=float, help="STE surrogate temperature (default 1)"
    )
    p.add_argument(
        "--balance-coef", type=float, help="STE load balancing weight (default 0.01)"
    )
    p.add_argument(
        "--reply-legality-coef",
        type=float,
        default=0.0,
        help="Decoder auxiliary loss on hand-only sets before filtering responses",
    )
    p.add_argument(
        "--invalid-coef",
        type=float,
        default=0.0,
        help="Auxiliary weight for negative log legal probability mass",
    )
    p.add_argument(
        "--gated-actor",
        choices=("read", "skip", "strategy-hand", "slot-once", "slot-twice"),
        help="slot-once/twice use learned-slot residuals and one shared final hand query",
    )
    p.add_argument("--action-order", choices=ORDERS, default="flat")
    p.add_argument("--factor-prior", choices=PRIORS, default="balanced")
    p.add_argument("--width", type=int, default=32)
    p.add_argument(
        "--layers",
        type=int,
        help="For ab, layers after strategy insertion in A and total layers in B (default 2)",
    )
    p.add_argument("--seed", type=int, default=128)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--microbatch", type=int, default=5)
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--evaluate", type=int, default=20)
    p.add_argument("--opponents", choices=("league", "random"), default="league")
    p.add_argument(
        "--max-cards-opponent",
        action="store_true",
        help="One league opponent per table always plays the largest legal set",
    )
    p.add_argument("--snapshot-every", type=int, default=10, help="PPO updates")
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.max_cards_opponent and args.opponents != "league":
        p.error("--max-cards-opponent requires --opponents league")
    if (
        not math.isfinite(args.reply_legality_coef)
        or args.reply_legality_coef < 0
        or (args.reply_legality_coef and not args.decoder_layers)
    ):
        p.error(
            "--reply-legality-coef requires a decoder and a finite nonnegative weight"
        )
    if (
        min(
            args.episodes,
            args.microbatch,
            args.updates,
            args.interval,
            args.evaluate,
            args.threads,
        )
        < 1
        or args.goals < 0
        or args.goals == 1
    ):
        p.error("use positive counts, and 0 or at least two goals")
    if args.snapshot_every < 1 or args.pool_size < 2:
        p.error("use a positive snapshot interval and at least two pool slots")
    if (
        not math.isfinite(args.invalid_coef)
        or args.invalid_coef < 0
        or (args.invalid_coef and not args.dual_context)
    ):
        p.error(
            "--invalid-coef must be finite and nonnegative and needs --dual-context"
        )
    if args.dual_context and (
        args.goals
        or args.gated_actor
        or args.group_attention
        or args.hand_pool != "none"
        or args.action_order == "size-first"
        or args.factor_prior != "balanced"
    ):
        p.error(
            "--dual-context uses --goals 0 and a rank-first balanced policy without other readouts"
        )
    if args.dual_context not in ("ste", "sample") and (
        args.gate_temperature is not None or args.balance_coef is not None
    ):
        p.error("gate settings require --dual-context ste or sample")
    if args.decoder_layers < 0 or (
        args.decoder_layers and (args.dual_context != "sample" or args.invalid_coef)
    ):
        p.error(
            "use positive --decoder-layers with --dual-context sample and no invalid loss"
        )
    if (args.film_from or args.strategy_film) and not args.decoder_layers:
        p.error("strategy FiLM requires a submission decoder")
    if not 0 <= args.exploration_epsilon < 1 or (
        args.exploration_epsilon and args.dual_context != "sample"
    ):
        p.error("--exploration-epsilon requires sample mode and a value in [0, 1)")
    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        p.error("no CUDA device visible to PyTorch")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg = {
        "architecture": "split",
        "width": args.width,
        "layers": args.layers
        if args.layers is not None
        else (1 if args.gated_actor else 2),
        "play_features": True,
        "seat_features": True,
    }
    if args.gated_actor:
        if cfg["layers"] != 1 or args.hand_pool != "none" or args.learned_slots < 1:
            p.error(
                "--gated-actor requires --learned-slots, one layer per stream and no extra pooling"
            )
        cfg.update(architecture="gated", reread_hand=args.gated_actor != "skip")
        if args.gated_actor == "strategy-hand":
            cfg["strategy_hand"] = True
        if args.gated_actor in ("slot-once", "slot-twice"):
            if args.action_order == "flat":
                p.error(
                    "slot-once/twice require --action-order rank-first or size-first"
                )
            cfg["slot_cross"] = 1 if args.gated_actor == "slot-once" else 2
    if args.hand_pool != "none":
        cfg["hand_pool"] = args.hand_pool
    if args.group_attention:
        cfg["group_attention"] = True
    if args.learned_slots < 0 or (args.learned_slots and args.group_attention):
        p.error("--learned-slots and --group-attention are alternative representations")
    if args.learned_slots:
        cfg["learned_slots"] = args.learned_slots
    if args.action_order != "flat":
        cfg.update(action_order=args.action_order, factor_prior=args.factor_prior)
    elif args.factor_prior != "balanced":
        p.error("--factor-prior matched requires a conditional policy")
    if args.dual_context:
        cfg = {
            "architecture": "dual",
            "width": args.width,
            "layers": cfg["layers"],
            "learned_slots": args.learned_slots or 8,
            "context": args.dual_context,
        }
        if args.decoder_layers:
            cfg["decoder_layers"] = args.decoder_layers
            if args.film_from or args.strategy_film:
                cfg["strategy_film"] = True
        if args.dual_context in ("ste", "sample"):
            cfg.update(
                gate_temperature=1.0
                if args.gate_temperature is None
                else args.gate_temperature,
                balance_coef=0.01 if args.balance_coef is None else args.balance_coef,
            )
    model = (
        (Manager(cfg, args.goals) if args.goals else attention_policy(cfg))
        .to(args.device)
        .eval()
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    league = (
        League(args.pool_size, max_cards_opponent=args.max_cards_opponent)
        if args.opponents == "league"
        else None
    )
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {
        "attention": cfg,
        "goals": args.goals,
        "seed": args.seed,
        "episodes": args.episodes,
        "microbatch": args.microbatch,
        "device": args.device,
        "skip_passes": True,
        "opponents": args.opponents,
    }
    if args.dual_context:
        settings["invalid_coef"] = args.invalid_coef
    if args.dual_context == "sample":
        settings["exploration_epsilon"] = args.exploration_epsilon
        settings["reply_legality_coef"] = args.reply_legality_coef
    if args.film_from:
        settings["film_from"] = str(args.film_from.resolve())
    start = 0
    steps = 0
    history = sorted(args.out.glob("update-*.pt"))
    if history or args.film_from:
        path = history[-1] if history else args.film_from
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if not history:
            checkpoint = fork_film(checkpoint, model)
            checkpoint["film_from"] = settings["film_from"]
        # Older goal checkpoints were trained exclusively against random actions.
        checkpoint.setdefault("exploration_epsilon", 0.0)
        checkpoint.setdefault("reply_legality_coef", 0.0)
        if any(checkpoint.get(k, "random") != v for k, v in settings.items()):
            p.error("resume settings differ, use a fresh output directory")
        saved = checkpoint.get("league")
        if league is not None:
            if (
                not saved
                or saved["capacity"] != league.capacity
                or saved.get("max_cards_opponent", False) != league.max_cards_opponent
                or saved["interval"] != args.snapshot_every
            ):
                p.error("league or publication schedule differs from checkpoint")
            league.load_models(saved["models"], model)
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        if gpu:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        start = checkpoint["update"] + 1
        steps = checkpoint["decisions"]
    elif league is not None:
        league.publish(0, model)
    print(
        json.dumps(
            dict(
                **settings,
                pool_size=league.capacity if league else 0,
                max_cards_opponent=args.max_cards_opponent,
                snapshot_every=args.snapshot_every if league else None,
                start=start,
                params=sum(x.numel() for x in model.parameters()),
            )
        ),
        flush=True,
    )
    now = perf_counter()
    for u in range(start, args.updates + 1):
        if u:
            offset = (u - 1) * args.episodes
            params = (model, args.seed + offset, args.episodes, offset)
            opponents = list(league.models) if league else []
            if args.goals:
                high, paths = deals(*params, league=league)
                norm = update(model, opt, high, paths, args.microbatch)
            else:
                exploration = (
                    model.exploration(args.exploration_epsilon)
                    if args.exploration_epsilon
                    else nullcontext()
                )
                with exploration:
                    paths = collect(*params, True, league)
                    if args.dual_context in ("ste", "sample"):
                        routes = model.route_metrics(
                            [s.obs for path in paths for s in path.steps],
                            slots=[s.slot for path in paths for s in path.steps]
                            if args.dual_context == "sample"
                            else None,
                        )
                        record = {"rollout_update": u, "routes": routes}
                        if args.exploration_epsilon:
                            record["large_leads"] = large_leads(paths)
                        print(json.dumps(record), flush=True)
                    norm = update_policy(
                        model,
                        opt,
                        paths,
                        args.microbatch,
                        invalid_coef=args.invalid_coef,
                        reply_legality_coef=args.reply_legality_coef,
                    )
            steps += sum(len(r.steps) for r in paths)
            published = league is not None and u % args.snapshot_every == 0
            if published:
                league.publish(u, model)
            if published or u % 10 == 0 or u == 1:
                print(
                    json.dumps(
                        {
                            "update": u,
                            "decisions": steps,
                            "opponent_pool": opponents,
                            "published": u if published else None,
                            "grad": norm,
                            "elapsed": round(perf_counter() - now, 2),
                        }
                    ),
                    flush=True,
                )
        if u % args.interval == 0 or u == args.updates:
            with torch.random.fork_rng(devices=[0] if gpu else []):
                torch.random.default_generator.manual_seed(997)
                if gpu:
                    torch.cuda.manual_seed(997)
                result = evaluate(model, 2**32 + args.seed, args.evaluate, league)
            info = dict(
                eval_update=u,
                eval_games=args.evaluate,
                eval_pool=list(league.models) if league else [],
                **result,
            )
            tmp = args.out / "pending.tmp"
            torch.save(
                dict(
                    **settings,
                    update=u,
                    decisions=steps,
                    model=model.state_dict(),
                    league=league.state(args.snapshot_every) if league else None,
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if gpu else None,
                    metrics=info,
                ),
                tmp,
            )
            tmp.replace(args.out / f"update-{u:08d}.pt")
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
