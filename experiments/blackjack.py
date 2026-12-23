"""Train PPO on simulated blackjack with net profit as reward."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean, stdev
from time import perf_counter

import torch

from vlm_rl.envs.blackjack import (
    ACTIONS,
    NAMES,
    BasicBlackjack,
    Blackjack,
)
from vlm_rl.intervention import Plan, Sampling, Trigger
from vlm_rl.ppo import PPO
from vlm_rl.rollout import collect_many
from vlm_rl.training import Auxiliary, train_step

from .blackjack_prompt import make_guide
from .policy import BlackjackTransformer, WagerTransformer


class ReplayGuide:
    """Reuse only the action for an identical public prompt. Never reuse its reward."""

    def __init__(self, path):
        self.calls = 0
        self.plans = {}
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if (
                "observation" in row
                and not row["error"]
                and row.get("rules", "basic") == "basic"
            ):
                actions = tuple(row["actions"])
                if len(actions) == 1:
                    self.plans[tuple(row["observation"]), 1] = Plan(actions)
        if not self.plans:
            raise ValueError(
                "expected at least one valid single-action blackjack response"
            )

    def eligible(self, obs, k):
        return (obs, k) in self.plans

    def __call__(self, request):
        self.calls += 1
        return self.plans[request.observation, request.horizon]


def evaluate(factory, policy, seed, count, horizon):
    scores = []
    for offset in range(0, count, 512):
        first = seed + offset
        runs = collect_many(
            factory, policy, range(first, first + min(512, count - offset)), horizon
        )
        for r in runs:
            if not r.rollout.terminated:
                raise RuntimeError("blackjack round exceeded evaluation horizon")
            scores.append(sum(step.reward for step in r.rollout.steps))
    return scores


def run(
    *,
    mode,
    seed,
    updates,
    episodes,
    eval_episodes,
    calls,
    metric,
    horizon,
    save=None,
    replay=None,
    architecture="encoder",
    device="auto",
    curve=False,
    rules="standard",
    opportunity="any",
    window=None,
    call_interval=1,
    checkpoints=None,
):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA unavailable (torch {torch.__version__}). Check nvidia-smi and WSL /dev/dxg."
        )
    standard = rules == "standard"
    if standard and mode == "replay":
        raise ValueError("the recorded two-action prompt requires --rules basic")
    if not standard and opportunity != "any":
        raise ValueError("double and split require --rules standard")
    if call_interval < 1:
        raise ValueError("call interval must be positive")
    if window is None:
        window = horizon
    elif metric != "value" or window < horizon:
        raise ValueError("--window requires value selection and must be >= --horizon")
    factory = Blackjack if standard else BasicBlackjack
    limit = 96 if standard else 22
    env = factory()
    architecture_class = WagerTransformer if standard else BlackjackTransformer
    policy = architecture_class(causal=architecture == "causal").to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    cfg = PPO(gamma=1.0)
    guide = None
    if mode == "astra":
        guide = make_guide(standard, calls)
    if mode == "replay":
        if not replay or horizon != 1:
            raise ValueError("replay requires a K=1 log and --horizon 1")
        guide = ReplayGuide(replay)
    aux = Auxiliary(
        alpha_actor=0.1, alpha_critic=0.05, alpha_entropy=0.001, beta_imitation=0.1
    )

    def eligible(obs, k):
        if mode == "replay":
            return guide.eligible(obs, k)
        if not standard:
            return True
        return len(obs.legal) > 1 and (
            opportunity == "any" or ACTIONS[opportunity] in obs.legal
        )

    trigger = Trigger(
        target=0.5,
        max_change=0.1,
        windows=(window,),
        plan_length=horizon,
        budget=1,
        warmup_updates=2,
        metric=metric,
        eligible=eligible,
    )
    start = perf_counter()
    steps = 0
    next_call = trigger.warmup_updates
    eligible_updates = 0
    action_counts = Counter()
    opportunities = Counter()
    if checkpoints:
        Path(checkpoints).mkdir(parents=True, exist_ok=True)

    def save_policy(path):
        torch.save(
            {
                "rules": rules,
                "architecture": architecture,
                "state": policy.state_dict(),
            },
            path,
        )

    for update in range(updates + 1):
        if checkpoints and (update % 25 == 0 or update in (2, updates)):
            save_policy(Path(checkpoints) / f"update_{update}.pt")

        if curve and update in {
            0,
            1,
            2,
            3,
            5,
            10,
            20,
            25,
            50,
            75,
            100,
            150,
            200,
            updates,
        }:
            if standard:
                torch.manual_seed(seed + 2000000)
                values = evaluate(
                    factory,
                    policy.eval(),
                    seed + 2000000,
                    min(2000, eval_episodes),
                    limit,
                )
                print(
                    json.dumps(
                        {
                            "completed": update,
                            "episodes": update * episodes,
                            "steps": steps,
                            "win_rate": sum(v > 0 for v in values) / len(values),
                            "mean_profit": fmean(values),
                        }
                    )
                )
            else:
                from .codebook import STATES, exact_outcome, probabilities

                probs = probabilities(policy.eval())
                win, reward = exact_outcome(probs)
                # Diagnostic for the public Astra response, only after freezing this policy.
                state = (16, 10, 1)
                index = STATES.index(state)
                _, baseline = exact_outcome(probs, start=state)
                forced = probs.copy()
                forced[index] = 1.0
                _, guided = exact_outcome(forced, start=state)
                print(
                    json.dumps(
                        {
                            "completed": update,
                            "episodes": update * episodes,
                            "steps": steps,
                            "exact_win": win,
                            "exact_return": reward,
                            "soft16_vs_10_hit": probs[index],
                            "forced_hit_gain": guided - baseline,
                        }
                    )
                )
        if update == updates:
            break
        first = seed + episodes * update
        torch.manual_seed(first)
        active = guide is not None and guide.calls < calls and update >= next_call
        eligible_updates += int(active)
        batch = train_step(
            env,
            policy,
            optimizer,
            cfg=cfg,
            factory=factory,
            aux=aux,
            seeds=range(first, first + episodes),
            horizon=limit,
            update=update,
            trigger=trigger if active else None,
            guide=guide,
            sampling=Sampling(controls=8, evaluations=8, training=2),
        )
        steps += batch.env_steps
        if batch.branches:
            next_call = update + call_interval
        if standard:
            for original in batch.originals:
                for step in original.rollout.steps:
                    action_counts[NAMES[step.action]] += 1
                    opportunities.update(NAMES[a] for a in step.obs.legal)
        for b in batch.branches:
            original = batch.originals[b.segment.episode].rollout.steps
            print(
                json.dumps(
                    {
                        "update": update,
                        "rules": rules,
                        "observation": asdict(original[b.segment.b].obs)
                        if standard
                        else original[b.segment.b].obs,
                        "original_actions": [
                            s.action for s in original[b.segment.b : b.segment.t]
                        ],
                        "control_first_actions": [
                            r.steps[0].action for r in b.controls
                        ],
                        "actions": [s.action for s in b.guided],
                        "strategy": b.strategy,
                        "prefix_steps": b.segment.b,
                        "requested_k": horizon,
                        "executed_k": len(b.guided),
                        "window": window if metric == "value" else None,
                        "error": b.error,
                        "advantage": None if b.error else b.advantage(cfg.gamma),
                        "branch_steps": b.env_steps,
                        "training_suffixes": len(b.training),
                    }
                )
            )
    elapsed = perf_counter() - start
    if save:
        save_policy(save)
    torch.manual_seed(seed + 1000000)
    scores = evaluate(factory, policy.eval(), seed + 1000000, eval_episodes, limit)
    metrics = {
        "device": device,
        "rules": rules,
        "net_profit": sum(scores),
        "mean_profit": fmean(scores),
        "profit_std_error": stdev(scores) / len(scores) ** 0.5
        if len(scores) > 1
        else None,
        "positive_round_rate": sum(v > 0 for v in scores) / len(scores),
        "zero_round_rate": scores.count(0) / len(scores),
        "architecture": architecture,
        "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "parameters": sum(p.numel() for p in policy.parameters()),
        "peak_rss_mb": getrusage(RUSAGE_SELF).ru_maxrss / 1024,
        "mode": mode,
        "seed": seed,
        "updates": updates,
        "metric": metric,
        "K": horizon,
        "plateau_window": window if metric == "value" else None,
        "call_interval": call_interval,
        "call_budget": calls if mode == "astra" else 0,
        "selector_updates": eligible_updates,
        "training_steps": steps,
        "training_seconds": round(elapsed, 3),
        "calls": guide.calls if mode == "astra" else 0,
        "replayed": guide.calls if mode == "replay" else 0,
        "eval_episodes": eval_episodes,
        "autonomous_return": fmean(scores),
        "win_rate": sum(v > 0 for v in scores) / len(scores),
    }
    if standard:
        metrics.update(
            training_actions=dict(action_counts),
            legal_opportunities=dict(opportunities),
        )
    if mode == "astra":
        metrics.update(
            model=guide.model,
            input_tokens=guide.input_tokens,
            cached_tokens=guide.cached_tokens,
            output_tokens=guide.output_tokens,
        )
    print(json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", choices=["standard", "basic"], default="standard")
    parser.add_argument(
        "--opportunity", choices=["any", "double_down", "split"], default="any"
    )
    parser.add_argument(
        "--window", type=int, help="Value plateau window W (defaults to K)"
    )
    parser.add_argument(
        "--call-interval",
        type=int,
        default=1,
        help="Minimum PPO updates between Astra attempts",
    )
    parser.add_argument("--mode", choices=["ppo", "astra", "replay"], default="ppo")
    parser.add_argument(
        "--metric", choices=["value", "gap", "entropy", "random"], default="value"
    )
    parser.add_argument(
        "--architecture", choices=["encoder", "causal"], default="encoder"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=2000)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--horizon", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--checkpoints",
        help="Directory for autonomous policy snapshots every 25 updates",
    )
    parser.add_argument("--save", help="Output path for the autonomous state dict")
    parser.add_argument(
        "--replay", help="JSONL from a K=1 Astra run of this experiment"
    )
    parser.add_argument(
        "--curve",
        action="store_true",
        help="Evaluate policy at fixed checkpoints",
    )
    args = parser.parse_args()
    if min(args.episodes, args.eval_episodes, args.updates, args.calls) < 1:
        parser.error("counts must be positive")
    run(**vars(args))
