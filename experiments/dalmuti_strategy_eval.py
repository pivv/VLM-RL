"""Audit whole Astra sequences at fixed roots, integrating over fresh opponent draws."""

import argparse
import csv
import json
from functools import lru_cache
from math import log, prod
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_compare import LeagueDecisionEnv
from experiments.dalmuti_goal_eval import load, load_league, probabilities
from experiments.dalmuti_prompt import name
from experiments.dalmuti_review_train import ARMS, archive, select
from vlm_rl.training import Auxiliary


@lru_cache(maxsize=8192)
@torch.inference_mode()
def distribution(model, obs):
    # Only memoize logits-derived probabilities. Every table samples afresh.
    return probabilities(model, [obs])[0].tolist()


class AuditEnv(LeagueDecisionEnv):
    def _act(self, obs, rng):
        if len(obs.choices) == 1:
            return 0
        actor, state = self._opponent_input(obs, rng)
        return rng.choices(range(len(obs.choices)), distribution(actor, state))[0]


def actions(steps):
    return tuple(s.obs.choices[s.action] for s in steps)


def trace(env, root, moves, seed):
    """Intervene on self actions only to integrate their joint policy likelihood."""
    obs = env.restore(root, seed=seed)
    inputs = []
    for i, action in enumerate(moves):
        if action not in obs.choices:
            return None
        index = obs.choices.index(action)
        inputs.append((obs, index))
        if i + 1 < len(moves):
            result = env.step(index)
            if result.terminated or result.truncated:
                return None
            obs = result.observation
    return inputs


@torch.inference_mode()
def likelihoods(models, traces):
    # Collapse duplicate observations, never duplicate or discard a sample's mass.
    index = {}
    paths = [
        [(index.setdefault(obs, len(index)), a) for obs, a in path] if path else []
        for path in traces
    ]
    obs = list(index)
    result = {}
    for key, model in models.items():
        probs = []
        for start in range(0, len(obs), 64):
            probs.extend(probabilities(model, obs[start : start + 64]).tolist())
        result[key] = fmean(
            prod(probs[i][a] for i, a in p) if p else 0.0 for p in paths
        )
    return result


def evaluate_sequence(pool, models, root, steps, count, seed):
    env = AuditEnv(pool, players=len(steps[0].obs.order))
    if env.restore(root) != steps[0].obs:
        raise ValueError("wrong decision snapshot")
    moves = actions(steps)
    # The first distribution does not depend on future opponent RNG.
    n = count if len(moves) > 1 else 1
    paths = [trace(env, root, moves, seed + j) for j in range(n)]
    return {
        "moves": list(map(name, moves)),
        "feasible": sum(p is not None for p in paths) / n,
        "prob": likelihoods(models, paths),
    }


def aggregate(rows, base, target):
    """Average repetitions inside a deal before comparing policies across deals."""
    cases = {}
    for row in rows:
        cases.setdefault(row["id"], []).append(row["prob"])
    pairs = [
        (fmean(r[base] for r in rs), fmean(r[target] for r in rs))
        for rs in cases.values()
    ]
    if not pairs:
        return {"cases": 0}
    return {
        "cases": len(pairs),
        "up": sum(b > a for a, b in pairs),
        "equal": sum(a == b for a, b in pairs),
        base: fmean(a for a, b in pairs),
        target: fmean(b for a, b in pairs),
    }


@torch.inference_mode()
def learned_actions(demos, models):
    """Rank each distinct demonstration decision and replay the weighted objective."""
    index = {}
    weights = []
    for demo in demos:
        for step in demo.steps:
            key = demo.case, step.obs, step.action
            if key not in index:
                index[key] = len(weights)
                weights.append(0.0)
            weights[index[key]] += demo.weight / len(demo.steps)
    if not index:
        return {"actions": [], "weighted_nll": {}}
    obs = [o for _, o, _ in index]
    result = [
        {"id": i, "move": name(o.choices[a]), "legal": len(o.choices), "models": {}}
        for i, o, a in index
    ]
    scores = {}
    for arm, model in models.items():
        probs = probabilities(model, obs)
        loss = 0.0
        for (_, _, a), j in index.items():
            p = probs[j, a].item()
            loss -= weights[j] * log(p)
            result[j]["models"][arm] = {
                "prob": p,
                "rank": 1 + int((probs[j] > p).sum()),
            }
        scores[arm] = loss / sum(weights)
    return {"actions": result, "weighted_nll": scores}


@torch.inference_mode()
def recorded(segments, models):
    """Keep full logged observations fixed, including all opponent responses."""
    states = [s.obs for row in segments for s in row["moves"]]
    rows = [
        {
            "id": j // 2 + 1,
            "repeat": r["repeat"],
            "moves": list(map(name, actions(r["moves"]))),
            "models": {},
        }
        for j, r in enumerate(segments)
    ]
    for arm, model in models.items():
        predictions = iter(
            p
            for i in range(0, len(states), 64)
            for p in probabilities(model, states[i : i + 64])
        )
        for item, row in zip(rows, segments, strict=True):
            ranks, probs = [], []
            for step in row["moves"]:
                p = next(predictions)
                prob = p[step.action]
                ranks.append(1 + int((p > prob).sum()))
                probs.append(prob.item())
            item["models"][arm] = {"ranks": ranks, "probs": probs}
    return rows


def audit(args, models, pool, roots, segments, branches, *, offset=0):
    training = archive(args.out / "training.pt")
    used = select(training, reviewed=True)
    selected = {d.case for d in used}
    rule = Auxiliary(imitation_mode="goal_reward")
    plans, originals, cache = [], [], {}

    def score(i, steps, n):
        key = i, actions(steps), n
        if key not in cache:
            cache[key] = evaluate_sequence(
                pool, models, roots[i], steps, n, offset + 2**37 + i * 2**20
            )
        return cache[key]

    for row in training:
        i, rep, mode = row["case"], row["repeat"], row["mode"]
        base = row["moves"]
        for kind, steps in [("initial", base)] + [
            (mode, alt["moves"]) for alt in row["alternatives"]
        ]:
            accepted = any(
                (d.case, d.repeat, d.kind, d.steps) == (i, rep, kind, steps)
                for d in used
            )
            full = (*base, *steps) if kind == "extend" else steps
            plans.append(
                dict(
                    id=i,
                    repeat=rep,
                    kind=kind,
                    accepted=accepted,
                    **score(i, full, args.draws),
                )
            )
        print("reviewed", i, rep, flush=True)
    for i, (a, b, branch) in enumerate(
        zip(segments[::2], segments[1::2], branches, strict=True), 1
    ):
        if (a["repeat"], b["repeat"]) != (0, 1) or a["moves"] != branch.guided:
            raise ValueError("source training and validation segments misaligned")
        for r in (a, b):
            originals.append(
                dict(
                    id=i,
                    repeat=r["repeat"],
                    goal=r["plan"]["goal"],
                    old_admitted=rule.imitation_weight(branch, 1.0) > 0,
                    **score(i, r["moves"], args.archive_draws),
                )
            )
        if i % 10 == 0:
            print("completed", i, flush=True)
    # Previous 100: report earlier model on its own untouched second executions.
    # Current model and old goal_reward model used different demonstration sets.
    absent = [r for r in originals if r["id"] not in selected]
    untouched = [r for r in originals if r["id"] not in {x["case"] for x in training}]
    validation = [r for r in originals if r["repeat"] and r["old_admitted"]]
    groups = {
        "all": originals,
        "no_current_demonstration": absent,
        "outside_review": untouched,
        "outside_review_multistep": [r for r in untouched if len(r["moves"]) > 1],
        "previous_admitted_validation": validation,
        "previous_admitted_multistep_validation": [
            r for r in validation if len(r["moves"]) > 1
        ],
    }
    return {
        "draws": args.draws,
        "archive_draws": args.archive_draws,
        "summary": {
            group: {
                f"{base}_to_{target}": aggregate(rows, base, target)
                for base, target in (
                    ("ppo", "reviewed"),
                    ("retention", "reviewed"),
                    ("ppo", "previous_goal_reward"),
                )
            }
            for group, rows in groups.items()
        },
        "review": plans,
        "archive": originals,
    }


def export_cases(report, out):
    """One line per original deal with both recorded executions and equal weight."""
    with (out / "strategy-cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "번호",
                "최초 Astra 목표",
                "첫 실행",
                "두 번째 실행",
                "PPO (%)",
                "보존만 추가 (%)",
                "검토 전 + 보존 (%)",
                "검토 후 + 보존 (%)",
                "검토 후 − PPO (%p)",
                "검토 후 − 검토 전 (%p)",
                "이전 25건 모델 (%)",
                "이전 25건에 포함",
            ]
        )
        rows = report["archive"]
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            if a["id"] != b["id"] or a["goal"] != b["goal"]:
                raise ValueError("expected two executions of the same plan")
            means = {arm: 50 * (p + b["prob"][arm]) for arm, p in a["prob"].items()}
            numbers = [
                means["ppo"],
                means["retention"],
                means["initial"],
                means["reviewed"],
                means["reviewed"] - means["ppo"],
                means["reviewed"] - means["initial"],
                means["previous_goal_reward"],
            ]
            goal = a["goal"]
            if goal.lstrip().startswith(("=", "+", "-", "@")):
                goal = "'" + goal
            w.writerow(
                [
                    a["id"],
                    goal,
                    " → ".join(a["moves"]),
                    " → ".join(b["moves"]),
                    *[round(n, 7) for n in numbers],
                    "예" if a["old_admitted"] else "아니오",
                ]
            )


def load_inputs(args):
    models = {
        "before": load(args.checkpoint),
        "ppo": load(args.out / "ppo/ppo.pt"),
        **{arm: load(args.out / arm / "model.pt") for arm in ARMS},
        "previous_goal_reward": load(args.source / "goal_reward/imitation.pt"),
    }
    segments = archive(args.source / "segments.pt")
    originals = archive(args.rollouts)
    roots = {
        i: originals[r["episode"]].snapshots[r["b"]]
        for i, r in enumerate(segments[::2], 1)
    }
    return models, load_league(args.checkpoint), roots, segments


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "rollouts", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--draws", type=int, default=1024)
    p.add_argument("--archive-draws", type=int, default=128)
    p.add_argument(
        "--resample",
        action="store_true",
        help="Use a separate opponent RNG stream and report file",
    )
    args = p.parse_args()
    if any(not 1 <= n <= 2**20 for n in (args.draws, args.archive_draws)):
        p.error("draw counts must be in [1, 2**20]")
    torch.set_num_threads(1)
    models, pool, roots, segments = load_inputs(args)
    demos = select(archive(args.out / "training.pt"), reviewed=True)
    (args.out / "strategy-decisions.json").write_text(
        json.dumps(learned_actions(demos, models), indent=2)
    )
    (args.out / "strategy-recorded.json").write_text(
        json.dumps(recorded(segments, models), indent=2)
    )
    report = audit(
        args,
        models,
        pool,
        roots,
        segments,
        archive(args.source / "branches.pt"),
        offset=2**40 if args.resample else 0,
    )
    filename = "strategy-resample.json" if args.resample else "strategies.json"
    (args.out / filename).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if not args.resample:
        export_cases(report, args.out)
    print(report["summary"])
