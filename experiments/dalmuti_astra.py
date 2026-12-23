"""Selective Astra advice on frozen Dalmuti league rollouts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from math import log
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments import dalmuti_astra_v1
from experiments.astra_options import Advisor
from experiments.dalmuti_audit import coverage, normalized, shortlist, signals
from experiments.dalmuti_compare import LeagueDecisionEnv, collect
from experiments.dalmuti_goal_eval import (
    evaluate,
    load,
    load_league,
    paired,
    probabilities,
)
from experiments.dalmuti_prompt import CONTEXT, body, name, review
from vlm_rl import ppo
from vlm_rl.intervention import Branch, GuidedStep, Segment
from vlm_rl.rollout import Outcome, continue_policy
from vlm_rl.training import Auxiliary, Batch, objective


def sample(args):
    checkpoint, offset, count = args
    torch.set_num_threads(1)
    model = load(checkpoint)
    pool = load_league(checkpoint)
    paths = []
    for i in range(offset, offset + count, 10):
        torch.manual_seed(91732 + i)
        paths.extend(
            collect(model, 2**45 + i, min(10, offset + count - i), i, True, pool, True)
        )
    return paths


@torch.no_grad()
def prepare(model, originals, budget, *, replay_v1=False):
    scaled = [normalized(o) for o in originals]
    pairs, candidates = shortlist(scaled, budget, 17, balance_windows=True)
    support = coverage(model, scaled, pairs)
    cases = []
    for s, _ in pairs:
        o = scaled[s.episode]
        steps = o.rollout.steps
        obs = steps[s.b].obs
        logits, _ = model(model._inputs([obs]))
        dist = torch.distributions.Categorical(logits=logits)
        entropy = dist.entropy().item() / log(len(obs.choices))
        if replay_v1:
            case = dalmuti_astra_v1.review(o, s, entropy, support.get(s, {}))
            cases.append(
                {"episode": s.episode, "start": s.b - case["candidate"], "case": case}
            )
            continue
        window, case = review(steps, s.b)
        # Only 'case' goes to the advisor. Diagnostics stay local for later analysis.
        diagnostics = {
            **signals(steps, s, entropy),
            **support.get(s, {}),
            "policy": {
                name(a): round(p, 7)
                for a, p in zip(obs.choices, dist.probs[0].tolist(), strict=True)
            },
        }
        cases.append(
            {
                "episode": s.episode,
                "start": window.start,
                "case": case,
                "diagnostics": diagnostics,
            }
        )
    print(
        "selection",
        len(originals),
        len({s.episode for s in candidates}),
        len(cases),
        Counter(s.t - s.b for s, _ in pairs),
        flush=True,
    )
    return cases


def collect_data(checkpoint, games, workers):
    jobs = [(checkpoint, i, min(50, games - i)) for i in range(0, games, 50)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [o for batch in pool.map(sample, jobs) for o in batch]


def plans(advisor, cases):
    return advisor.get("window", [row["case"] for row in cases], 4)


@dataclass
class Execution:
    episode: int
    b: int
    plan: dict
    repeat: int
    env: LeagueDecisionEnv
    obs: object
    moves: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    stop: str = ""

    def move(self, text):
        index = [name(a) for a in self.obs.choices].index(text)
        result = self.env.step(index)
        self.moves.append(GuidedStep(self.obs, index, result.reward))
        self.obs = result.observation
        if result.terminated:
            self.stop = "terminal"

    def request(self, *, final=False):
        moves = [name(s.obs.choices[s.action]) for s in self.moves]
        state = (
            CONTEXT.assessment(self.obs, moves, self.stop or "cap")
            if final
            else CONTEXT.handoff(self.obs, moves)
        )
        return {"plan": self.plan, "state": state}

    def apply_check(self, answer):
        """A status describes the state *before* any proposed continuation."""
        self.checks.append({"after_moves": len(self.moves), **answer})
        if answer["status"] == "continue":
            self.move(answer["action"])
        else:
            self.stop = answer["status"]

    @property
    def goal_achieved(self):
        if not self.checks:
            return None
        status = self.checks[-1]["status"]
        if status in ("uncertain", "continue"):
            return None
        return status == "achieved"


@torch.no_grad()
def execute(
    model,
    pool,
    originals,
    cases,
    advice,
    advisor,
    cap=4,
    *,
    replay_v1=False,
    repeats=2,
    seed_base=2**41,
):
    """Independent executions. The training loop reserves its second for validation."""
    if replay_v1 and advisor.budget:
        raise ValueError("v1 requests are replay only")
    if cap < 1 or repeats < 1:
        raise ValueError("positive intervention cap and repetition count required")
    runs = []
    for j, (row, plan) in enumerate(zip(cases, advice, strict=True)):
        episode = row["episode"]
        if plan["b"] not in row["case"]["allowed_b"]:
            raise ValueError("unavailable branch")
        b = row["start"] + plan["b"]
        original = originals[episode]
        expected = original.rollout.steps[b].obs
        for repeat in range(repeats):
            env = LeagueDecisionEnv(pool, players=len(expected.order))
            obs = env.restore(
                original.snapshots[b], seed=seed_base + j * repeats + repeat
            )
            if obs != expected:
                raise RuntimeError("branch restoration mismatch")
            run = Execution(episode, b, plan, repeat, env, obs)
            run.move(plan["first"])
            runs.append(run)
    return finish_guidance(runs, advisor, cap, model=model, replay_v1=replay_v1)


@torch.no_grad()
def finish_guidance(runs, advisor, cap, *, model=None, replay_v1=False):
    """Continue from the first guided move, including a fresh alternative at handoff."""
    if cap < 1 or any(len(run.moves) != 1 for run in runs):
        raise ValueError("expected exactly one opening move and a positive cap")
    if replay_v1 and advisor.budget:
        raise ValueError("v1 requests are replay only")
    for depth in range(1, cap):
        pending = [r for r in runs if not r.stop]
        if not pending:
            break
        items = (
            dalmuti_astra_v1.requests(model, pending, depth)
            if replay_v1
            else [r.request() for r in pending]
        )
        answers = advisor.get("execute", items, 10)
        for r, a in zip(pending, answers, strict=True):
            if replay_v1:
                if a["release"]:
                    r.stop = "release"
                else:
                    r.move(a["action"])
            else:
                r.apply_check(a)
        print(
            "depth",
            depth,
            "pending",
            len(pending),
            "outcomes",
            Counter(r.stop or "continue" for r in pending),
            flush=True,
        )
    # Normal handoffs already include a judgment. Forced stops lack that last
    # decision, so request evidence once before any control or suffix is sampled.
    if not replay_v1:
        forced = [r for r in runs if r.stop in ("terminal", "")]
        if forced:
            answers = advisor.get("assess", [r.request(final=True) for r in forced], 10)
            for r, answer in zip(forced, answers, strict=True):
                r.checks.append({"after_moves": len(r.moves), **answer})
    records = []
    for r in runs:
        records.append(
            {
                "episode": r.episode,
                "b": r.b,
                "repeat": r.repeat,
                "plan": r.plan,
                "moves": tuple(r.moves),
                "checks": r.checks,
                "goal_achieved": r.goal_achieved,
                "end_observation": r.obs,
                "stop": r.stop or "cap",
                "end": None if r.stop == "terminal" else r.env.snapshot(),
            }
        )
    return records


def points(path):
    return sum(s.reward for s in path.steps)


@torch.no_grad()
def verify_group(task):
    """No policy updates. Draw independent controls and suffixes from restored games."""
    checkpoint, tasks, samples = task
    torch.set_num_threads(1)
    model = load(checkpoint)
    league = load_league(checkpoint)
    output = []
    for i, snapshot, pair in tasks:
        results = []
        first_only = []
        train_branch = None
        for record in pair:
            episode, b, repeat = record["episode"], record["b"], record["repeat"]
            moves = record["moves"]
            obs = moves[0].obs
            n = len(obs.order)
            env = LeagueDecisionEnv(league, players=n)
            # Separate streams by deal, intervention execution, arm and rollout.
            base_seed = 31000000 + (i * 2 + repeat) * 10000

            def rollout(state, seed, first=None, env=env, snapshot=snapshot, obs=obs):
                start = env.restore(state, seed=seed)
                torch.manual_seed(seed)
                if state is snapshot and start != obs:
                    raise RuntimeError("incorrect restored state")
                if first is not None:
                    res = env.step(first)
                    if res.terminated:
                        return res.reward
                    return res.reward + points(continue_policy(env, model, res, 643))
                path = continue_policy(env, model, Outcome(start, 0.0), 643)
                if not path.terminated:
                    raise RuntimeError("unexpected truncation")
                return path

            controls = tuple(rollout(snapshot, base_seed + j) for j in range(samples))
            if repeat == 0:
                # Re-execute the opening move with fresh opponent draws each time.
                first_only = [
                    rollout(snapshot, base_seed + j, moves[0].action)
                    for j in range(samples)
                ]
            end = record["end"]
            evaluations = training = ()
            if end is not None:
                evaluations = tuple(
                    rollout(end, base_seed + 1000 + j) for j in range(samples)
                )
                if repeat == 0:
                    training = (rollout(end, base_seed + 2000),)
            branch = Branch(
                Segment(episode, b, b + len(moves), 0.0),
                moves,
                controls,
                evaluations,
                training,
                strategy=record["plan"]["goal"],
                goal_achieved=record["goal_achieved"],
            )
            prefix = sum(s.reward for s in moves)
            results.append(
                {
                    "stop": record["stop"],
                    "checks": record["checks"],
                    "goal_achieved": branch.goal_achieved,
                    "moves": [name(s.obs.choices[s.action]) for s in moves],
                    "control": [points(p) for p in controls],
                    "guided": [prefix + points(p) for p in evaluations]
                    if evaluations
                    else [prefix] * samples,
                    "gain": branch.advantage(1.0),
                    "steps": branch.env_steps,
                }
            )
            if repeat == 0:
                train_branch = branch
        row = {
            "id": i,
            "episode": episode,
            "b": b,
            "players": n,
            "can_win": not obs.finished,
            "first_only": first_only,
            "runs": results,
        }
        output.append((row, train_branch))
    return output


def verify(checkpoint, originals, records, workers, samples=8):
    jobs = []
    for i in range(0, len(records), 2):
        a, b = records[i : i + 2]
        if (a["episode"], a["b"], a["repeat"], b["repeat"]) != (
            b["episode"],
            b["b"],
            0,
            1,
        ):
            raise ValueError("need one training and one validation execution per plan")
        snapshot = originals[a["episode"]].snapshots[a["b"]]
        jobs.append((i // 2, snapshot, (a, b)))
    chunks = [(checkpoint, jobs[i::workers], samples) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = [x for group in pool.map(verify_group, chunks) for x in group]
    outputs.sort(key=lambda x: x[0]["id"])
    for row, _ in outputs:
        step = originals[row["episode"]].rollout.steps[row["b"]]
        row["original"] = name(step.obs.choices[step.action])
    return list(zip(*outputs, strict=True))


# Fixed ablation weights for this pilot, in raw environment point units.
ARMS = {
    "ppo": Auxiliary(),
    "imitation": Auxiliary(beta_imitation=1.0),
    "suffix": Auxiliary(0.25, 0.125, 0.0025, 0.0),
    "full": Auxiliary(0.25, 0.125, 0.0025, 1.0),
}


def fit(
    checkpoint, originals, branches, arm, out, *, imitation_mode="reward", penalty=None
):
    """Two epochs over a single, frozen collection. Same batches and Adam for every arm."""
    weights = replace(ARMS[arm], imitation_mode=imitation_mode)
    model = load(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(state["optimizer"])
    rng = Random(30917)
    order = list(range(len(originals)))
    group = list(range(len(branches)))
    # Spread entire branches across minibatches, independent of deal length.
    count = (len(order) + 9) // 10
    if not group:
        raise ValueError("expected verified branches")
    with_suffix = sum(bool(b.training) for b in branches)
    cfg = ppo.PPO(gamma=1.0)
    for epoch in range(2):
        rng.shuffle(order)
        rng.shuffle(group)
        norms = []
        for j in range(count):
            orig = tuple(originals[i] for i in order[10 * j : 10 * j + 10])
            selected = tuple(branches[i] for i in group[j::count])
            # Each branch contributes equal total mass even with uneven group sizes.
            sr = count * sum(bool(b.training) for b in selected) / max(1, with_suffix)
            ir = count * len(selected) / len(group)
            aux = Auxiliary(
                sr * weights.alpha_actor,
                sr * weights.alpha_critic,
                sr * weights.alpha_entropy,
                ir * weights.beta_imitation,
                weights.imitation_mode,
            )
            opt.zero_grad(set_to_none=True)
            loss = objective(model, Batch(orig, selected), cfg, aux)
            if penalty is not None:
                loss = loss + penalty(model, epoch, j, count)
            loss.backward()
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                ).item()
            )
            opt.step()
            if hasattr(model, "after_update"):
                model.after_update()
        print(arm, epoch + 1, "grad", round(fmean(norms), 3), flush=True)
    # An inference checkpoint, separate from the live self-play league.
    tmp = out / (arm + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "attention": state["attention"],
            "goals": 0,
            "source": str(checkpoint),
            "arm": arm,
            "aux": vars(weights),
        },
        tmp,
    )
    tmp.replace(out / (arm + ".pt"))


def label_training(rows, branches, imitation_mode):
    """Freeze admission on the training execution, never its held-out repeat."""
    rule = Auxiliary(imitation_mode=imitation_mode)
    for row, branch in zip(rows, branches, strict=True):
        row["imitation_mode"] = imitation_mode
        row["imitation_weight"] = rule.imitation_weight(branch, gamma=1.0)


def accepted(row):
    # Historical outcome logs used only positive return differences.
    return row.get("imitation_weight", row["runs"][0]["gain"]) > 0


def branch_metrics(rows):
    """Bootstrap at the selected deal, not the individual repeated rollout."""
    import numpy as np

    def compare(selected, mode):
        scores = []
        for row in selected:
            a, b = row["runs"]
            if mode == "first":
                control, guided = a["control"], row["first_only"]
            elif mode == "both":
                control, guided = a["control"] + b["control"], a["guided"] + b["guided"]
            elif mode == "additional":
                control, guided = row["first_only"], a["guided"] + b["guided"]
            else:
                run = a if mode == "train" else b
                control, guided = run["control"], run["guided"]
            scale = row["players"] - 1

            def metrics(points, scale=scale):
                return fmean(points) / scale, fmean(x == scale for x in points)

            scores.append((metrics(control), metrics(guided)))
        if not scores:
            return {"deals": 0}
        all_scores = np.asarray(scores)
        diff = all_scores[:, 1] - all_scores[:, 0]
        rng = np.random.default_rng(945)
        means = diff[rng.integers(len(scores), size=(5000, len(scores)))].mean(1)
        return {
            "deals": len(scores),
            "control": all_scores[:, 0].mean(0).tolist(),
            "guided": all_scores[:, 1].mean(0).tolist(),
            "delta": diff.mean(0).tolist(),
            "ci": np.quantile(means, [0.025, 0.975], axis=0).T.tolist(),
            "positive": int((diff[:, 0] > 0).sum()),
            "negative": int((diff[:, 0] < 0).sum()),
        }

    chosen = [r for r in rows if accepted(r)]
    achieved = [r for r in rows if r["runs"][0].get("goal_achieved") is True]
    positive = [r for r in rows if r["runs"][0]["gain"] > 0]
    both = [r for r in achieved if r["runs"][0]["gain"] > 0]
    return {
        "metrics": ["normalized_points", "first_place"],
        "imitation_mode": rows[0].get("imitation_mode", "reward") if rows else None,
        "goal_checks": {
            "achieved": len(achieved),
            "unknown": sum(r["runs"][0].get("goal_achieved") is None for r in rows),
            "achieved_nonpositive": len(achieved) - len(both),
            "positive_without_confirmed_goal": len(positive) - len(both),
        },
        "validation_by_selection": {
            "reward": compare(positive, "validation"),
            "goal": compare(achieved, "validation"),
            "goal_reward": compare(both, "validation"),
        },
        "control_vs_guided": compare(rows, "both"),
        "control_vs_first_only": compare(rows, "first"),
        "first_only_vs_guided": compare(rows, "additional"),
        "can_win": compare([r for r in rows if r["can_win"]], "both"),
        "changed_move": compare(
            [r for r in rows if r["original"] != r["runs"][0]["moves"][0]], "both"
        ),
        "selected_for_imitation": compare(chosen, "train"),
        "selected_validation": compare(chosen, "validation"),
        "stops": Counter(r["stop"] for row in rows for r in row["runs"]),
        "lengths": Counter(len(r["moves"]) for row in rows for r in row["runs"]),
    }


@torch.inference_mode()
def action_diagnostics(out, checkpoint, records, rows):
    """Compare first-action probabilities on the same observations in every arm."""
    moves = [record["moves"][0] for record in records if record["repeat"] == 0]
    groups = {"accepted": [], "rejected": [], "negative": [], "neutral": [], "all": []}
    for i, (move, row) in enumerate(zip(moves, rows, strict=True)):
        if name(move.obs.choices[move.action]) != row["runs"][0]["moves"][0]:
            raise ValueError("misaligned plan and branch")
        gain = row["runs"][0]["gain"]
        groups["accepted" if accepted(row) else "rejected"].append(i)
        if gain <= 0:
            groups["negative" if gain < 0 else "neutral"].append(i)
        groups["all"].append(i)
    output = {}
    for arm in ("prior", *ARMS):
        model = load(checkpoint if arm == "prior" else out / f"{arm}.pt")
        scores = probabilities(model, [m.obs for m in moves])
        output[arm] = {}
        for key, ids in groups.items():
            responding = [i for i in ids if moves[i].obs.table]
            output[arm][key] = {
                "count": len(ids),
                "p_astra": scores[ids, [moves[i].action for i in ids]].mean().item()
                if ids
                else None,
                "responding": len(responding),
                "p_pass": scores[responding, 0].mean().item() if responding else None,
            }
    return output


def summarize(out):
    """Derive all comparisons from stored outcomes. No network or optimizer calls."""

    def read(path):
        return json.loads((out / path).read_text())

    logs = [json.loads(line) for line in (out / "api.jsonl").read_text().splitlines()]
    cases, advice = read("cases.json"), read("plans.json")
    rows = read("paired.json")
    stats = branch_metrics(rows)
    stats.update(
        reviewed=len(rows),
        api_calls=len(logs),
        calls_by_stage=Counter(x["kind"] for x in logs),
        input_tokens=sum(x.get("input_tokens", 0) for x in logs),
        output_tokens=sum(x.get("output_tokens", 0) for x in logs),
        shifted=sum(
            x["case"]["candidate"] != p["b"] for x, p in zip(cases, advice, strict=True)
        ),
    )
    for opponent in ("pool", "random"):
        results = {a: read(f"{opponent}-{a}.json") for a in ARMS}
        stats[opponent] = {a: r["summary"] for a, r in results.items()}
        stats[opponent + "_vs_ppo"] = {
            a: paired(r, results["ppo"]) for a, r in results.items() if a != "ppo"
        }
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "checkpoint", type=Path, help="plain PPO trained with the current league"
    )
    p.add_argument(
        "--opponent-pool", type=Path, required=True, help="separate evaluation league"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--advice", type=int, default=100)
    p.add_argument(
        "--imitation-mode",
        choices=("reward", "goal", "goal_reward"),
        help="guide admission and weighting (default goal_reward, reward for v1 replay)",
    )
    p.add_argument(
        "--calls",
        type=int,
        default=0,
        help="total requests including existing log, zero replays only",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--series", type=int, default=1000)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if (
        min(args.games, args.advice, args.workers, args.series, args.samples) < 1
        or args.samples > 1000
        or args.calls < 0
    ):
        p.error("invalid budget or sample counts")
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    def save(key, value):
        (out / key).write_text(json.dumps(value, indent=2))

    ckpt = args.checkpoint
    original_state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if (
        original_state.get("goals")
        or not original_state.get("league")
        or not original_state.get("skip_passes")
    ):
        p.error("expected a plain PPO decision league checkpoint")
    bench = load_league(args.opponent_pool)
    policy = load(ckpt)
    saved = out / "cases.json"
    existing = json.loads(saved.read_text()) if saved.exists() else None
    replay_v1 = bool(existing and "signals" in existing[0]["case"])
    imitation_mode = args.imitation_mode or ("reward" if replay_v1 else "goal_reward")
    if replay_v1 and imitation_mode != "reward":
        p.error("v1 has no goal assessments")
    if replay_v1 and args.calls:
        p.error("v1 is replay only. Use a new output directory for new requests")
    originals = collect_data(ckpt, args.games, args.workers)
    cases = prepare(policy, originals, args.advice, replay_v1=replay_v1)
    if not cases:
        p.error("no eligible plateau windows")
    if existing is not None and existing != json.loads(json.dumps(cases)):
        p.error("different cases in output directory")
    save("cases.json", cases)
    build = dalmuti_astra_v1.body if replay_v1 else body
    if args.prepare_only:
        if not replay_v1:
            save(
                "preview.json",
                json.loads(body("window", [r["case"] for r in cases[:4]])["input"]),
            )
        return
    advisor = Advisor(out / "api.jsonl", args.calls, build=build)
    advice = plans(advisor, cases)
    save("plans.json", advice)
    records = execute(
        policy,
        load_league(ckpt),
        originals,
        cases,
        advice,
        advisor,
        replay_v1=replay_v1,
    )
    rows, branches = verify(ckpt, originals, records, args.workers, args.samples)
    label_training(rows, branches, imitation_mode)
    save("paired.json", rows)
    for arm in ARMS:
        fit(ckpt, originals, branches, arm, out, imitation_mode=imitation_mode)
        for opponent, bot, batch in (("pool", bench, 100), ("random", None, 50)):
            result = evaluate(
                load(out / f"{arm}.pt"), bot, "policy", args.series, batch=batch
            )
            save(f"{opponent}-{arm}.json", result)
            print(arm, opponent, result["summary"]["first"], flush=True)
    save("probabilities.json", action_diagnostics(out, ckpt, records, rows))
    summarize(out)


if __name__ == "__main__":
    main()
