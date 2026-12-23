"""Review a completed intervention using bounded public continuations. No PPO updates."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev

import torch

from experiments import dalmuti_revision as revision
from experiments.astra_cost import cost, report
from experiments.astra_options import STR, Advisor, payload
from experiments.astra_selected import read_log
from experiments.dalmuti_astra import Execution, execute, finish_guidance
from experiments.dalmuti_compare import LeagueDecisionEnv
from experiments.dalmuti_goal_eval import load, load_league
from experiments.dalmuti_prompt import CONTEXT, RULES, body, cards, name

INSTRUCTIONS = """Review each separate deal using the referenced plan. This is a retrospective simulator test.
Compare autonomous play from root to the guided prefix plus autonomous suffixes.
The plan's handoff test and its broader goal can differ. Assess goal_status and
whether PPO used the opportunity, including alternative ways PPO could benefit.
Suffixes share one realized prefix and a fixed hidden deal. Samples are noisy.
Examples show up to two PPO decisions and bounded public responses. Counts by
table refer to the second decision. Differences in sampled scores or moves
alone do not establish causation. Do not assume future or hidden cards.
Choose one test for each row. keep retains the current handoff. extend tries
further guidance starting at the handoff state (never at a terminal).
revise tries a new plan starting at root. gather_more requests extra paired
samples if uncertainty could change the decision. If already resampled,
gather_more records an inconclusive result without another request.
For extend or revise, copy action exactly from the corresponding state's legal
list and set a new goal, observable success test handoff and distinct abort test.
For keep or gather_more return null for action, goal, handoff and abort.
Give brief Korean evidence and one falsifiable hypothesis. No other commentary."""


def build(kind, items):
    if kind != "review":
        return body(kind, items)
    names = sorted(
        {
            a
            for item in items
            for key in ("root", "handoff")
            for a in item["state"][key]["legal"]
        }
    )
    optional = {"type": ["string", "null"]}
    fields = {
        "decision": {
            "type": "string",
            "enum": ["keep", "extend", "revise", "gather_more"],
        },
        "goal_status": {
            "type": "string",
            "enum": ["achieved", "partial", "failed", "uncertain"],
        },
        "opportunity_used": {
            "type": "string",
            "enum": ["yes", "no", "mixed", "unclear"],
        },
        "evidence": STR,
        "hypothesis": STR,
        "action": {**optional, "enum": [*names, None]},
        "goal": optional,
        "handoff": optional,
        "abort": optional,
    }
    return payload(kind, items, rules=RULES, instructions=INSTRUCTIONS, fields=fields)


def build_uncached(kind, items):
    # Explicit caching without breakpoints avoids writes for one-off simulator states.
    return {**build(kind, items), "prompt_cache_options": {"mode": "explicit"}}


def transition(before, action, after):
    delta = after.history[len(before.history) + 1 :]
    return {
        "move": name(before.choices[action]),
        "public_after": [(e.player, name(e.action)) for e in delta[-8:]],
        "omitted": max(0, len(delta) - 8),
        "next_table": cards(after.table),
        "opener": after.trick_leader,
        "sizes": after.sizes,
        "finished": after.finished,
    }


@torch.inference_mode()
def simulate(env, model, snapshot, seed, prefix=0.0):
    obs = env.restore(snapshot, seed=seed)
    torch.manual_seed(seed)
    steps = []
    total = prefix
    for _ in range(643):
        action, _, _ = model.act(obs)
        result = env.step(action)
        total += result.reward
        if len(steps) < 2:
            steps.append(transition(obs, action, result.observation))
        obs = result.observation
        if result.terminated:
            return {
                "steps": steps,
                "score": total / (len(obs.order) - 1),
                "place": int(len(obs.order) - total),
            }
        if result.truncated:
            break
    raise RuntimeError("incomplete deal")


def stats(samples):
    scores = [r["score"] for r in samples]
    return {
        "n": len(samples),
        "mean_score": round(fmean(scores), 6),
        "sd": round(pstdev(scores), 6),
        "first_rate": round(fmean(r["place"] == 1 for r in samples), 6),
        "places": dict(sorted(Counter(r["place"] for r in samples).items())),
    }


def trace_summary(samples):
    groups = defaultdict(list)
    responses = Counter()
    for row in samples:
        steps = row["steps"]
        if steps:
            groups[steps[0]["move"]].append(row)
        if len(steps) > 1:
            responses[tuple(steps[0]["next_table"]), steps[1]["move"]] += 1
    counts = Counter({move: len(group) for move, group in groups.items()})
    examples = []
    for move, _ in counts.most_common(2):
        group = groups[move]
        mean = fmean(r["score"] for r in group)
        typical = min(group, key=lambda r: abs(r["score"] - mean))
        examples.append({"steps": typical["steps"][:2], "place": typical["place"]})
    top = responses.most_common(12)
    return {
        "first_counts": dict(counts.most_common(12)),
        "other_first": sum(counts.values()) - sum(c for _, c in counts.most_common(12)),
        "second_by_table": [[table, move, count] for (table, move), count in top],
        "other_second": sum(responses.values()) - sum(c for _, c in top),
        "examples": examples,
    }


@dataclass
class Trial:
    case: int
    root: object
    record: dict

    @property
    def prefix(self):
        return sum(s.reward for s in self.record["moves"])

    @property
    def players(self):
        return len(self.record["end_observation"].order)

    def compare(self, model, pool, count, seed):
        env = LeagueDecisionEnv(pool, players=self.players)
        baseline = [simulate(env, model, self.root, seed + i) for i in range(count)]
        end = self.record["end"]
        if end is None:
            # A terminal prefix has a single observed outcome, no fictitious repeats.
            return baseline, [
                {
                    "steps": [],
                    "score": self.prefix / (self.players - 1),
                    "place": int(self.players - self.prefix),
                }
            ]
        return baseline, [
            simulate(env, model, end, seed + i, self.prefix) for i in range(count)
        ]

    def request(self, baseline, guided, extra=False):
        r = self.record
        moves = [name(s.obs.choices[s.action]) for s in r["moves"]]
        handoff = (
            CONTEXT.handoff(r["end_observation"], moves)
            if r["end"] is not None
            else {"legal": [], "terminal": True, "guided_moves": moves}
        )
        return {
            "plan": r["plan"],
            "state": {
                "root": CONTEXT.handoff(r["moves"][0].obs, []),
                "handoff": handoff,
                "k": len(moves),
                "stop": r["stop"],
                "assessment": r["checks"][-1]["status"],
                "evidence": r["checks"][-1]["evidence"],
                "resampled": extra,
                "control": stats(baseline),
                "guided": stats(guided),
                "after_handoff": trace_summary(guided),
            },
        }

    def restart(self, answer):
        if answer["decision"] == "extend":
            if self.record["end"] is None:
                raise ValueError("cannot extend a terminal intervention")
            return self.record["end"], self.record["end_observation"], self.prefix
        if answer["decision"] == "revise":
            return self.root, self.record["moves"][0].obs, 0.0
        raise ValueError("no alternative requested")


def review(trials, model, pool, advisor, n):
    # Reserve 2^16 seeds per record and disjoint streams for additional evidence.
    pairs = [t.compare(model, pool, n, 2**28 + i * 2**16) for i, t in enumerate(trials)]
    requests = [t.request(*pair) for t, pair in zip(trials, pairs, strict=True)]
    answers = advisor.get("review", requests, 4)
    histories = [[a] for a in answers]
    more = [i for i, a in enumerate(answers) if a["decision"] == "gather_more"]
    if more:
        for i in more:
            t = trials[i]
            base, post = t.compare(model, pool, n, 2**28 + i * 2**16 + 2**14)
            pairs[i][0].extend(base)
            if t.record["end"] is not None:
                pairs[i][1].extend(post)
            requests[i] = t.request(*pairs[i], extra=True)
        for i, a in zip(
            more, advisor.get("review", [requests[i] for i in more], 4), strict=True
        ):
            histories[i].append(a)
    return [
        {"case": t.case, "repeat": t.record["repeat"], "packet": p, "reviews": h}
        for t, p, h in zip(trials, requests, histories, strict=True)
    ]


def replay_trials(args, pool):
    # Recreate guided prefixes from cached public decisions. Never load prior test results.
    originals = torch.load(args.rollouts, map_location="cpu", weights_only=False)
    cases, plans = [
        json.loads((args.source / f).read_text()) for f in ("cases.json", "plans.json")
    ]
    past = json.loads((args.previous / "development.json").read_text())
    selected = set(args.ids or [r["id"] for r in past])
    if not selected.issubset({r["id"] for r in past}):
        raise ValueError("unknown case id")
    offline = Advisor(args.previous / "api.jsonl", 0, build=revision.build)
    trials = []
    for i, r in enumerate(past):
        if r["id"] not in selected:
            continue
        j = r["id"] - 1
        original = originals[cases[j]["episode"]]
        branch, _ = revision.lock_branch(cases[j], plans[j], original)
        previous = r["trials"][args.stage - 1]
        repeats = len(previous["runs"])
        records = execute(
            None,
            pool,
            originals,
            [branch],
            [previous["plan"]],
            offline,
            repeats=repeats,
            seed_base=revision.stream(args.stage) + i * repeats,
        )
        for record, saved in zip(records, previous["runs"], strict=True):
            moves = [name(s.obs.choices[s.action]) for s in record["moves"]]
            if (
                moves != saved["moves"]
                or record["checks"][-1]["status"] != saved["status"]
            ):
                raise ValueError("guided prefix mismatch")
            trials.append(Trial(r["id"], original.snapshots[branch["start"]], record))
    return trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("source", type=Path, help="original cases and plans")
    p.add_argument("rollouts", type=Path, help="trusted local simulator archive")
    p.add_argument(
        "previous", type=Path, help="revision run with cached Astra executions"
    )
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--stage", type=int, default=2)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument(
        "--no-cache-write",
        action="store_true",
        help="avoid API prompt-cache writes on one-off inputs, retaining local replay",
    )
    p.add_argument(
        "--calls",
        type=int,
        default=0,
        help="cumulative API cap including previous attempts",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.stage <= 5 or not 2 <= args.samples <= 1024 or args.calls < 0:
        p.error("invalid stage, sample count or request cap")
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)

    def save(name, data):
        (args.out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    model, pool = load(args.checkpoint), load_league(args.checkpoint)
    trials = replay_trials(args, pool)
    print("restored", len(trials), flush=True)
    log = args.out / "api.jsonl"
    advisor = Advisor(
        log, args.calls, build=build_uncached if args.no_cache_write else build
    )
    prior = advisor.calls
    try:
        rows = review(trials, model, pool, advisor, args.samples)
        save("reviews.json", rows)
        print(
            "reviews", Counter(r["reviews"][-1]["decision"] for r in rows), flush=True
        )
        check_alternatives(trials, rows, model, pool, advisor, args.samples)
        save("results.json", rows)
    finally:
        usage = report(log, len({t.case for t in trials}))
        usage["reviewed_executions"] = len(trials)
        usage["estimated_usd_per_execution"] = usage["total"]["estimated_usd"] / len(
            trials
        )
        usage["current_run"] = cost(read_log(log)[prior:])
        save("cost.json", usage)
        print(
            "current usage",
            usage["current_run"],
            "cumulative usage",
            usage["total"],
            flush=True,
        )


def execute_alternatives(trials, rows, pool, advisor):
    """Replay or execute the fixed proposals, without scoring their continuations."""
    proposals = defaultdict(list)
    for i, (trial, row) in enumerate(zip(trials, rows, strict=True)):
        answer = row["reviews"][-1]
        mode = answer["decision"]
        if mode not in ("extend", "revise"):
            continue
        snap, expected, prefix = trial.restart(answer)
        # The alternative executor sees no scores, held-out paths or simulator outcomes.
        plan = {k: answer[k] for k in ("goal", "handoff", "abort")}
        plan["first"] = answer["action"]
        for j in range(2):
            env = LeagueDecisionEnv(pool, players=trial.players)
            obs = env.restore(snap, seed=2**26 + i * 2 + j)
            if obs != expected:
                raise RuntimeError("alternative restart mismatch")
            run = Execution(
                trial.record["episode"],
                trial.record["b"]
                + (len(trial.record["moves"]) if mode == "extend" else 0),
                plan,
                j,
                env,
                obs,
            )
            run.move(plan["first"])
            proposals[mode].append((i, run, prefix))

    alternatives = defaultdict(list)
    for mode, runs in proposals.items():
        records = finish_guidance(
            [run for _, run, _ in runs], advisor, 2 if mode == "extend" else 4
        )
        for (i, _, prefix), rec in zip(runs, records, strict=True):
            alternatives[i].append((prefix, rec))
    return alternatives


def check_alternatives(trials, rows, model, pool, advisor, n):
    """Freeze all review choices before new seeds. Only live public states reach the executor."""
    alternatives = execute_alternatives(trials, rows, pool, advisor)
    for i, (t, row) in enumerate(zip(trials, rows, strict=True)):
        seed = 2**27 + i * 2**16
        base, post = t.compare(model, pool, 2 * n, seed)
        test = {"control": stats(base), "handoff": stats(post)}
        if i in alternatives:
            runs = []
            for j, (prefix, rec) in enumerate(alternatives[i]):
                env = LeagueDecisionEnv(pool, players=t.players)
                prefix += sum(s.reward for s in rec["moves"])
                if rec["end"] is None:
                    samples = [
                        {
                            "score": prefix / (t.players - 1),
                            "place": int(t.players - prefix),
                        }
                    ]
                else:
                    samples = [
                        simulate(env, model, rec["end"], seed + j * n + k, prefix)
                        for k in range(n)
                    ]
                runs.append(
                    {
                        "actions": [
                            name(s.obs.choices[s.action]) for s in rec["moves"]
                        ],
                        "status": rec["checks"][-1]["status"],
                        "outcomes": stats(samples),
                    }
                )
            test["alternative_runs"] = runs
            # A terminal execution and a nonterminal execution have equal weight.
            test["alternative"] = {
                key: fmean(r["outcomes"][key] for r in runs)
                for key in ("mean_score", "first_rate")
            }
            test["change_vs_handoff"] = round(
                test["alternative"]["mean_score"] - test["handoff"]["mean_score"], 6
            )
        row["held_out"] = test


if __name__ == "__main__":
    main()
