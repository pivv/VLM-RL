"""Audit the existing value selector on league deals without calling Astra."""

import argparse
import itertools
import json
from collections import Counter
from dataclasses import replace
from math import log
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti import ACTION_ID, load_policy
from experiments.dalmuti_attention import uncontested_leader
from experiments.dalmuti_compare import LeagueDecisionEnv, collect
from experiments.dalmuti_league import League
from experiments.dalmuti_prompt import cards, name
from vlm_rl.context import Window
from vlm_rl.intervention import Trigger
from vlm_rl.neighborhood import LatentBank
from vlm_rl.rollout import continue_policy

WINDOWS = (2, 4, 8)
MAX_CHANGE = 0.03
TARGET = 0.8


def normalized(original):
    """Critic units are points, with different maxima for 4 through 8 seats."""
    r = original.rollout
    scale = len(r.steps[0].obs.order) - 1
    steps = tuple(
        replace(s, value=s.value / scale, reward=s.reward / scale) for s in r.steps
    )
    return replace(
        original, rollout=replace(r, steps=steps, bootstrap=r.bootstrap / scale)
    )


def shortlist(originals, budget, seed, *, balance_windows=False, max_change=MAX_CHANGE):
    trigger = Trigger(
        TARGET,
        max_change,
        WINDOWS,
        budget,
        warmup_updates=0,
        eligible=lambda o, k: len(o.choices) > 1,
    )
    candidates = trigger.candidates(originals)
    if budget == 0:
        return [], candidates
    # Keep at most one branch per deal. Avoid spending all calls at one table size.
    # Optional diagnostic: balance window lengths and player counts, without
    # allowing multiple overlapping segments of the same deal into the budget.
    queues = {
        (n, k): [] for k in (WINDOWS if balance_windows else (0,)) for n in range(4, 9)
    }
    seen = set()
    rng = Random(seed)
    for c in sorted(candidates, key=lambda s: -s.score):
        steps = originals[c.episode].rollout.steps
        k = c.t - c.b
        # Match the same deal and window length, sampling a different starting point.
        other = [
            i
            for i in range(len(steps) - k)
            if i != c.b and len(steps[i].obs.choices) > 1
        ]
        if not other:
            continue
        group = (len(steps[0].obs.order), k if balance_windows else 0)
        if (group, c.episode) in seen:
            continue
        b = rng.choice(other)
        queues[group].append((c, replace(c, b=b, t=b + k, score=0)))
        seen.add((group, c.episode))
    pairs = []
    used = set()
    while any(queues.values()) and len(pairs) < budget:
        for q in queues.values():
            while q and q[0][0].episode in used:
                q.pop(0)
            if q and len(pairs) < budget:
                pair = q.pop(0)
                pairs.append(pair)
                used.add(pair[0].episode)
    return pairs, candidates


@torch.no_grad()
def coverage(policy, originals, pairs):
    """Only non-shortlisted deals can contribute reference actions."""
    queries = [s for pair in pairs for s in pair]
    held = {s.episode for s in queries}
    ref = [
        step
        for j, o in enumerate(originals)
        if j not in held
        for step in o.rollout.steps
    ]
    if not ref or not queries:
        return {}

    def encode(steps):
        features = []
        legal = torch.zeros(len(steps), len(ACTION_ID), dtype=torch.bool)
        taken = []
        for i, step in enumerate(steps):
            ids = [ACTION_ID[a] for a in step.obs.choices]
            legal[i, ids] = True
            taken.append(ids[step.action])
        for i in range(0, len(steps), 32):
            inputs = policy._inputs([s.obs for s in steps[i : i + 32]])
            features.append(policy.encode(inputs).cpu())
        return torch.cat(features), legal, torch.tensor(taken)

    bank = LatentBank(*encode(ref))
    steps = [originals[s.episode].rollout.steps[s.b] for s in queries]
    x, legal, _ = encode(steps)
    neighbors = bank.query(x, legal, k=min(64, len(ref)))
    missing = neighbors.missing(legal, minimum=32)
    return {
        s: {
            "matching_neighbors": int(neighbors.support[i]),
            "missing_fraction": None
            if torch.isnan(missing[i])
            else round(missing[i].item(), 5),
        }
        for i, s in enumerate(queries)
    }


@torch.no_grad()
def successor_coverage(policy, originals, pairs, checkpoint):
    """Compare effects of each available move to actual visits from other deals."""
    from experiments.dalmuti_successor import predict

    queries = [s for pair in pairs for s in pair]
    held = {s.episode for s in queries}
    ref = [
        (step.obs, step.action)
        for i, o in enumerate(originals)
        if i not in held
        for step in o.rollout.steps
        if step.obs.choices[0].kind in ("play", "pass")
    ]
    if len(ref) < 16:
        return {}
    queries_by_segment = {}
    for s in queries:
        obs = originals[s.episode].rollout.steps[s.b].obs
        if obs.choices[0].kind in ("play", "pass"):
            queries_by_segment[s] = [(obs, i) for i in range(len(obs.choices))]
    if not queries_by_segment:
        return {}
    choices = ref + [x for q in queries_by_segment.values() for x in q]
    with torch.random.fork_rng(devices=[]):
        _, _, keys = predict(checkpoint, choices, policy=policy)
    distances = (
        torch.cdist(keys[len(ref) :], keys[: len(ref)])
        .topk(16, largest=False)
        .values.mean(1)
    )
    result = {}
    for (s, group), values in zip(
        queries_by_segment.items(),
        distances.split([len(q) for q in queries_by_segment.values()]),
        strict=True,
    ):
        result[s] = {
            "effect_distance": {
                name(o.choices[i]): round(v, 4)
                for (o, i), v in zip(group, values.tolist(), strict=True)
            }
        }
    return result


@torch.no_grad()
def check_effects(policy, league, originals, pairs, checkpoint, repeats):
    """Offline calibration on fixed deals. Never send these outcomes to a guide."""
    from experiments.dalmuti_successor import predict

    moves = []
    for s, _ in pairs:
        o = originals[s.episode].rollout.steps[s.b].obs
        if o.choices[0].kind in ("pass", "play"):
            moves.extend((s, o, i) for i in range(len(o.choices)))
    if not moves:
        return []
    with torch.random.fork_rng(devices=[]):
        probs, _, _ = predict(checkpoint, [(o, i) for _, o, i in moves], policy=policy)
    checks = []
    for (s, o, i), predicted in zip(moves, probs.tolist(), strict=True):
        counts = [0, 0, 0]
        env = LeagueDecisionEnv(league, players=len(o.order))
        for j in range(repeats):
            restored = env.restore(
                originals[s.episode].snapshots[s.b],
                seed=2**39 + s.episode * repeats + j,
            )
            if restored != o:
                raise RuntimeError("could not restore selected decision")
            out = env.step(i)
            counts[0 if out.done else 1 + int(bool(out.observation.table))] += 1
        checks.append(
            {
                "episode": s.episode,
                "b": s.b,
                "action": name(o.choices[i]),
                "predicted": predicted,
                "observed": counts,
            }
        )
    return checks


def compact(step):
    o = step.obs
    return {
        "hand": cards(o.hand),
        "seat": o.seat,
        "order": o.order,
        "sizes": o.sizes,
        "table": cards(o.table),
        "last": o.last_player,
        "opener": o.trick_leader,
        "active": [s for s in o.order if o.sizes[s]],
        "lead_if_unbeaten": uncontested_leader(o),
        "passes": o.passes,
        "given": cards(o.given),
        "received": cards(o.received),
        "recent": [(e.player, name(e.action)) for e in o.history[-6:]],
        "legal_actions": [name(a) for a in o.choices],
        "played": name(o.choices[step.action]),
        "r": step.reward,
        "value": round(step.value, 5),
    }


def local(original, segment, entropy):
    steps = original.rollout.steps
    w = Window.around(len(steps), segment.b, before=1, after=1)
    return {
        "candidate": w.candidate,
        "trajectory": w.extract(steps, compact),
        "clipped_left": w.start > 0,
        "clipped_right": w.stop < len(steps),
        "signals": signals(steps, segment, entropy),
    }


def signals(steps, segment, entropy):
    values = [s.value for s in steps[segment.b : segment.t + 1]]
    change = fmean(abs(b - a) for a, b in itertools.pairwise(values))
    return {
        "k": segment.t - segment.b,
        "mean_abs_change": round(change, 6),
        "end_value": round(values[-1], 5),
        "gap": round(TARGET - values[-1], 5),
        "relative_entropy": round(entropy, 5),
    }


RULES = """One deal of The Great Dalmuti. Finish earlier to maximize
(players - place)/(players - 1). Seat IDs index sizes. Order lists seats from
highest to lowest social position. There are r copies of rank r (1 to 12)
and two Jesters J. Lead any legal set. Respond with the same number of
cards of a lower rank or pass. Passing does not prevent later play. After
all other active seats pass the last player to submit leads again, or the
next active seat if that player finished. J matches its accompanying rank.
J alone ranks 13. The two bottom seats give their best two and one cards
to the top two respectively (J is worst for this tax); the top two choose
what to give back. Both J allow a revolution cancelling tax and reversing
order only if declared by the lowest seat. Use only listed legal actions."""

PLANNER = """Inspect this local PPO window for a possible plateau. Select a
zero-based branch index b inside the trajectory and copy one legal_actions
string at b as first. Give a minimal goal and an observable handoff test for
an executor deciding when to return control to PPO. Preserve sound play if
appropriate. Signals describe the candidate only. k is a detection window in
learner decisions, not the duration of intervention. Values are normalized
critic estimates. Gap is 0.8 minus end_value. Relative entropy is divided by
maximum entropy. Missing fraction measures untried legal actions among up to 64 neighbors with identical legal sets. Null means insufficient evidence.
If present, effect_distance is the mean distance to 16 nearest predicted action effects
in other deals. A large distance indicates novelty in this model, not expected gain.
If present, a world candidate is an exploratory action. Model disagreement and
training support are diagnostics, and projected novelty is not a reward.
Use later events only for diagnosis. Do not assume the same
future or expose later information in the plan. A clipped edge is not terminal."""


def preview(case):
    from experiments.astra_options import payload

    names = sorted({a for s in case["trajectory"] for a in s["legal_actions"]})
    return payload("window", [case], rules=RULES, names=names, instructions=PLANNER)


def summarize(rows):
    result = {}
    for method in ("value", "random"):
        selected = [r for r in rows if r["method"] == method]
        if not selected:
            continue

        def decision(r):
            c = r["case"]
            return c["trajectory"][c["candidate"]]

        result[method] = {
            "actions": Counter(decision(r)["played"].split()[0] for r in selected),
            "mean_change": fmean(
                r["case"]["signals"]["mean_abs_change"] for r in selected
            ),
            "supported": sum(
                r["case"]["signals"].get("missing_fraction") is not None
                for r in selected
            ),
            "mean_value": fmean(decision(r)["value"] for r in selected),
            "control": fmean(fmean(r["control"]) for r in selected),
            "delta": fmean(r["delta"] for r in selected),
            "improved": sum(r["delta"] > 1e-9 for r in selected),
            "worse": sum(r["delta"] < -1e-9 for r in selected),
        }
    return result


@torch.no_grad()
def probe(policy, league, original, segment, repeats, seed):
    """Compare a prechosen runner-up action to fresh PPO, then PPO on both arms."""
    step = original.rollout.steps[segment.b]
    obs = step.obs
    n = len(obs.order)
    logits, _ = policy(policy._inputs([obs]))
    dist = torch.distributions.Categorical(logits=logits)
    second = logits[0].argsort(descending=True)[1].item()
    env = LeagueDecisionEnv(league, players=n)
    snapshot = original.snapshots[segment.b]

    def play(i, alternate):
        restored = env.restore(snapshot, seed=seed + i)
        if restored != obs:
            raise RuntimeError("branch mismatch")
        torch.manual_seed(seed + i)
        sampled = policy.act(obs)[0]
        outcome = env.step(second if alternate else sampled)
        suffix = continue_policy(env, policy, outcome, original.horizon - 1)
        if not suffix.terminated:
            raise RuntimeError("incomplete suffix")
        return (outcome.reward + sum(s.reward for s in suffix.steps)) / (n - 1)

    control = [play(i, False) for i in range(repeats)]
    alt = [play(i, True) for i in range(repeats)]
    return {
        "players": n,
        "b": segment.b,
        "score": segment.score,
        "second": name(obs.choices[second]),
        "case": local(original, segment, dist.entropy().item() / log(len(obs.choices))),
        "control": control,
        "alternative": alt,
        "delta": fmean(alt) - fmean(control),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--successor",
        type=Path,
        help="Optional frozen next-decision model for play/pass distances",
    )
    p.add_argument(
        "--verify-effects",
        type=int,
        default=0,
        help="Extra paired continuations per legal move for offline calibration",
    )
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--balance-windows", action="store_true")
    p.add_argument("--max-change", type=float, default=MAX_CHANGE)
    args = p.parse_args()
    if min(args.games, args.budget, args.repeats) < 1:
        p.error("positive counts required")
    if args.verify_effects < 0 or (args.verify_effects and not args.successor):
        p.error(
            "--verify-effects requires a successor checkpoint and a nonnegative count"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    policy = load_policy(args.checkpoint)
    data = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if not data.get("league") or not data["skip_passes"]:
        p.error("expected league checkpoint trained with --skip-passes")
    league = League(data["league"]["capacity"])
    league.load_models(data["league"]["models"], policy)
    seed = 2**36
    torch.manual_seed(seed + 123)
    originals = []
    for i in range(0, args.games, 10):
        batch = collect(
            policy, seed + i, min(10, args.games - i), i, True, league, True
        )
        originals.extend(map(normalized, batch))
    pairs, candidates = shortlist(
        originals,
        args.budget,
        17,
        balance_windows=args.balance_windows,
        max_change=args.max_change,
    )
    support = coverage(policy, originals, pairs)
    if args.successor:
        for s, signals in successor_coverage(
            policy, originals, pairs, args.successor
        ).items():
            support.setdefault(s, {}).update(signals)
    report = {
        "games": args.games,
        "max_change": args.max_change,
        "balance_windows": args.balance_windows,
        "threshold_games": {
            str(x): len(
                {s.episode for s in shortlist(originals, 0, 17, max_change=x)[1]}
            )
            for x in (0.003, 0.005, 0.01, 0.02, 0.03)
        },
        "decisions": sum(len(o.rollout.steps) for o in originals),
        "windows": Counter(s.t - s.b for s in candidates),
        "eligible_games": len({c.episode for c in candidates}),
        "selected": len(pairs),
        "selected_k": Counter(c.t - c.b for c, _ in pairs),
        "repeats": args.repeats,
    }
    print(json.dumps(report), flush=True)
    with (args.out / "audit.jsonl").open("w") as f:
        for j, pair in enumerate(pairs):
            for method, s in zip(("value", "random"), pair, strict=True):
                row = probe(
                    policy,
                    league,
                    originals[s.episode],
                    s,
                    args.repeats,
                    2**37 + j * args.repeats,
                )
                row["case"]["signals"].update(support.get(s, {}))
                print(
                    json.dumps(dict(method=method, episode=s.episode, **row)),
                    file=f,
                    flush=True,
                )
    rows = [
        json.loads(line) for line in (args.out / "audit.jsonl").read_text().splitlines()
    ]
    report["results"] = summarize(rows)
    with (args.out / "astra-preview.jsonl").open("w") as f:
        for row in rows:
            if row["method"] == "value":
                print(json.dumps(preview(row["case"])), file=f)
    if args.verify_effects:
        checks = check_effects(
            policy, league, originals, pairs, args.successor, args.verify_effects
        )
        (args.out / "calibration.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(report["results"]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
