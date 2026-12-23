"""Review plateau alternatives by predicted novelty, then verify on fresh branches."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti import ACTION_ID, load_policy
from experiments.dalmuti_audit import local, name, normalized, preview, shortlist
from experiments.dalmuti_compare import LeagueDecisionEnv, collect
from experiments.dalmuti_league import League
from experiments.dalmuti_world import encode
from vlm_rl.world import LatentWorld


def route(count, disagreement, limit):
    if count < 5:
        return "low_support"
    if disagreement > limit:
        return "uncertain"
    return "supported"


@torch.no_grad()
def propose(policy, encoder, world, saved, originals, pairs, *, compare_plays=False):
    # This stage must not read snapshots or branch outcomes.
    groups = []
    for s, _ in pairs:
        step = originals[s.episode].rollout.steps[s.b]
        if step.obs.choices[0].kind in ("play", "pass"):
            groups.append((s, step))
    if not groups:
        return []
    obs = [step.obs for _, step in groups]
    rows = [(o, i) for o in obs for i in range(len(o.choices))]
    z, a = encode(encoder, rows)
    forecast = world(z, a)
    score = (1 - forecast.terminal) * world.novelty(forecast.following, saved["bank"])
    logits, _ = policy(policy._inputs(obs))
    probabilities = logits.softmax(-1)
    records = []
    start = 0
    for (s, step), probs in zip(groups, probabilities, strict=True):
        moves = step.obs.choices
        values = score[start : start + len(moves)]
        weights = probs[: len(moves)]
        if compare_plays:
            # Restrict both the alternatives and the PPO comparator to submissions.
            if step.obs.choices[step.action].kind != "play":
                start += len(moves)
                continue
            weights = weights * torch.tensor([m.kind == "play" for m in moves])
            weights = weights / weights.sum()
        baseline = float(values @ weights)
        for i, move in enumerate(moves):
            if i == step.action or (compare_plays and move.kind != "play"):
                continue
            count = int(saved["counts"][ACTION_ID[move]])
            uncertainty = float(forecast.disagreement[start + i])
            status = route(count, uncertainty, float(saved["limit"]))
            records.append(
                (
                    s,
                    i,
                    {
                        "move": name(move),
                        "status": status,
                        "support": count,
                        "disagreement": uncertainty,
                        "predicted_gain": float(values[i]) - baseline,
                    },
                )
            )
        start += len(moves)
    return records


def select(records, budget):
    # Reserve half the slots for real exploration rather than trusting extrapolation.
    supported = sorted(
        (
            r
            for r in records
            if r[2]["status"] == "supported" and r[2]["predicted_gain"] > 0
        ),
        key=lambda r: -r[2]["predicted_gain"],
    )
    unknown = sorted(
        (r for r in records if r[2]["status"] != "supported"),
        key=lambda r: (r[2]["support"], -r[2]["disagreement"]),
    )
    used = set()
    selected = []
    for pool, limit in ((unknown, budget // 2), (supported, budget), (unknown, budget)):
        for s, i, info in pool:
            if len(selected) >= limit:
                break
            if s.episode not in used:
                selected.append((s, i, info))
                used.add(s.episode)
    return selected


@torch.no_grad()
def verify(
    policy,
    encoder,
    world,
    bank,
    league,
    original,
    s,
    i,
    repeats,
    *,
    compare_plays=False,
):
    obs = original.rollout.steps[s.b].obs
    env = LeagueDecisionEnv(league, players=len(obs.order))
    logits, _ = policy(policy._inputs([obs]))
    dist = torch.distributions.Categorical(logits=logits)
    entropy = float(dist.entropy() / torch.tensor(len(obs.choices)).log())
    if compare_plays:
        mask = torch.tensor([m.kind != "play" for m in obs.choices])
        dist = torch.distributions.Categorical(
            logits=logits.masked_fill(mask, -torch.inf)
        )
    following = []
    for j in range(repeats):
        seed = 2**40 + s.episode * repeats + j
        torch.manual_seed(seed)
        for action in (int(dist.sample().item()), i):
            if env.restore(original.snapshots[s.b], seed=seed) != obs:
                raise RuntimeError("failed to restore plateau")
            result = env.step(action)
            following.append(None if result.done else result.observation)
    values = torch.zeros(len(following))
    live = [(o, 0) for o in following if o is not None]
    if live:
        values[torch.tensor([o is not None for o in following])] = world.novelty(
            encode(encoder, live)[0], bank
        )
    return entropy, values.view(-1, 2).mean(0).tolist()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("league", type=Path)
    p.add_argument("world", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2**36)
    p.add_argument(
        "--compare-plays",
        action="store_true",
        help="Condition both actions and baseline on submitting cards",
    )
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--repeats", type=int, default=8)
    args = p.parse_args()
    if min(args.games, args.budget, args.repeats) < 1:
        p.error("positive counts required")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(args.league)
    data = torch.load(args.league, weights_only=True, map_location="cpu")
    if not data.get("league") or not data["skip_passes"]:
        p.error("expected a league with skipped forced passes")
    league = League(data["league"]["capacity"])
    league.load_models(data["league"]["models"], policy)
    encoder = load_policy(args.world)
    saved = torch.load(args.world, weights_only=True, map_location="cpu")
    world = LatentWorld(**saved["config"])
    world.load_state_dict(saved["world"])
    world.eval()
    seed = args.seed
    torch.manual_seed(seed + 123)
    originals = []
    for offset in range(0, args.games, 10):
        batch = collect(
            policy,
            seed + offset,
            min(10, args.games - offset),
            offset,
            True,
            league,
            True,
        )
        originals.extend(map(normalized, batch))
    pairs, _ = shortlist(originals, args.games, 17)
    records = propose(
        policy,
        encoder,
        world,
        saved,
        originals,
        pairs,
        compare_plays=args.compare_plays,
    )
    chosen = select(records, args.budget)
    summary = {
        "seed": seed,
        "compare_plays": args.compare_plays,
        "actions": dict(Counter(info["status"] for _, _, info in records)),
        "deals": len({s.episode for s, _, _ in records}),
    }
    print(summary, flush=True)
    results = []
    with (args.out / "world-preview.jsonl").open("w") as f:
        for s, i, info in chosen:
            original = originals[s.episode]
            entropy, (baseline, alternative) = verify(
                policy,
                encoder,
                world,
                saved["bank"],
                league,
                original,
                s,
                i,
                args.repeats,
                compare_plays=args.compare_plays,
            )
            results.append(
                {
                    "episode": s.episode,
                    "b": s.b,
                    **info,
                    "control": baseline,
                    "actual": alternative,
                    "gain": alternative - baseline,
                }
            )
            case = local(original, s, entropy)
            case["signals"]["world"] = info
            print(json.dumps(preview(case)), file=f)
    for status in summary["actions"]:
        rows = [r for r in results if r["status"] == status]
        if rows:
            summary[status] = {
                "n": len(rows),
                "improved": sum(r["gain"] > 0 for r in rows),
                "mean_gain": fmean(r["gain"] for r in rows),
            }
    (args.out / "world-audit.json").write_text(
        json.dumps(
            {"summary": summary, "repeats": args.repeats, "results": results}, indent=2
        )
    )
    print(summary)


if __name__ == "__main__":
    main()
