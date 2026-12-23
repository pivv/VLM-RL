"""Rank public decisions without Astra, then probe the shortlisted branches offline."""

import argparse
import csv
import math
from pathlib import Path
from random import Random
from statistics import fmean, stdev

import torch

from vlm_rl.envs.blackjack import INSURE, NAMES, SURRENDER, Blackjack
from vlm_rl.intervention import Trigger
from vlm_rl.neighborhood import LatentBank
from vlm_rl.rollout import collect_many

from .blackjack_plateau import load
from .wager_diagnostics import rollouts


def batches(policy, start, rounds):
    torch.manual_seed(start)
    for offset in range(0, rounds, 512):
        seeds = range(start + offset, start + min(offset + 512, rounds))
        yield collect_many(Blackjack, policy, seeds, 96)


def decisions(batch):
    for i, episode in enumerate(batch):
        for j, step in enumerate(episode.rollout.steps):
            if len(step.obs.legal) > 1:
                yield (i, j), step


def reference(models, seed, rounds):
    features, masks, actions = [], [], []
    for i, old in enumerate(models[:-1]):
        for batch in batches(old, seed + 3000000 + i * rounds, rounds):
            steps = [s for _, s in decisions(batch)]
            inputs = models[-1]._inputs([s.obs for s in steps])
            features.append(models[-1].encode(inputs))
            masks.append(inputs[2])
            actions.extend(s.action for s in steps)
    return LatentBank(torch.cat(features), torch.cat(masks), torch.tensor(actions))


def td_target(rollout, j):
    # Standard blackjack uses gamma=1. Only a true terminal has zero future value.
    steps = rollout.steps
    after = steps[j + 1].value if j + 1 < len(steps) else rollout.bootstrap
    return steps[j].reward + after


def diversity_weight(latent, previous):
    """Soft penalty for revisiting a selected representation. Scale is exploratory."""
    if not previous:
        return torch.ones_like(latent[:, 0])
    unit = torch.nn.functional.normalize
    d = (
        (1 - unit(latent.double()) @ unit(torch.stack(previous).double()).T)
        .amin(1)
        .clamp_min(0)
    )
    return d / (d + 0.01)


def rank_batch(models, bank, batch, rng, previous, diverse_only):
    entries = list(decisions(batch))
    if not entries:
        return
    positions, steps = zip(*entries, strict=True)
    policy = models[-1]
    observations = [s.obs for s in steps]
    inputs = policy._inputs(observations)
    legal = inputs[2]
    latent = policy.encode(inputs)
    dist = torch.distributions.Categorical(
        logits=policy.actor(latent).masked_fill(~legal, -torch.inf)
    )
    entropy = dist.entropy()
    confidence = (1 - entropy / legal.sum(-1).log()).clamp(0, 1)
    values = torch.stack([model(inputs)[1] for model in models])
    span = values.amax(0) - values.amin(0)
    neighbors = bank.query(latent, legal)
    missing = neighbors.missing(legal, minimum=32)
    # Same gate and same ranking as the K=1 live selector. TD swaps V' for r + V'.
    trigger = Trigger(
        0.5, 0.1, (1,), warmup_updates=0, eligible=lambda obs, k: len(obs.legal) > 1
    )
    current = {(s.episode, s.b): s.score for s in trigger.candidates(batch)}
    targets = torch.tensor([td_target(batch[i].rollout, j) for i, j in positions])
    delta = (targets - torch.tensor([s.value for s in steps])).abs()
    gap = trigger.target - targets
    td = (gap / (gap + trigger.max_change + delta)).masked_fill(
        (gap <= 0) | (delta > trigger.max_change), torch.nan
    )
    scores = {
        "random": [rng.random() for _ in steps],
        "value": [current.get(p, math.nan) for p in positions],
        "td_flat": td.tolist(),
        "td_surprise": delta.tolist(),
        "stable_value": (-span).tolist(),
        "entropy": entropy.tolist(),
        "confidence": confidence.tolist(),
        "latent_rare": neighbors.radius.tolist(),
        "untried": missing.tolist(),
        "combined": (missing * confidence * 0.1 / (0.1 + span)).tolist(),
    }
    scores["diverse_untried"] = (missing * diversity_weight(latent, previous)).tolist()
    scores["diverse_only"] = diversity_weight(latent, diverse_only).tolist()
    tie_order = [i for i, x in enumerate(scores["untried"]) if math.isfinite(x)]
    rng.shuffle(tie_order)
    for method, scores_i in scores.items():
        order = (
            tie_order if method in ("untried", "diverse_untried") else range(len(steps))
        )
        valid = [i for i in order if math.isfinite(scores_i[i])]
        if not valid:
            continue
        idx = max(valid, key=scores_i.__getitem__)
        if method == "diverse_untried":
            previous.append(latent[idx].clone())
        elif method == "diverse_only":
            if not diverse_only:
                idx = max(valid, key=scores["random"].__getitem__)
            diverse_only.append(latent[idx].clone())
        (episode, j), step = entries[idx]
        obs = step.obs
        yield (
            obs,
            {
                "method": method,
                "episode": episode,
                "step": j,
                "score": scores_i[idx],
                "phase": "insurance"
                if INSURE in obs.legal
                else "initial"
                if SURRENDER in obs.legal and not obs.insured
                else "other",
                "hands": "/".join("+".join(map(str, h)) for h in obs.hands),
                "active": obs.active,
                "dealer": obs.upcard,
                "insured": int(obs.insured),
                "mode": NAMES[dist.mode[idx]],
                "played": NAMES[step.action],
                "terminal": int(
                    j + 1 == len(batch[episode].rollout.steps)
                    and batch[episode].rollout.terminated
                ),
                "v": step.value,
                "target": targets[idx].item(),
                "entropy": entropy[idx].item(),
                "v_span": span[idx].item(),
                "radius": neighbors.radius[idx].item(),
                "support": neighbors.support[idx].item(),
                "counts": " ".join(
                    f"{NAMES[a]}={neighbors.taken[idx, a].item()}" for a in obs.legal
                ),
            },
        )


def probe(policy, obs, start, pilot, repeats):
    """Choose by a noisy pilot, estimate only on fresh draws. No chart supervision."""
    seeds = range(start, start + pilot)
    choice = max(obs.legal, key=lambda a: fmean(rollouts(policy, obs, seeds, a)))
    test = range(start + pilot, start + pilot + repeats)
    control = rollouts(policy, obs, test)
    treatment = rollouts(policy, obs, test, choice)
    gain = [t - c for t, c in zip(treatment, control, strict=True)]
    return {
        "probe": NAMES[choice],
        "gain": fmean(gain),
        "gain_se": stdev(gain) / math.sqrt(repeats),
    }


def annotate(policy, picks, seed, pilot, repeats):
    from .wager_codebook import initial_values

    torch.manual_seed(5000000 + seed)
    cache = {}
    for obs, row in picks:
        if obs not in cache:
            start = 100000000 + seed * 1000 + len(cache) * (pilot + repeats)
            cache[obs] = probe(policy, obs, start, pilot, repeats)
        best, regret = "", None
        if row["phase"] == "initial":
            ev = initial_values(*obs.hands[0], obs.upcard)
            action = max(ev, key=ev.get)
            best, regret = NAMES[action], ev[action] - ev[NAMES.index(row["mode"])]
        yield {**row, "optimal": best, "regret": regret, **cache[obs]}


@torch.no_grad()
def geometry(policy, seed):
    """Leave out the exact state. Compare nearest latent neighbor to a mask-matched random peer."""
    from .wager_codebook import cases

    states = [
        (obs, max(ev, key=ev.get)) for obs, ev in cases() if SURRENDER in obs.legal
    ]
    inputs = policy._inputs([s for s, _ in states])
    h = torch.nn.functional.normalize(policy.encode(inputs).double())
    distances = 1 - h @ h.T
    for i, (obs, best) in enumerate(states):
        peers = [
            j
            for j, (other, _) in enumerate(states)
            if j != i and obs.legal == other.legal
        ]
        nearest = min(peers, key=distances[i].tolist().__getitem__)
        other, label = states[nearest]
        yield {
            "seed": seed,
            "hand": "+".join(map(str, obs.hands[0])),
            "dealer": obs.upcard,
            "optimal": NAMES[best],
            "near_hand": "+".join(map(str, other.hands[0])),
            "near_dealer": other.upcard,
            "near_optimal": NAMES[label],
            "random_match": fmean(states[j][1] == best for j in peers),
        }


@torch.no_grad()
def run(args, seed):
    models = [load(args.root / f"plateau-{seed}", u) for u in range(700, 801, 25)]
    bank = reference(models, seed, args.reference)
    rng = Random(seed)
    picks, extra, control = [], [], []
    previous, diverse_only = [], []
    for b, batch in enumerate(batches(models[-1], seed + 1000000, args.rounds)):
        for obs, row in rank_batch(models, bank, batch, rng, previous, diverse_only):
            group = {"diverse_untried": extra, "diverse_only": control}.get(
                row["method"], picks
            )
            group.append((obs, {"seed": seed, "batch": b, **row}))
    # Probe the follow-up ablation last to preserve the original pilot RNG streams.
    picks.extend(extra)
    picks.extend(control)
    print(
        f"seed {seed}, {len(bank.features)} reference visits, {len(picks)} picks",
        flush=True,
    )
    yield from annotate(models[-1], picks, seed, args.pilot, args.repeats)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {
                    k: format(v, ".7g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/selector"))
    p.add_argument("--seeds", type=int, nargs="+", default=[12, 200012, 400012])
    p.add_argument("--reference", type=int, default=2048)
    p.add_argument("--rounds", type=int, default=20000)
    p.add_argument("--pilot", type=int, default=64)
    p.add_argument("--repeats", type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "picks.csv", (r for s in args.seeds for r in run(args, s)))
    write(
        args.output / "geometry.csv",
        (
            r
            for s in args.seeds
            for r in geometry(load(args.root / f"plateau-{s}", 800), s)
        ),
    )
