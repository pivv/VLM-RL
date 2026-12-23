"""Post-training diagnostics only. Compare in-round triggers to persistent first-action errors."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev

import torch

from vlm_rl.envs.blackjack import INSURE, NAMES, SURRENDER, Blackjack
from vlm_rl.intervention import Trigger
from vlm_rl.rollout import collect_many

from .policy import WagerTransformer
from .wager_codebook import cases


def load(directory, update):
    data = torch.load(
        directory / f"update_{update}.pt", map_location="cpu", weights_only=True
    )
    if data.get("rules") != "standard":
        raise ValueError("expected standard blackjack")
    policy = WagerTransformer(causal=data["architecture"] == "causal")
    policy.load_state_dict(data["state"])
    return policy.eval()


@torch.no_grad()
def predictions(policy, states):
    logits, values = policy(policy._inputs([obs for obs, _ in states]))
    rows = {}
    for (obs, ev), prob, value in zip(
        states, logits.softmax(-1).tolist(), values.tolist(), strict=True
    ):
        best = max(ev, key=ev.get)
        choice = max(ev, key=prob.__getitem__)
        # First-action regret assuming optimal continuation, not policy return.
        regret = ev[best] - sum(prob[a] * q for a, q in ev.items())
        rows[key(obs)] = (NAMES[best], ev[best] - ev[choice] < 1e-10, regret, value)
    return rows


def key(obs):
    return (*sorted(obs.hands[0]), obs.upcard)


def persistent(history, minimum=0.05, tolerance=0.02):
    """Preliminary proxy. All five measurements have room to improve but little movement."""
    return min(history) >= minimum and max(history) - min(history) <= tolerance


def summarize(history):
    latest = history[-1]
    stalled = set()
    flat = set()
    wrong = set()
    if len(history) == 5:
        for state in latest:
            regrets = [h[state][2] for h in history]
            values = [h[state][3] for h in history]
            if persistent(regrets):
                stalled.add(state)
            if max(values) - min(values) <= 0.1:
                flat.add(state)
            if all(not h[state][1] for h in history):
                wrong.add(state)
    best = Counter(v[0] for v in latest.values())
    correct = Counter(v[0] for v in latest.values() if v[1])
    row = {
        "correct": sum(correct.values()),
        **{name: correct[name] for name in sorted(best)},
        "mean_regret": fmean(v[2] for v in latest.values()),
        "mean_critic": fmean(v[3] for v in latest.values()),
        "stalled_cells": len(stalled) if len(history) == 5 else None,
        "flat_critic_cells": len(flat) if len(history) == 5 else None,
        "both_cells": len(stalled & flat) if len(history) == 5 else None,
        "always_wrong_cells": len(wrong) if len(history) == 5 else None,
    }
    return row, stalled, flat


def detect(policy, seed, count, stalled, flat, latest):
    torch.manual_seed(seed)
    trigger = Trigger(
        0.5, 0.1, (1,), warmup_updates=0, eligible=lambda obs, k: len(obs.legal) > 1
    )
    counters = Counter()
    scores = []
    for offset in range(0, count, 512):
        batch = collect_many(
            Blackjack, policy, range(seed + offset, seed + min(offset + 512, count)), 96
        )
        fired_points = {(s.episode, s.b) for s in trigger.candidates(batch)}
        candidates = trigger.select(batch, update=0)
        counters["batches"] += 1
        for segment in candidates:
            counters["top"] += 1
            obs = batch[segment.episode].rollout.steps[segment.b].obs
            counters["top_insurance"] += int(INSURE in obs.legal)
            if SURRENDER in obs.legal and not obs.insured:
                counters["top_first"] += 1
                counters["top_stalled"] += int(key(obs) in stalled)
        for episode, original in enumerate(batch):
            assert original.rollout.terminated
            steps = original.rollout.steps
            scores.append(sum(s.reward for s in steps))
            for b, s in enumerate(steps):
                # The codebook is the first play after any peek, without insurance.
                if SURRENDER not in s.obs.legal or s.obs.insured:
                    continue
                k = key(s.obs)
                fired = (episode, b) in fired_points
                for group, member in (
                    ("all", True),
                    ("stalled", k in stalled),
                    ("flat", k in flat),
                    ("both", k in stalled and k in flat),
                    ("double_optimal", latest[k][0] == "double_down"),
                    ("split_optimal", latest[k][0] == "split"),
                ):
                    if member:
                        counters[group] += 1
                        counters[group + "_fired"] += int(fired)
                        counters[group + "_ended"] += int(b + 1 == len(steps))
    names = ["all", "stalled", "flat", "both", "double_optimal", "split_optimal"]
    cols = [g + suffix for g in names for suffix in ("", "_fired", "_ended")] + [
        "batches",
        "top",
        "top_insurance",
        "top_first",
        "top_stalled",
    ]
    return {
        "rounds": count,
        "mean_profit": fmean(scores),
        "se": stdev(scores) / len(scores) ** 0.5,
        "win_rate": sum(s > 0 for s in scores) / len(scores),
        **{k: counters[k] for k in cols},
    }


def analyze(directory, seed, end, count, output):
    states = [(obs, ev) for obs, ev in cases() if SURRENDER in obs.legal]
    history = []
    with output.open("w", newline="") as stream:
        for update in range(0, end + 1, 25):
            policy = load(directory, update)
            history.append(predictions(policy, states))
            row, stalled, flat = summarize(history[-5:])
            result = {"seed": seed, "update": update, **row}
            if update in (0, 100, 150, 250, 400, 600, end):
                metrics = detect(
                    policy, seed + 1000000, count, stalled, flat, history[-1]
                )
                if update == 0:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=list(result) + list(metrics),
                        lineterminator="\n",
                    )
                    writer.writeheader()
                result.update(metrics)
            writer.writerow(result)
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--end", type=int, default=800)
    parser.add_argument("--episodes", type=int, default=20000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    analyze(
        args.root / f"plateau-{args.seed}",
        args.seed,
        args.end,
        args.episodes,
        args.root / f"diagnosis-{args.seed}.csv",
    )
