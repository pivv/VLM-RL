"""Offline diagnostics on frozen checkpoints. The optimal table is used only here."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean, stdev

import torch

from vlm_rl.envs.blackjack import DOUBLE, NAMES, SPLIT, SURRENDER, Blackjack
from vlm_rl.intervention import Trigger
from vlm_rl.rollout import collect_many

from .blackjack_plateau import key, load
from .wager_codebook import cases


@torch.no_grad()
def rollouts(policy, obs, seeds, action=None, *, with_steps=False):
    """Sample from a playable public decision. Only the first action can be forced."""
    if len(obs.legal) < 2:
        raise ValueError("expected a playable decision")
    envs = [Blackjack() for _ in seeds]
    for env, seed in zip(envs, seeds, strict=True):
        # No known dealer natural at a playable decision, including before insurance. restore(seed=...)
        # samples new future draws, so the saved RNG field is unused.
        env.restore((obs, False, None), seed=seed)
        if env.observation() != obs:
            raise ValueError("public observation does not match restored state")
    rewards = [None] * len(seeds)
    active = list(range(len(seeds)))
    steps = 0
    for step in range(96):
        steps += len(active)
        if step == 0 and action is not None:
            actions = [action] * len(active)
        else:
            actions = [
                a
                for a, _, _ in policy.act_batch([envs[i].observation() for i in active])
            ]
        remaining = []
        for i, a in zip(active, actions, strict=True):
            result = envs[i].step(a)
            if result.terminated:
                rewards[i] = result.reward
            else:
                assert result.reward == 0 and not result.truncated
                remaining.append(i)
        if not remaining:
            return (rewards, steps) if with_steps else rewards
        active = remaining
    raise RuntimeError("blackjack round exceeded horizon")


@torch.no_grad()
def inspect(policy, states):
    logits, values = policy(policy._inputs([obs for obs, _ in states]))
    dist = torch.distributions.Categorical(logits=logits)
    rows = []
    for (obs, ev), p, h, v in zip(
        states,
        dist.probs.tolist(),
        dist.entropy().tolist(),
        values.tolist(),
        strict=True,
    ):
        best = max(ev, key=ev.get)
        mode = max(ev, key=p.__getitem__)
        rows.append(
            {
                "a": obs.hands[0][0],
                "b": obs.hands[0][1],
                "dealer": obs.upcard,
                "optimal": NAMES[best],
                "mode": NAMES[mode],
                "split_legal": int(SPLIT in ev),
                "p_best": p[best],
                "p_mode": p[mode],
                "p_double": p[DOUBLE],
                "p_split": p[SPLIT],
                "entropy": h,
                "relative_entropy": h / math.log(len(ev)),
                "value": v,
                "optimal_ev": ev[best],
            }
        )
    return rows


def summarize(rows):
    for action, field in [("double_down", "p_double"), ("split", "p_split")]:
        legal = [r for r in rows if action == "double_down" or r["split_legal"]]
        for optimal in [True, False]:
            group = [r for r in legal if (r["optimal"] == action) == optimal]
            if not group:
                continue
            yield {
                "action": action,
                "optimal": int(optimal),
                "cells": len(group),
                "modal_action_count": sum(r["mode"] == action for r in group),
                "p_action": fmean(r[field] for r in group),
                **{
                    col: fmean(r[col] for r in group)
                    for col in (
                        "entropy",
                        "relative_entropy",
                        "value",
                        "p_mode",
                        "optimal_ev",
                    )
                },
            }


def evaluate_branches(policy, states, rows, seed, repeats):
    """Paired environment seeds within a cell. Each arm samples the policy afresh."""
    torch.manual_seed(seed)
    for i, ((obs, ev), row) in enumerate(zip(states, rows, strict=True)):
        action = max(ev, key=ev.get)
        if action not in (DOUBLE, SPLIT):
            continue
        start = 10000000 + seed + i * repeats
        seeds = range(start, start + repeats)
        control = rollouts(policy, obs, seeds)
        forced = rollouts(policy, obs, seeds, action)
        gain = [f - c for f, c in zip(forced, control, strict=True)]
        yield {
            **row,
            "repeats": repeats,
            "control": fmean(control),
            "forced": fmean(forced),
            "gain": fmean(gain),
            "gain_se": stdev(gain) / math.sqrt(repeats),
        }


@torch.no_grad()
def audit_selection(policy, states, rows, seed, count):
    """Replay held-out policy decisions, including insurance and continuation competition for Top-1."""
    torch.manual_seed(seed + 1000000)
    lookup = {key(obs): row for (obs, _), row in zip(states, rows, strict=True)}
    trigger = Trigger(
        0.5, 0.1, (1,), warmup_updates=0, eligible=lambda obs, k: len(obs.legal) > 1
    )
    visits = []
    for offset in range(0, count, 512):
        start = seed + 1000000 + offset
        batch = collect_many(
            Blackjack, policy, range(start, start + min(512, count - offset)), 96
        )
        points = {(s.episode, s.b) for s in trigger.candidates(batch)}
        selected = {(s.episode, s.b) for s in trigger.select(batch, update=0)}
        steps = [
            ((i, b), s)
            for i, o in enumerate(batch)
            for b, s in enumerate(o.rollout.steps)
            if len(s.obs.legal) > 1
        ]
        if not steps:
            continue
        _, _, entropy = policy.evaluate(
            [s.obs for _, s in steps], [s.action for _, s in steps]
        )
        top_entropy = steps[entropy.argmax().item()][0]
        for idx, s in steps:
            if SURRENDER not in s.obs.legal or s.obs.insured:
                continue
            row = lookup[key(s.obs)]
            visits.append(
                {
                    **row,
                    "played": NAMES[s.action],
                    "candidate": int(idx in points),
                    "selected": int(idx in selected),
                    "entropy_top": int(idx == top_entropy),
                }
            )
    for action in ("double_down", "split"):
        legal = [r for r in visits if action == "double_down" or r["split_legal"]]
        for condition in ("legal", "optimal", "played"):
            group = (
                legal
                if condition == "legal"
                else [r for r in legal if r[condition] == action]
            )
            yield {
                "action": action,
                "condition": condition,
                "visits": len(group),
                **{
                    field: sum(r[field] for r in group)
                    for field in ("candidate", "selected", "entropy_top")
                },
                "played": sum(r["played"] == action for r in group),
                "optimal": sum(r["optimal"] == action for r in group),
                **{
                    field: fmean(r[field] for r in group) if group else None
                    for field in ("entropy", "relative_entropy", "value")
                },
            }


def save(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 200012, 400012])
    parser.add_argument(
        "--updates",
        type=int,
        nargs="+",
        default=[0, 2, *range(25, 801, 25)],
    )
    parser.add_argument("--repeats", type=int, default=128)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two rollouts are needed per arm")
    torch.set_num_threads(1)
    states = [(obs, ev) for obs, ev in cases() if SURRENDER in ev]
    curve, branches, visits = [], [], []
    for seed in args.seeds:
        for update in args.updates:
            policy = load(args.root / f"plateau-{seed}", update)
            rows = inspect(policy, states)
            meta = {"seed": seed, "update": update}
            curve.extend({**meta, **item} for item in summarize(rows))
            if update == args.updates[-1]:
                visits.extend(
                    {**meta, **item}
                    for item in audit_selection(policy, states, rows, seed, 20000)
                )
                branches.extend(
                    {**meta, **item}
                    for item in evaluate_branches(
                        policy, states, rows, seed, args.repeats
                    )
                )
    save(args.root / "wager_curve.csv", curve)
    save(args.root / "wager_visits.csv", visits)
    save(args.root / "wager_branches.csv", branches)


if __name__ == "__main__":
    main()
