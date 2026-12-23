"""Compare legal submission sizes on fixed held-out leads, independently of wins."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_rank_eval import evaluation_paths
from vlm_rl.envs.dalmuti import JESTER, Action, Event, Observation


def held_out_leads(folder):
    leads = []
    with torch.serialization.safe_globals([Observation, Action, Event]):
        for arm in ("both", "none"):
            for i in range(1, 4):
                _, states = torch.load(
                    folder / f"probe-{arm}-{i}-test.pt", weights_only=True
                )
                leads.extend(
                    o for o in states if not o.table and o.choices[0].kind == "play"
                )
    return leads


def sizes(obs):
    length = torch.zeros(len(obs), max(len(o.choices) for o in obs), dtype=torch.long)
    pairs = []
    for i, o in enumerate(obs):
        for j, a in enumerate(o.choices):
            length[i, j] = len(a.cards)
        for (j, a), (k, b) in combinations(enumerate(o.choices), 2):
            if (
                a.cards[0] == b.cards[0]
                and len(a.cards) != len(b.cards)
                and a.cards.count(JESTER) == b.cards.count(JESTER)
            ):
                pairs.append((i, j, k) if len(a.cards) > len(b.cards) else (i, k, j))
    return length, torch.tensor(pairs, dtype=torch.long).reshape(-1, 3)


def entropy(x):
    return -(x * x.clamp_min(1e-30).log2()).sum(1)


@torch.inference_mode()
def measure(model, obs, length, pairs):
    logits = torch.full_like(length, -torch.inf, dtype=torch.float64)
    info = []
    for start in range(0, len(obs), 48):
        x = model._inputs(obs[start : start + 48])
        mem, mask, _, inv, h, _ = model.head_features(x)
        z = model.action_logits(x, model.actor[:-1](h), inv)
        logits[start : start + len(z), : z.size(1)] = z
        if model.learned_groups is not None:
            first = 1 + sum(x[1][:2])
            hand = slice(first, first + x[1][2])
            _, w = model.learned_groups.assign(mem[:, 0], mem[:, hand], mask[:, hand])
            n = (~mask[:, hand]).sum(1)
            # I(card;slot|hand), with the physical card uniformly sampled.
            info.extend(
                (entropy(w.sum(-1) / n[:, None]) - entropy(w).sum(-1) / n).tolist()
            )
    p = logits.softmax(-1)
    torch.testing.assert_close(p.sum(1), torch.ones(len(obs), dtype=p.dtype))
    out = {}
    if len(pairs):
        row, big, small = pairs.T
        cond = (logits[row, big] - logits[row, small]).sigmoid()
        out["pair_larger"] = cond.mean().item()
        out["pair_abs_dev"] = (cond - 0.5).abs().mean().item()
    for k in (2, 3, 4, 5):
        allowed = length >= k
        if allowed.any():
            out[f"p{k}"] = (p * allowed).sum(1)[allowed.any(1)].mean().item()
    if info:
        out["card_slot_mi_bits"] = sum(info) / len(info)
    return p, out


def compare(paths, obs, initial):
    length, pairs = sizes(obs)
    results = {
        "leads": len(obs),
        "pairs": len(pairs),
        "threshold_counts": [(length >= k).any(1).sum().item() for k in (2, 3, 4, 5)],
        "metrics": {},
    }
    for name, path in paths.items():
        p, r = measure(load(path), obs, length, pairs)
        if name == "base":
            baseline = p
        if initial:
            r["max_initial_error"] = (baseline - p).abs().max().item()
            if name.endswith("-matched") or name == "groups":
                torch.testing.assert_close(p, baseline, atol=1.0e-6, rtol=0)
        results["metrics"][name] = r
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--compare-orders", nargs=2, type=Path, required=True, metavar=("SUM", "GROUPS")
    )
    parser.add_argument("--scratch-update", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, paths = evaluation_paths(args)
    obs = held_out_leads(args.compare_orders[0] / "growth")
    result = compare(paths, obs, args.scratch_update == 0)
    dest = args.out / f"probe-{args.scratch_update}-{args.seed}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(dest)
    print(dest, result["threshold_counts"])


if __name__ == "__main__":
    main()
