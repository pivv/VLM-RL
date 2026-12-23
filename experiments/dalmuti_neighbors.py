"""Diagnose what a frozen PPO representation retains and what its neighbors actually share."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_counterfactual import load, replay
from experiments.dalmuti_opportunity_features import (
    distances,
    latent,
    nearest_by_deal,
    replay_bank,
)
from vlm_rl.envs.dalmuti import JESTER


def lead(o):
    return not o.table and o.choices[0].kind == "play"


def probe(bank, queries, ref, obs):
    # Linear diagnostics fitted on old PPO observations only. No policy updates.
    def labels(rows):
        return torch.tensor(
            [[o.hand.count(12), JESTER in o.hand] for o in rows], dtype=torch.float64
        )

    scale = bank.std(0).clamp_min(0.01)
    x = ((bank - bank.mean(0)) / scale).double()
    y = labels(ref)
    weight = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1]), x.T @ (y - y.mean(0)))
    pred = ((queries - bank.mean(0)) / scale).double() @ weight + y.mean(0)
    truth = labels(obs)
    joker = truth[:, 1] == 1
    has = pred[:, 1] >= 0.5
    return {
        "count_mae": (truth[:, 0] - pred[:, 0]).abs().mean().item(),
        "count_exact_rounded": (truth[:, 0] == pred[:, 0].round())
        .double()
        .mean()
        .item(),
        "joker_cases": int(joker.sum()),
        "joker_tp": int((joker & has).sum()),
        "joker_fp": int((~joker & has).sum()),
    }


def neighborhood(reference, obs, groups):
    pairs = [
        (o, reference[i])
        for o, indices in zip(obs, groups, strict=True)
        for i in indices
    ]
    return {
        "leads": len(obs),
        "joker_leads": sum(JESTER in o.hand for o in obs),
        "lead_match": fmean(lead(r) for _, r in pairs),
        "joker_recall": fmean(JESTER in r.hand for o, r in pairs if JESTER in o.hand),
        "count_mae": fmean(abs(o.hand.count(12) - r.hand.count(12)) for o, r in pairs),
        "at_least_four_recall": fmean(
            r.hand.count(12) >= 4 for o, r in pairs if o.hand.count(12) >= 4
        ),
        "jaccard": fmean(
            len(set(o.choices) & set(r.choices)) / len(set(o.choices) | set(r.choices))
            for o, r in pairs
        ),
    }


def run(args):
    model = load(args.checkpoint)
    ids, steps = replay_bank(args.historical, args.original)
    ref = [r.obs for r in steps]
    target = next(
        r.obs for r in replay(model, args.source) if (r.deal, r.turn) == (34, 3)
    )
    obs = [r.obs for r in replay(model, args.source, autonomous=True)]
    lead_ids = [i for i, o in enumerate(obs) if lead(o)]
    bank = latent(model, ref)
    queries = latent(model, [*obs, target])
    dz, da = [distances(b, q) for b, q in zip(bank, queries, strict=True)]
    allowed = torch.tensor([lead(r) for r in ref])
    results = {
        "queries": len(obs),
        "reference": len(ref),
        "deals": len(set(ids)),
        "readout": probe(bank[0], queries[0][:-1], ref, obs),
        "reference_counts": {},
        "neighbors": {},
    }
    for title, method in {
        "five_twelves_in_hand": lambda o: o.hand.count(12) >= 5,
        "five_twelves_legal": lambda o: any(a.cards == (12,) * 5 for a in o.choices),
        "four_plus_joker_in_hand": lambda o: o.hand.count(12) >= 4 and JESTER in o.hand,
        "four_plus_joker_legal": lambda o: any(
            a.cards == (12,) * 4 + (JESTER,) for a in o.choices
        ),
    }.items():
        found = [i for i, o in enumerate(ref) if method(o)]
        results["reference_counts"][title] = [len(found), len({ids[i] for i in found})]
    # A controlled comparison on the same lead-only pool. One random lead per deal.
    rng = torch.Generator().manual_seed(8246)
    variants = {
        "state": dz,
        "actions": da,
        "both": (dz.square() + da.square()).sqrt(),
        "random_leads": torch.rand(dz.shape, generator=rng),
        "state_leads": dz,
        "actions_leads": da,
    }
    for key, d in variants.items():
        if key.endswith("_leads"):
            d = d.masked_fill(~allowed[None], torch.inf)
        groups = [nearest_by_deal(d[i], ids)[:8] for i in lead_ids]
        top = nearest_by_deal(d[-1], ids)[:8]
        stats = neighborhood(ref, [obs[i] for i in lead_ids], groups)
        stats["example"] = [ref[i].hand for i in top]
        results["neighbors"][key] = stats
    print(json.dumps(results, ensure_ascii=False))
    (args.out / "neighbors.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out", "historical", "original"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
