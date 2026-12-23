"""Public replay features at every decision, before looking up Astra's response."""

import argparse
import json
from pathlib import Path

import torch

from experiments.dalmuti_counterfactual import load, replay
from experiments.dalmuti_prompt import name
from experiments.dalmuti_review_train import archive
from experiments.dalmuti_world import encode


@torch.inference_mode()
def latent(model, obs):
    # The existing world-model encoder returns public state tokens and an action
    # query. The query is discarded. No selected action enters either representation.
    z, _ = encode(model, [(o, 0) for o in obs])
    action_sets = []
    for i in range(0, len(obs), 64):
        _, _, queries, pad = model._memory(model._inputs(obs[i : i + 64]))
        valid = (~pad).unsqueeze(-1)
        n = valid.sum(1)
        mean = (queries * valid).sum(1) / n
        var = (((queries - mean[:, None]) ** 2) * valid).sum(1) / n
        action_sets.append(torch.cat([mean, var.sqrt()], 1))
    return z, torch.cat(action_sets)


def distances(bank, query):
    scale = bank.std(0).clamp_min(0.01)
    return torch.cdist(query / scale, bank / scale) / bank.shape[1] ** 0.5


def nearest_by_deal(dist, ids):
    # Avoid letting a single long or repetitive deal fill a neighborhood.
    chosen = {}
    for i in dist.argsort().tolist():
        chosen.setdefault(ids[i], i)
        if len(chosen) == 64:
            break
    return list(chosen.values())


def historical(roots, reference, ids, bank, model):
    obs = [r.obs for r in roots]
    z, sets = latent(model, obs)
    dz = distances(bank[0], z)
    ds = distances(bank[1], sets)
    result = []
    for j, r in enumerate(roots):
        near = nearest_by_deal(dz[j], ids)
        support = []
        for action in obs[j].choices:
            offered = [reference[i] for i in near if action in reference[i].obs.choices]
            used = sum(s.obs.choices[s.action] == action for s in offered)
            support.append([len(offered), used])
        result.append(
            {
                "deal": r.deal,
                "turn": r.turn,
                "choices": [name(a) for a in obs[j].choices],
                "state_radius": dz[j, near[:8]].mean().item(),
                "set_radius": ds[j, nearest_by_deal(ds[j], ids)[:8]].mean().item(),
                "opportunities_and_taken": support,
                "immediate_finish": any(
                    a.kind == "play" and a.cards == obs[j].hand for a in obs[j].choices
                ),
            }
        )
    return result


def replay_bank(historical_path, original_path):
    paths = archive(historical_path) + [o.rollout for o in archive(original_path)]
    return zip(
        *[
            (i, s)
            for i, path in enumerate(paths)
            for s in path.steps
            if len(s.obs.order) == 6 and len(s.obs.choices) > 1
        ],
        strict=True,
    )


def run(args):
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    ids, reference = replay_bank(args.historical, args.original)
    bank = latent(model, [r.obs for r in reference])
    result = {"replay_deals": len(set(ids)), "replay_states": len(reference)}
    for group in ("ppo", "astra"):
        roots = replay(model, args.source, autonomous=group == "ppo")
        result[group] = historical(roots, reference, ids, bank, model)
        print(group, len(roots), result["replay_deals"], len(reference), flush=True)
    (args.out / "opportunity-features.json").write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out", "historical", "original"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
