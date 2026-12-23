"""Separate use of Actor memory from the submission queries and legal mask."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.dalmuti_dual import features
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_token_probe import ARCHIVE
from scripts.dalmuti_gate_eval import save, wait_for


def matched_indices(obs):
    """Cycle between distinct public inputs holding hand and legal actions fixed."""
    groups = defaultdict(dict)
    for i, o in enumerate(obs):
        board, players, hand = features(o)
        key = tuple(board), tuple(map(tuple, players)), tuple(map(tuple, hand))
        groups[o.hand, o.choices].setdefault(key, i)
    pairs = []
    for group in groups.values():
        ids = list(group.values())
        if len(ids) > 1:
            pairs.extend(zip(ids, ids[1:] + ids[:1], strict=True))
    return pairs


def difference(a, b):
    tv = 0.5 * (a - b).abs().sum(-1)
    return {
        "decisions": len(tv),
        "changed": int((a.argmax(-1) != b.argmax(-1)).sum()),
        "mean_tv": float(tv.mean()),
        "max_tv": float(tv.max()),
    }


def probabilities(model, obs):
    x = model._inputs(obs)
    _, pad, state, gate, candidates = model._routes(x)
    # The donor supplies its strategy distribution, final A tokens and their
    # padding. The receiver keeps its full set of proposals and legal pairs.
    normal, swapped = [], []
    for g in candidates[:, 1:].unbind(1):
        actor = model.actor_output(state, pad, g[:, None])
        donor = (
            tuple(t.roll(1, 0) for t in actor)
            if isinstance(actor, tuple)
            else actor.roll(1, 0)
        )
        normal.append(model.action_scores(actor, x).softmax(-1))
        swapped.append(model.action_scores(donor, x).softmax(-1))
    weight = gate.probs[:, 1:, None]
    p = torch.stack(normal, 1)
    best = p[torch.arange(len(obs)), weight.squeeze(-1).argmax(-1)]
    changes = (p.argmax(-1) != best.argmax(-1)[:, None]).any(-1)
    max_tv = 0.5 * (p - best[:, None]).abs().sum(-1).amax(-1)
    return (
        (p * weight).sum(1),
        (torch.stack(swapped, 1) * weight.roll(1, 0)).sum(1),
        changes,
        max_tv,
    )


@torch.inference_mode()
def probe(model, obs):
    if model.towers.gate.ready:
        raise ValueError("expected an autonomous checkpoint")
    obs = list(obs)
    Random(391).shuffle(obs)
    original, swapped, changed, tv = [], [], [], []
    for start in range(0, len(obs), 64):
        batch = obs[start : start + 64]
        a, b, c, d = probabilities(model, batch)
        original.extend(a.unbind(0))
        swapped.extend(b.unbind(0))
        changed.append(c)
        tv.append(d)
    a, b = [pad_sequence(rows, batch_first=True) for rows in (original, swapped)]
    result = {
        "swap": difference(a, b),
        "slots": {
            "decisions": len(obs),
            "changed": int(torch.cat(changed).sum()),
            "mean_max_tv": float(torch.cat(tv).mean()),
        },
    }
    matched = matched_indices(obs)
    if matched:
        i, j = zip(*matched, strict=True)
        result["same_hand_choices"] = difference(a[list(i)], a[list(j)])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-decoder"))
    p.add_argument("--baseline", type=Path, default=Path("runs/dalmuti-sampling"))
    p.add_argument("--steps", type=int, nargs="+", default=(20, 80, 160, 320, 480, 600))
    p.add_argument("--replica", type=int, choices=(1, 2, 3), required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    obs = held_out(ARCHIVE)
    for step in args.steps:
        dest = args.root / f"memory-{args.replica}-{step:08d}.json"
        if dest.exists():
            continue
        results = {}
        for name, folder in (("decoder", args.root), ("sample", args.baseline)):
            model = load(
                wait_for(folder / f"{name}-{args.replica}/update-{step:08d}.pt")
            )
            results[name] = {k: probe(model, v) for k, v in obs.items()}
        save(dest, results)
        print(dest, results, flush=True)


if __name__ == "__main__":
    main()
