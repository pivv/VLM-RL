"""Budget-matched one-move interventions on the original autonomous PPO deals."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch

from experiments.astra_options import Advisor
from experiments.dalmuti_astra_match import build
from experiments.dalmuti_audit import shortlist
from experiments.dalmuti_counterfactual import evaluate, load, predict, replay
from experiments.dalmuti_prompt import CONTEXT, name


def windows(roots, predictions, budget):
    # The actual shortlist reads only observations and normalized critic values.
    # Do not create training transitions or fabricate log probabilities here.
    episodes = defaultdict(list)
    for r, (_, v) in zip(roots, predictions, strict=True):
        if r.turn != len(episodes[r.deal]):
            raise ValueError("unordered replay")
        episodes[r.deal].append(SimpleNamespace(obs=r.obs, value=v))
    originals = [
        SimpleNamespace(rollout=SimpleNamespace(steps=episodes[i]))
        for i in range(max(episodes) + 1)
    ]
    return shortlist(originals, budget, 17, balance_windows=True)


def bundle_prob(obs, probs):
    ids = [
        i for i, a in enumerate(obs.choices) if a.kind == "play" and len(a.cards) >= 3
    ]
    if ids and len(ids) < len(obs.choices):
        return sum(probs[i] for i in ids)
    return None


def select(roots, predictions, budget):
    pairs, candidates = windows(roots, predictions, budget)
    groups = {
        "plateau": [(s.episode, s.b) for s, _ in pairs],
        "plateau_random": [(s.episode, s.b) for _, s in pairs],
    }
    # Exploratory comparison motivated by the previous full-match action frequencies.
    # The selector sees legal moves and PPO probabilities only.
    options = []
    turns = defaultdict(list)
    for r, (p, _) in zip(roots, predictions, strict=True):
        turns[r.deal].append(r.turn)
        mass = bundle_prob(r.obs, p)
        if mass is not None:
            options.append((mass, r.deal, r.turn))
    chosen = {}
    rng = Random(17)
    for _, i, j in sorted(options):
        if len(chosen) == len(pairs):
            break
        if i not in chosen and len(turns[i]) > 1:
            chosen[i] = j
    groups["bundle"] = list(chosen.items())
    groups["bundle_random"] = [
        (i, rng.choice([k for k in turns[i] if k != j])) for i, j in chosen.items()
    ]
    return groups, len({(s.episode, s.b) for s in candidates})


def proposal(root, history):
    view = CONTEXT.handoff(root.obs, history)
    view["own_moves"] = view.pop("guided_moves")
    return {"plan": {"previous_intent": None}, "state": view}


def run(args):
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    roots = replay(model, args.source, autonomous=True)
    preds = list(predict(model, [r.obs for r in roots]))
    groups, count = select(roots, preds, args.budget)
    lookup = {(r.deal, r.turn): (r, p) for r, p in zip(roots, preds, strict=True)}
    args.out.mkdir(exist_ok=True, parents=True)
    advisor = Advisor(args.out / "selector-api.jsonl", args.calls, build=build)
    advisor.cache.update(Advisor(args.source / "api.jsonl", 0, build=build).cache)
    answers = {}
    print("PPO states", len(roots), "candidate starts", count, groups, flush=True)
    for keys in groups.values():
        # One decision per deal in a request. Never expose later actions at a table.
        if len({i for i, _ in keys}) != len(keys):
            raise ValueError("duplicate deal in prompt batch")
        items = []
        for i, j in keys:
            past = [lookup[i, k][0] for k in range(j)]
            items.append(
                proposal(lookup[i, j][0], [name(r.obs.choices[r.action]) for r in past])
            )
        answers.update(zip(keys, advisor.get("play", items, 9), strict=True))
    rows = []
    for key, answer in answers.items():
        root, pred = lookup[key]
        i = [name(a) for a in root.obs.choices].index(answer["action"])
        row = evaluate(model, replace(root, action=i), pred, args.draws, offset=2**14)
        row.update(
            groups=[k for k, keys in groups.items() if key in keys],
            original=name(root.obs.choices[root.action]),
            intent=answer["intent"],
            bundle_probability=bundle_prob(root.obs, pred[0]),
        )
        rows.append(row)
        print(len(rows), key, row["astra"], row["mode"], flush=True)
    result = {
        "states": len(roots),
        "candidate_starts": count,
        "groups": groups,
        "rows": rows,
    }
    (args.out / "selector.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--calls", type=int, default=0)
    p.add_argument("--budget", type=int, default=9)
    p.add_argument("--draws", type=int, default=32)
    args = p.parse_args()
    if args.calls < 0 or args.budget < 1 or not 1 <= args.draws <= 2**14:
        p.error("invalid budget or draw count")
    run(args)
