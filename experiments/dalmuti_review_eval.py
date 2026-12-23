"""Paired autonomous games for the reviewed-segment ablation."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import (
    Sampler,
    load,
    load_league,
    paired,
    probabilities,
)
from experiments.dalmuti_match import matches, stats
from experiments.dalmuti_prompt import name
from experiments.dalmuti_retention import measure
from experiments.dalmuti_review_train import ARMS, archive


class SharedOpponent:
    """Compute one distribution per identical public observation in this batch only."""

    def __init__(self, model):
        self.model = model

    def _inputs(self, observations):
        index = {}
        ids = [index.setdefault(obs, len(index)) for obs in observations]
        return self.model._inputs(list(index)), ids

    def __call__(self, inputs):
        batch, ids = inputs
        logits, values = self.model(batch)
        return logits[ids], values[ids]


@torch.inference_mode()
def play(models, opponents, seed, count, batch):
    """Preserve each table's random streams while sharing opponent inference."""
    schedule = [(seed + j, 4 + j % 5, (j // 5) % (4 + j % 5)) for j in range(count)]
    return play_deals(models, opponents, schedule, batch)


@torch.inference_mode()
def play_deals(models, opponents, schedule, batch, *, on_moves=None):
    """Replay explicit (seed, players, initial position) tuples for each policy."""
    results = {arm: [] for arm in models}
    for start in range(0, len(schedule), batch):
        deals = schedule[start : start + batch]
        size = len(deals)
        samplers = [
            Sampler(m, "policy", [d[0] for d in deals]) for m in models.values()
        ]

        def decide(indices, states, size=size, samplers=samplers):
            # matches preserves initial table order as completed tables drop out.
            actions = []
            for k, group in groupby(
                zip(indices, states, strict=True), key=lambda pair: pair[0] // size
            ):
                local, obs = zip(*group, strict=True)
                moves = samplers[k]([i % size for i in local], obs)
                if on_moves is not None:
                    on_moves(tuple(models)[k], obs, moves)
                actions.extend(moves)
            return actions

        tables = matches(None, opponents, deals * len(samplers), 1, decide=decide)
        for k, arm in enumerate(models):
            results[arm].extend(tables[k * size : (k + 1) * size])
        print("played", start + size, flush=True)
    return {
        arm: {
            "summary": stats(ts),
            "outcomes": [
                [
                    (t.game.players - t.places[1]) / (t.game.players - 1),
                    float(t.places[1] == 1),
                ]
                for t in ts
            ],
        }
        for arm, ts in results.items()
    }


def summarize(parts):
    dataset = {
        label: {"outcomes": [o for part in parts for o in part[label]["outcomes"]]}
        for label in parts[0]
    }
    means = {
        label: torch.tensor(row["outcomes"], dtype=torch.float64).mean(0).tolist()
        for label, row in dataset.items()
    }
    return {
        "games": len(dataset["ppo"]["outcomes"]),
        "score_and_first": means,
        "reviewed_minus": {
            k: paired(dataset["reviewed"], row)
            for k, row in dataset.items()
            if k != "reviewed"
        },
    }


@torch.inference_mode()
def audit(out, models, checkpoint, historical):
    """Keep demonstration probabilities separate from out-of-sample behavior."""
    ref = load(checkpoint)
    policies = {"before": ref, **models}
    paths = archive(historical)
    states = {}
    for row in archive(out / "training.pt"):
        segments = [("initial", row["moves"])] + [
            (row["mode"], a["moves"]) for a in row["alternatives"]
        ]
        for kind, seq in segments:
            for j, s in enumerate(seq):
                states[row["case"], kind, j, s.obs, s.action] = s.obs
    obs = list(states.values())
    prob = {arm: probabilities(m, obs) for arm, m in policies.items()}
    probes = [
        {
            "case": case,
            "kind": kind,
            "index": j,
            "action": name(o.choices[a]),
            "probabilities": {arm: probs[i, a].item() for arm, probs in prob.items()},
        }
        for i, (case, kind, j, o, a) in enumerate(states)
    ]
    (out / "probes.json").write_text(json.dumps(probes, indent=2))
    report = measure(paths[len(paths) // 2 :], ref, policies, track_values=True)
    (out / "historical.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opponents", type=Path)
    p.add_argument("part", choices=("pool", "pool2", "random", "summary", "audit"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--historical", type=Path)
    p.add_argument("--count", type=int, default=1000)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.part == "summary":
        parts = {
            part: json.loads((args.out / f"{part}.json").read_text())
            for part in ("pool", "pool2", "random")
        }
        report = {
            "league": summarize([parts["pool"], parts["pool2"]]),
            "random": summarize([parts["random"]]),
        }
        (args.out / "summary.json").write_text(json.dumps(report, indent=2))
        print(report)
        raise SystemExit
    if args.count < 1:
        p.error("expected a positive match count")
    models = {
        "ppo": load(args.out / "ppo/ppo.pt"),
        **{arm: load(args.out / arm / "model.pt") for arm in ARMS},
    }
    if args.part == "audit":
        if not args.reference or not args.historical:
            p.error("audit requires --reference and --historical")
        audit(args.out, models, args.reference, args.historical)
        raise SystemExit
    opponents = None
    if args.part != "random":
        opponents = load_league(args.opponents)
        opponents.models = {k: SharedOpponent(m) for k, m in opponents.models.items()}
    result = play(
        models,
        opponents,
        2**50 if args.part == "pool2" else 2**49,
        args.count,
        100 if opponents else 50,
    )
    (args.out / (args.part + ".json")).write_text(json.dumps(result))
    print(summarize([result]), flush=True)
