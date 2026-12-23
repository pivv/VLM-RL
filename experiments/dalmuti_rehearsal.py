"""Test whether anchoring the old action distribution limits interference from imitation."""

import argparse
import json
from dataclasses import replace
from math import isfinite
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_astra import fit
from experiments.dalmuti_goal_eval import evaluate, load, load_league, paired
from experiments.dalmuti_retention import measure
from vlm_rl.envs.dalmuti import PASS
from vlm_rl.rollout import Original


def forward_kl(target, logits):
    """Ignore padded actions with zero mass. The old distribution is fixed."""
    p = target.detach()
    logq = logits.log_softmax(-1).masked_fill(p == 0, 0)
    return (p * (p.clamp_min(1e-30).log() - logq)).sum(1).mean()


class Rehearsal:
    def __init__(self, reference, paths, weight, *, value_weight=0.0):
        if any(not isfinite(x) or x < 0 for x in (weight, value_weight)):
            raise ValueError("expected finite nonnegative rehearsal weights")
        self.reference = reference
        self.weight = weight
        self.value_weight = value_weight
        self.states = [s.obs for t in paths for s in t.steps if len(s.obs.choices) > 1]

    def __call__(self, model, epoch, j, batches):
        # Shuffle independently of the original PPO and imitation batch order.
        if len(self.states) < batches:
            raise ValueError("need at least one historical decision per batch")
        if j == 0:
            Random(1827 + epoch).shuffle(self.states)
        states = self.states[j::batches]
        # Both predictors share the same observation encoder configuration.
        inputs = model._inputs(states)
        with torch.no_grad():
            old_logits, old_values = self.reference(inputs)
            target = old_logits.softmax(-1)
        logits, values = model(inputs)
        result = self.weight * forward_kl(target, logits)
        if self.value_weight:
            result = (
                result
                + self.value_weight * (values - old_values.detach()).square().mean()
            )
        return result


def label_counts(branches):
    steps = [s for b in branches for s in b.guided if not b.error]
    optional = [s for s in steps if len(s.obs.choices) > 1 and s.obs.choices[0] == PASS]
    return {
        "moves": len(steps),
        "optional": len(optional),
        "passed": sum(s.action == 0 for s in optional),
    }


def compare(source, scores, parts):
    outcomes = {}
    for key in ("ppo", "goal", "rehearsal"):
        series = []
        for part in parts:
            values = scores[part]
            if key != "rehearsal":
                path = source / key / (part + ".json")
                values = json.loads(path.read_text())["outcomes"]
            if len(values) != len(scores[part]):
                raise ValueError("unpaired evaluation sizes")
            series.extend(values)
        outcomes[key] = {"outcomes": series}
    stats = {
        key: sum(v[1] for v in data["outcomes"]) / len(data["outcomes"])
        for key, data in outcomes.items()
    }
    for key in ("goal", "ppo"):
        stats["rehearsal_vs_" + key] = paired(outcomes["rehearsal"], outcomes[key])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("rollouts", type=Path)
    p.add_argument("source", type=Path, help="prior goal and PPO ablation directory")
    p.add_argument("opponents", type=Path)
    p.add_argument("--weight", type=float, default=2.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    def archive(path):
        # Only locally generated simulator data can be deserialized here.
        return torch.load(path, map_location="cpu", weights_only=False)

    def save(name, result):
        (args.out / name).write_text(json.dumps(result, indent=2))

    paths = archive(args.historical)
    half = len(paths) // 2
    ref = load(args.checkpoint)
    penalty = Rehearsal(ref, paths[:half], args.weight)
    originals = [Original(t.rollout, (), t.horizon) for t in archive(args.rollouts)]
    branches = [
        replace(b, controls=(), evaluations=(), training=())
        for b in archive(args.source / "branches.pt")
    ]
    save(
        "labels.json",
        {
            "all": label_counts(branches),
            "achieved": label_counts([b for b in branches if b.goal_achieved is True]),
        },
    )
    print(
        "rehearsal",
        half,
        len(penalty.states),
        "states",
        len(originals),
        "originals",
        sum(b.goal_achieved is True for b in branches),
        "goals",
        flush=True,
    )
    fit(
        args.checkpoint,
        originals,
        branches,
        "imitation",
        args.out,
        imitation_mode="goal",
        penalty=penalty,
    )
    model = load(args.out / "imitation.pt")
    pool = load_league(args.opponents)
    scores = {}
    for label, opponent, seed in [
        ("random", None, 2**49),
        ("pool", pool, 2**49),
        ("pool2", pool, 2**50),
    ]:
        result = evaluate(
            model,
            opponent,
            "policy",
            1000,
            batch=50 if opponent is None else 100,
            seed=seed,
        )
        save(label + ".json", result)
        print(label, result["summary"]["first"], flush=True)
        scores[label] = result["outcomes"]

    policies = {
        "ppo": load(args.source / "ppo/ppo.pt"),
        "goal": load(args.source / "goal/imitation.pt"),
        "rehearsal": model,
    }
    summary = {
        "weight": args.weight,
        "rehearsal_deals": half,
        "held_out": measure(paths[half:], ref, policies),
    }
    for group, parts in [("random", ["random"]), ("league", ["pool", "pool2"])]:
        stats = compare(args.source, scores, parts)
        summary[group] = stats
        print(group, stats, flush=True)
    save("summary.json", summary)


if __name__ == "__main__":
    main()
