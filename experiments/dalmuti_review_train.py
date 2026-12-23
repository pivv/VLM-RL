"""Small, replay-anchored PPO ablation using only offline, scored Astra plans."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_astra import fit
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_prompt import name
from experiments.dalmuti_rehearsal import Rehearsal
from vlm_rl.intervention import Branch, Segment
from vlm_rl.rollout import Original
from vlm_rl.training import guided_log_prob

ARMS = ("retention", "initial", "reviewed", "unprotected")
# Fixed pilot coefficients, in normalized placement units for imitation.
KL_WEIGHT = 4.0
VALUE_WEIGHT = 0.25
IMITATION_WEIGHT = 0.2


@dataclass(frozen=True)
class Demonstration:
    case: int
    repeat: int
    kind: str
    steps: tuple
    weight: float


def select(data, *, reviewed):
    """One mass per deal, then equal mass per realized intervention.

    Only the added moves receive the incremental advantage of an extension.
    A better replacement competes with the original and never follows it.
    """
    counts = Counter(row["case"] for row in data)
    demos = []
    for row in data:
        case = row["case"]
        mass = 1 / (len(counts) * counts[case])
        control = row["control"]
        handoff = row["handoff"]
        mode = row["mode"]
        edits = row["alternatives"] if reviewed else []
        scores = [control, handoff, *(e["score"] for e in edits)]
        if any(not isfinite(v) or not 0 <= v <= 1 for v in scores):
            raise ValueError("expected normalized placement scores")
        replacement = False
        if edits and mode in ("extend", "revise"):
            floor = max(control, handoff)
            candidate = fmean(e["score"] for e in edits)
            if candidate > floor:
                # A revised strategy starts at the root. For an extension
                # credit only its gain beyond the better existing option.
                weight = candidate - (floor if mode == "extend" else control)
                for edit in edits:
                    if edit["achieved"] is True and edit["score"] > floor:
                        replacement = mode == "revise"
                        demos.append(
                            Demonstration(
                                case,
                                row["repeat"],
                                mode,
                                edit["moves"],
                                weight * mass / len(edits),
                            )
                        )
        if not replacement and row["achieved"] is True and handoff > control:
            demos.append(
                Demonstration(
                    case,
                    row["repeat"],
                    "initial",
                    row["moves"],
                    (handoff - control) * mass,
                )
            )
    return demos


class ReviewLoss:
    """Use PPO on fresh originals only. No old actions, returns or ratios enter PPO."""

    def __init__(self, reference, paths, demos, *, protect):
        self.rehearsal = (
            Rehearsal(reference, paths, KL_WEIGHT, value_weight=VALUE_WEIGHT)
            if protect
            else None
        )
        self.steps = [s for d in demos for s in d.steps]
        self.weights = [d.weight / len(d.steps) for d in demos for _ in d.steps]

    def __call__(self, model, epoch, j, batches):
        loss = self.rehearsal(model, epoch, j, batches) if self.rehearsal else 0.0
        if self.steps:
            # This small set fits each batch. Fixed total weight, independent of
            # the number of validation suffixes or the length of any plan.
            logp = guided_log_prob(
                model, [s.obs for s in self.steps], [s.action for s in self.steps]
            )
            loss = loss - IMITATION_WEIGHT * (logp @ logp.new_tensor(self.weights))
        return loss


def archive(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def train(args):
    torch.set_num_threads(1)
    dst = args.out / args.arm
    dst.mkdir(parents=True, exist_ok=True)
    # Empty slots reproduce the shuffle sequence of the archived PPO control.
    # They have no observations, transitions or gradients.
    placeholders = [Branch(Segment(i, 0, 1, 0.0), (), (), (), ()) for i in range(100)]
    fresh = [Original(t.rollout, (), t.horizon) for t in archive(args.rollouts)]
    if args.arm == "ppo":
        fit(args.checkpoint, fresh, placeholders, "ppo", dst)
        return
    ref = load(args.checkpoint).requires_grad_(False)
    paths = archive(args.historical)
    prior = paths[: len(paths) // 2]
    protect = args.arm != "unprotected"
    demos = (
        []
        if args.arm == "retention"
        else select(archive(args.out / "training.pt"), reviewed=args.arm != "initial")
    )
    penalty = ReviewLoss(ref, prior, demos, protect=protect)
    recipe = {
        "arm": args.arm,
        "ppo_deals": len(fresh),
        "past_deals": len(prior) if protect else 0,
        "kl": KL_WEIGHT if protect else 0.0,
        "value": VALUE_WEIGHT if protect else 0.0,
        "beta": IMITATION_WEIGHT if demos else 0.0,
        "demos": [
            {
                "case": d.case,
                "repeat": d.repeat,
                "kind": d.kind,
                "weight": d.weight,
                "actions": [name(s.obs.choices[s.action]) for s in d.steps],
            }
            for d in demos
        ],
    }
    (dst / "recipe.json").write_text(json.dumps(recipe, indent=2))
    print(
        "training", args.arm, len(fresh), len(demos), sum(penalty.weights), flush=True
    )
    fit(args.checkpoint, fresh, placeholders, "ppo", dst, penalty=penalty)
    state = torch.load(dst / "ppo.pt", map_location="cpu", weights_only=True)
    state.update(arm=args.arm, review_training=recipe)
    torch.save(state, dst / "model.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("rollouts", type=Path)
    p.add_argument("arm", choices=("ppo", *ARMS))
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
