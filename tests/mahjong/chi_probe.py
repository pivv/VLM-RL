"""Compare the same chi with and without alternative sequences, offline only."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from math import log
from pathlib import Path
from random import Random

import torch

from experiments.mahjong_mixed import load

from .test_riichi_kan import deal, discard_draw


def tables():
    rng = Random(1224)
    for n in range(64):
        start = (n % 3) * 9 + (n // 3) % 5
        required = [start + i for i in (0, 1, 3, 4)]
        remaining = [x for x in range(34) if not start <= x <= start + 4]
        south = sorted(required + rng.sample(remaining, 9))
        table = deal(rng.sample(list(range(34)), 13), [start + 2], south)
        discard_draw(table, 0)
        while table.choices[0].kind == "pass" and (
            table.turn != 1 or table.choices[1].kind != "chi"
        ):
            table.play(0)
        assert [c.kind for c in table.choices] == ["pass", "chi", "chi", "chi"]
        yield table


def offers():
    for table in tables():
        yield table.observation


@torch.inference_mode()
def web_choices():
    from play.mahjong.model import load_models

    models = load_models()
    choices = Counter()
    for table in tables():
        table.models = models
        index = table.suggest()
        if not index:
            choices["pass"] += 1
            continue
        tiles = table.choices[index].tiles
        claim = next(i for i, t in enumerate(tiles) if t not in table.observation.hand)
        choices[("low", "middle", "high")[claim]] += 1
    return choices


def alternatives(obs):
    skip, *calls = obs.choices
    yield obs
    yield replace(obs, choices=(skip, *reversed(calls)))
    for call in calls:
        yield replace(obs, choices=(skip, call))


@torch.inference_mode()
def probe(policy):
    inputs = [v for obs in offers() for v in alternatives(obs)]
    logits = policy(policy._inputs(inputs))[0].reshape(-1, 5, 4)
    delta = logits[:, :, 1:] - logits[:, :, :1]
    full, single = delta[:, 0], delta[:, 2:, 0]
    correction = log(full.size(1)) if policy.grouped_responses else 0.0
    raw = full + correction
    # Single logits are measured in separate forward rows. Recombine them
    # without any candidate interaction to isolate softmax's option count.
    return {
        "offers": len(full),
        "reordered_max_abs_error": (full - delta[:, 1].flip(-1)).abs().max().item(),
        "count_correction": correction,
        "mean_abs_logit_change": (raw - single).abs().mean().item(),
        "call_vs_pass_reversals": int(((raw > 0) != (single > 0)).sum()),
        "preferred_sequence_changes": int((full.argmax(-1) != single.argmax(-1)).sum()),
        "greedy_calls": int((full.amax(-1) > 0).sum()),
        "single_call_probability": single.sigmoid().mean().item(),
        "recombined_call_probability": (single.logsumexp(-1) - correction)
        .sigmoid()
        .mean()
        .item(),
        "joint_call_probability": full.logsumexp(-1).sigmoid().mean().item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--web", action="store_true")
    args = parser.parse_args()
    if not args.web and not args.checkpoints:
        parser.error("specify --web or at least one checkpoint")
    torch.set_num_threads(1)
    if args.web:
        print(json.dumps({"web": web_choices()}))
    for checkpoint in args.checkpoints:
        print(
            json.dumps(
                {"checkpoint": str(checkpoint), **probe(load(checkpoint).eval())}
            )
        )
