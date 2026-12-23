"""Score every physically available submission before filtering by the table."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

import torch

from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_submission import reply_candidates
from experiments.dalmuti_token_probe import ARCHIVE


@torch.inference_mode()
def inspect_replies(model, observations):
    """No PASS in this diagnostic. Keep the actual table and all state tokens fixed."""
    counts = defaultdict(list)
    for i in range(0, len(observations), 64):
        obs = observations[i : i + 64]
        full = [reply_candidates(o) for o in obs]
        logits, _ = model(model._inputs(full))
        for o, candidate, scores in zip(obs, full, logits.tolist(), strict=True):
            actions = candidate.choices
            same = [a for a in actions if len(a.cards) == len(o.table)]
            if not same or len(o.choices) < 2:
                raise ValueError("expected at least one legal non-pass response")
            best = actions[max(range(len(actions)), key=scores.__getitem__)]
            counts["legal"].append(best in o.choices)
            counts["uniform_legal"].append((len(o.choices) - 1) / len(actions))
            if len(same) < len(actions):
                counts["size"].append(len(best.cards) == len(o.table))
                counts["uniform_size"].append(len(same) / len(actions))
            if len(same) > len(o.choices) - 1:
                top = max(
                    (j for j, a in enumerate(actions) if a in same),
                    key=scores.__getitem__,
                )
                counts["rank_given_size"].append(actions[top] in o.choices)
                counts["uniform_rank_given_size"].append(
                    (len(o.choices) - 1) / len(same)
                )
    return {
        k: {"sum": sum(v), "n": len(v), "rate": sum(v) / len(v)}
        for k, v in counts.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replica", type=int, choices=(1, 2, 3))
    p.add_argument("--step", type=int, default=600)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("models", type=Path, nargs="+")
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = held_out(ARCHIVE)["response"]
    observations = Random(417).sample(rows, a.n)
    out = {}
    for folder in a.models:
        path = Path(f"{folder}-{a.replica}") / f"update-{a.step:08d}.pt"
        result = inspect_replies(load(path), observations)
        out[str(path)] = result
        print(path, {k: round(v["rate"], 4) for k, v in result.items()}, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"replies-{a.replica}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
