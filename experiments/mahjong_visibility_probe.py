"""Isolate the post-discard public read in the hand forecast on held-out games."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd


def mask_read(_module, args):
    # Leave the eligibility flag, hand, public history, and legal quotes intact.
    # The final two columns are the public ready and conditional wait estimates.
    x = args[0].clone()
    x[..., -2:] = 0
    return (x,)


def metrics(y, prob, ablated):
    def score(p):
        return {
            "auc": auc(y, p) if len(np.unique(y)) == 2 else None,
            "brier": float(np.mean((y - p) ** 2)),
        }

    change = np.abs(prob - ablated)
    return {
        "rows": len(y),
        "positive": int(y.sum()),
        "full": score(prob),
        "masked": score(ablated),
        "mean_absolute_change": float(change.mean()),
        "max_absolute_change": float(change.max()),
    }


def predict(policy, inputs, pos):
    p = policy(inputs, observer_only=True)[-1]
    win = p.features[pos][:, hf.WIN]
    draw = p.details.finish[pos][:, hf.FINISH.index("tsumo")].sigmoid()
    return win * (1 - draw), draw


@torch.inference_mode()
def evaluate(path, rows):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    if extra or any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    ):
        raise ValueError("incomplete observer checkpoint")
    if any(r[4][0] in ck["train_groups"] for r in rows):
        raise ValueError("a validation wall was used for training")
    records = []
    for start in range(0, len(rows), 64):
        obs, actions, targets, *_ = zip(*rows[start : start + 64], strict=True)
        inputs = policy._inputs(obs)
        outcomes = inputs[7 + int(policy.opponent_history)]
        a = torch.tensor(actions)
        pos = torch.arange(len(a)), a
        mode = outcomes[..., yd.MODE]
        eligible = (
            (outcomes[..., yd.PARENT] == (a + 1)[:, None])
            & ((mode == yd.RON) | (mode == yd.TSUMO))
        ).any(1) & (inputs[2][pos][:, 0] == 1)
        if not eligible.any():
            continue

        ron, draw = predict(policy, inputs, pos)
        with policy.hand_observer.actions.outcomes.routes.register_forward_pre_hook(
            mask_read
        ):
            ron_masked, draw_masked = predict(policy, inputs, pos)
        for i in eligible.nonzero().flatten().tolist():
            target = targets[i]
            won = target.result[0] == 1
            flag = target.finish[hf.FINISH.index("tsumo")] if won else -1
            if won and flag < 0:
                continue
            records.append((flag, ron[i], ron_masked[i], draw[i], draw_masked[i]))
    if not records:
        raise ValueError("no tenpai discards with a public wait lookup")
    flag, ron, masked, draw, masked_draw = np.asarray(records, dtype=float).T
    wins = flag >= 0
    return {
        "variant": ck["variant"],
        "validation": len(rows),
        "ron": metrics(flag == 0, ron, masked),
        "tsumo_given_win": metrics(flag[wins], draw[wins], masked_draw[wins])
        if wins.any()
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, samples(args.folder, True)), indent=2))
