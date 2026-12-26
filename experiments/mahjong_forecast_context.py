"""Test which input paths affect a frozen WQ hand forecast on held-out games.

Replace a block with the same block from another example. All other paths,
including the rule calculations for the recorded action, retain their true
values. These inconsistent inputs measure sensitivity, not policy value.
"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import process_time

import numpy as np
import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc

# State columns in policy.encode, followed by the two private furiten flags.
STATUS = {
    "status": slice(None),
    "scores": slice(0, 4),
    "riichi": slice(4, 8),
    "remaining": slice(19, 20),
    "inventory": slice(20, 54),
    "visible": slice(54, 88),
}


def predictions(policy, batch):
    obs, actions, targets, *_ = zip(*batch, strict=True)
    hand = policy.hand_observer
    idx = torch.arange(len(batch)), torch.tensor(actions)
    captured = []

    def save(module, args, kwargs):
        captured.append((args, kwargs))

    with hand.register_forward_pre_hook(save, with_kwargs=True):
        pred = policy(policy._inputs(obs), observer_only=True)[-1]
    args, kwargs = captured[0]
    live = pred.active[idx]
    values = {"win": pred.logits[idx][live, 0].sigmoid()}
    y = torch.tensor([target.result[0] == 1 for target in targets])[live]

    # Random order is fixed across checkpoints, so this is a paired permutation.
    def shift(module, inputs, output):
        return output.roll(1, 0)

    def prob(inputs):
        return hand(*args, **inputs)[0][idx][live, 0].sigmoid()

    for name, fields in STATUS.items():

        def replace_status(module, inputs, cols=fields):
            x = inputs[0].clone()
            x[:, cols] = x[:, cols].roll(1, 0)
            return (x,)

        with hand.status.register_forward_pre_hook(replace_status):
            values[name] = prob(kwargs)
    with ExitStack() as stack:
        for module in (hand.seats, hand.future, hand.wait_seats):
            stack.enter_context(module.register_forward_hook(shift))
        values["seats"] = prob(kwargs)
    values["faces"] = prob(dict(kwargs, board_faces=kwargs["board_faces"].roll(1, 0)))
    return y.numpy(), {k: v.numpy() for k, v in values.items()}


@torch.inference_mode()
def evaluate(rows, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if set(ck["train_groups"]).intersection(row[4][0] for row in rows):
        raise ValueError("training wall in validation data")
    policy = model(ck["variant"], ck["seed"]).eval()
    if not policy.hand_table:
        raise ValueError("requires a forecast with board features")
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    assert not extra and not any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    )
    results = defaultdict(list)
    for j in range(0, len(rows), 64):
        y, values = predictions(policy, rows[j : j + 64])
        results["target"].append(y)
        for key, value in values.items():
            results[key].append(value)
    data = {k: np.concatenate(v) for k, v in results.items()}
    y = data.pop("target")
    win = data.pop("win")
    base = auc(y, win)
    return {
        "variant": ck["variant"],
        "seed": ck["seed"],
        "rows": len(win),
        "auc": round(base, 5),
        "replaced": {
            key: {
                "auc_drop": round(base - auc(y, v), 5),
                "mean_abs_probability_change": round(float(np.abs(v - win).mean()), 6),
            }
            for key, v in data.items()
        },
    }


@torch.inference_mode()
def cost(rows):
    """Single CPU thread, cyclic order. Exclude environment and tensor packing."""
    torch.set_num_threads(1)
    cfg = wk_config("WQ")
    settings = {
        "base": {},
        "hand_joint": {"hand_table_mode": "joint"},
        "hand_prefix": {"hand_table_mode": "joint_readout"},
        "decision_joint": {"table_fusion": "joint"},
        "decision_prefix": {"table_fusion": "joint_readout"},
        "rivals": {"final_read": "unified"},
    }
    models, summary = {}, {}
    for name, variant in settings.items():
        torch.manual_seed(1222)
        count = sum(p.numel() for p in policy_from_config(cfg | variant).parameters())
        # The historical inputs lack the extra recovery fields.
        models[name] = policy_from_config(
            cfg | variant | {"draw_recovery": False}
        ).eval()
        summary[name] = {"wq_parameters": count, "cpu_ms_per_choice": 0.0}
    order = list(models)
    batch = 32
    count = batch * len(order)
    for i in range(0, count + batch, batch):
        data = models["base"]._inputs([x[0] for x in rows[i : i + batch]])
        for name in order:
            start = process_time()
            models[name](data, action_values=True)
            if i:
                summary[name]["cpu_ms_per_choice"] += (
                    1000 * (process_time() - start) / count
                )
        order = order[1:] + order[:1]
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("weights", type=Path, nargs="*")
    ap.add_argument("--cost", action="store_true")
    args = ap.parse_args()
    rows = samples(args.folder, True)
    np.random.default_rng(1222).shuffle(rows)
    if args.cost:
        print(json.dumps(cost(rows)), flush=True)
    elif not args.weights:
        ap.error("provide checkpoints or --cost")
    for ckpt in args.weights:
        print(json.dumps(evaluate(rows, ckpt)), flush=True)
