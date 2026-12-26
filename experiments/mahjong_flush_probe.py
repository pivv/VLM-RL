"""Probe the same frozen, public seat vectors for honitsu and chinitsu.

No gameplay or updates to the observer. Compare predictions for the union on
exactly the same winning seats and observations. We never sum composite yaku.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong.hand_forecast import GOALS

COLUMNS = [1 + GOALS.index(goal) for goal in ("honitsu", "chinitsu")]


@torch.no_grad()
def collect(policy, rows):
    inputs = []
    handle = policy.player_forecast.yaku.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0])
    )
    parts = []
    try:
        for i in range(0, len(rows), 64):
            obs, _, targets, _, ids, _ = zip(*rows[i : i + 64], strict=True)
            players = policy(policy._inputs(obs), observer_only=True)[-1].players
            labels = torch.tensor([t.opponent_results for t in targets])
            mask = players.yaku_mask[..., COLUMNS]
            keep = (labels[..., 0] == 1) & mask.any(-1)
            groups = torch.tensor(ids)[:, None].repeat(1, 3, 1)
            groups[..., 3] = (groups[..., 3] + torch.arange(1, 4)) % 4
            parts.append(
                (
                    inputs.pop()[keep],
                    labels[..., COLUMNS][keep].float(),
                    mask[keep],
                    players.conditional()[..., COLUMNS][keep],
                    groups[keep],
                )
            )
    finally:
        handle.remove()
    return tuple(torch.cat(xs) for xs in zip(*parts, strict=True))


def fit(x, y, mask, xval, penalty):
    """Logistic regression on a fixed representation. One unpenalized intercept."""
    w = torch.zeros(x.size(1), y.size(1), dtype=x.dtype, requires_grad=True)
    b = torch.zeros(y.size(1), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

    def step():
        optimizer.zero_grad()
        logits = x @ w + b
        loss = F.binary_cross_entropy_with_logits(
            logits[mask], y[mask], reduction="sum"
        )
        loss = loss + 0.5 * penalty * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(step)
    return (xval @ w.detach() + b.detach()).sigmoid()


def report(train, valid):
    x, y, mask, _, _ = train
    v, truth, allowed, original, group = valid
    label = truth.amax(-1)
    if not torch.all(truth.sum(-1) <= 1):
        raise ValueError("settled flushes must be mutually exclusive")

    def size(data):
        _, y, _, _, ids = data
        return {
            "rows": len(y),
            "winning_hands": len(ids.unique(dim=0)),
            "honitsu": len(ids[y[:, 0] > 0].unique(dim=0)),
            "chinitsu": len(ids[y[:, 1] > 0].unique(dim=0)),
        }

    def metrics(p):
        def get(y, scores):
            return {
                "auc": auc(y.numpy(), scores.numpy())
                if y.unique().numel() == 2
                else None,
                "brier": float((scores - y).square().mean()),
            }

        # One score per hand collapses repeated observations of the same winner.
        keys, indexes, counts = group.unique(
            dim=0, return_inverse=True, return_counts=True
        )

        def by_hand(a):
            return a.new_zeros(len(keys)).index_add_(0, indexes, a) / counts

        return {"decision": get(label, p), "hand": get(by_hand(label), by_hand(p))}

    result = {
        "train": size(train),
        "valid": size(valid),
        "existing_sum": metrics(original.sum(-1).clamp_max(1)),
    }
    for penalty in (5, 50, 500):
        separate = fit(x, y, mask, v, penalty).masked_fill(~allowed, 0)
        pooled = fit(
            x, y.amax(-1, keepdim=True), mask.any(-1, keepdim=True), v, penalty
        )
        result[str(penalty)] = {
            "separate": metrics(separate.sum(-1).clamp_max(1)),
            "pooled": metrics(pooled.squeeze(-1)),
        }
    return result


def run(folder, checkpoint):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    if extra or any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    ):
        raise ValueError("incomplete observer checkpoint")
    data = []
    for validation in (False, True):
        rows = samples(folder, validation)
        groups = {row[4][0] for row in rows}
        training = set(ck["train_groups"])
        if (validation and groups & training) or (
            not validation and groups != training
        ):
            raise ValueError("mismatched wall split")
        data.append(collect(policy, rows))
    return dict(variant=ck["variant"], seed=ck["seed"], **report(*data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.checkpoint), indent=2, allow_nan=False))
