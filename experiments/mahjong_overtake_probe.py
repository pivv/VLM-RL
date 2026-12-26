"""Compare relative rank thresholds on held-out games. No optimization."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong import overtake, placement
from vlm_rl.envs.mahjong import yaku_distance as yd


def stats(rows):
    data = np.asarray(rows)
    seed, y = data[:, 0], data[:, 5]
    result = {
        "pairs": len(y),
        "over": int(y.sum()),
        "wins": len(np.unique(data[:, :4], axis=0)),
    }
    for name, p in zip(
        ("threshold", "mean_margin", "distribution", "wait_first"),
        data[:, 6:10].T,
        strict=True,
    ):
        result[name] = {"auc": auc(y, p) if y.min() != y.max() else None}
        if name != "threshold":
            result[name]["brier"] = float(
                np.mean((y - ((p >= 0) if name == "mean_margin" else p)) ** 2)
            )
    # Within a threshold, give each winning hand one vote, including when
    # the same view has several rivals on the same score.
    keys, ix, count = np.unique(
        data[:, [0, 1, 2, 3, 6]], axis=0, return_inverse=True, return_counts=True
    )

    def group_average(values):
        return np.bincount(ix, weights=values) / count

    labels = group_average(y)
    cut = keys[:, -1]
    pos, neg = np.nonzero(
        (cut[:, None] == cut) & (labels[:, None] == 1) & (labels == 0)
    )
    # Exclude opposite seating rotations of the same wall from comparisons.
    different = keys[pos, 0] != keys[neg, 0]
    pos, neg = pos[different], neg[different]
    result["same_cut_pairs"] = len(pos)
    result["same_cut_wins"] = len(np.unique(keys[np.r_[pos, neg], :4], axis=0))
    for name, p in (
        ("mean", data[:, 7]),
        ("distribution", data[:, 8]),
        ("wait_first", data[:, 9]),
    ):
        result[name + "_accuracy"] = float(
            ((p >= (0 if name == "mean" else 0.5)) == y).mean()
        )
        s = group_average(p)
        result[name + "_same_cut_auc"] = (
            float(((np.sign(s[pos] - s[neg]) + 1) / 2).mean()) if len(pos) else None
        )
    # Cluster all seats, deals and rotations of a wall for the error comparison.
    keys, ids = np.unique(seed, return_inverse=True)
    baseline = (data[:, 7] >= 0).astype(float)
    rng = np.random.default_rng(1222)
    weights = rng.integers(len(keys), size=(2000, len(keys)))
    for k, alt in (("dist_minus_mean", data[:, 8]), ("quote_minus_dist", data[:, 9])):
        delta = (y - alt) ** 2 - (y - baseline) ** 2
        avg = np.bincount(ids, weights=delta)[weights].sum(1) / np.bincount(ids)[
            weights
        ].sum(1)
        result[k] = [float(delta.mean()), *np.quantile(avg, [0.025, 0.975]).tolist()]
        baseline = data[:, 8]
    return result


@torch.inference_mode()
def run(folder, ckpt, arena):
    rows = samples(folder, True)
    ck = torch.load(ckpt, weights_only=True, map_location="cpu")
    assert not set(ck["train_groups"]).intersection(r[4][0] for r in rows)
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    assert not extra and not any(
        k in missing and p.requires_grad for k, p in policy.named_parameters()
    )
    games = {
        key: json.loads((arena / f"{key[0]}-{key[1]}.json").read_bytes())["match"][
            "rounds"
        ]
        for key in {r[4][:2] for r in rows}
    }
    pairs = []
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        inputs = policy._inputs([r[0] for r in batch])
        pred = policy(inputs, observer_only=True)[-1]
        targets = placement.overtake_thresholds(inputs[0])
        need, chasing = overtake.requirements(targets)
        scores = pred.details.scores
        dist = overtake.projected(scores, targets)
        mean = scores.expected_points()
        outcomes = inputs[7 + int(policy.opponent_history)]
        assert outcomes.shape[-1] >= yd.EXTENDED_END
        fraction, _, ready = overtake.fractions(outcomes, targets, dist.size(1))
        # A fixed hand with no legal win under a given method also informs
        # the policy. Mirror that zero instead of filling it with a prediction.
        combined = torch.where(ready[..., None], fraction, dist)
        if pred.overtake is not None:
            torch.testing.assert_close(
                pred.overtake[..., :9][pred.active], combined.flatten(-2)[pred.active]
            )
        for j, (_, a, t, _, ids, _) in enumerate(batch):
            if not t.result[0]:
                continue
            winners = games[ids[:2]][ids[2]]["wins"]
            if len(winners) != 1:
                continue
            win = winners[0]
            assert win["seat"] == ids[3] and win["hand_points"] == t.result[3]
            for k in range(3):
                if not chasing[j, k]:
                    continue
                col = (
                    2
                    if win["kind"] == "tsumo"
                    else int(win["from"] != (ids[3] + k + 1) % 4)
                )
                cut = need[j, k, col].item()
                p = dist[j, a, k, col].item()
                quoted = bool(ready[j, a, 0])
                value = combined[j, a, k, col].item()
                pairs.append(
                    (
                        *ids,
                        k,
                        int(t.result[3] >= cut),
                        -cut,
                        mean[j, a].item() - cut,
                        p,
                        value,
                        quoted,
                    )
                )
    return {
        k: stats(group)
        for k, group in (
            ("all", pairs),
            ("fixed_wait", [r for r in pairs if r[-1]]),
            ("other", [r for r in pairs if not r[-1]]),
            *((f"rival_{k + 1}", [r for r in pairs if r[4] == k]) for k in range(3)),
        )
        if group
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "ckpt", "arena"):
        parser.add_argument(name, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
