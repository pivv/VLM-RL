"""Does the frozen hand forecast add information to simple visible features?

Each fold holds out both seat assignments for two wall seeds. No PPO update
and no counterfactual labels. This is a predictive test, not a policy test.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_draw_probe import cross_fit
from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hand_observer import yaku_distances


def wait_rule(hand, left):
    """One live draw, then uniform over distinct discards that reach tenpai."""
    masks = er.switch_waits(
        tuple(hand), sum(1 << i for i in np.flatnonzero(left).tolist())
    )
    draws, cuts = masks.nonzero()
    waits = (masks[draws, cuts, None] >> np.arange(34, dtype=np.uint64)) & 1
    mass = left[draws] / np.bincount(draws)[draws]
    return mass @ waits / max(1, mass.sum())


def add_rules(results, obs, action, target, wall, row, pred, pos, dist):
    """Fixed rankings for the same observed discards as the private model."""
    hand = np.rint(4 * obs.state[20:54]).astype(int)
    tile = (obs.tokens[obs.choices[action, 2] - 1, 1] - 1) % 34
    hand[tile] -= 1
    left = np.rint(4 - 4 * obs.state[54:88]).astype(int)
    shanten = row[yd.SHANTEN]
    win = target.result[hf.WIN]
    width = row[yd.IMPROVING + 1]
    if shanten == 0:
        width = max(row[yd.RON_WIDTH + 1], row[yd.TSUMO_WIDTH + 1])
    results["win"].append(
        (
            wall,
            win,
            pred.logits[pos][hf.WIN].item(),
            -shanten,
            -shanten + width / max(1, left.sum()),
        )
    )
    if shanten == 1 and 0 < target.when < hf.NEVER:
        waits = wait_rule(hand, left)
        logits = pred.logits[pos][hf.WAIT_LOGITS].numpy()
        # Rank within this decision. All options are scored, including dead waits.
        truth = np.asarray(target.waits)
        results["wait"].append((wall, auc(truth, logits), auc(truth, waits)))
    if not win or target.when == 0:
        return
    n = len(hf.SINGLE_GOALS)
    scores = torch.cat((pred.logits[pos][hf.YAKU][:n], pred.details.finish[pos][:-1]))
    actual = (*target.result[hf.YAKU][:n], *target.finish[:-1])
    for j, name in enumerate((*hf.SINGLE_GOALS, *er.FAMILIES)):
        if dist[j] == 99 or (j < n and not pred.possible[pos][j]) or actual[j] < 0:
            continue
        # Relative distance measures extra steps versus any completion.
        relative = shanten - dist[j]
        if name == "yakuhai" and row[yd.YAKUHAI]:
            relative = 1  # A qualifying set is already locked in a meld.
        results[name].append((wall, actual[j], scores[j].item(), -dist[j], relative))


def summarize_rules(rules):
    """Bootstrap wall groups to keep repeated decisions in a hand together."""
    result = {}
    for name, rows in rules.items():
        data = np.asarray(rows)
        if name == "wait":
            result[name] = {
                "n": len(rows),
                "net": data[:, 1].mean(),
                "rule": data[:, 2].mean(),
            }
            continue
        y = data[:, 1]
        if y.min() == y.max():
            continue
        scores = [auc(y, p) for p in data[:, 2:].T]
        record = {
            "n": len(y),
            "positive": int(y.sum()),
            "net": scores[0],
            "raw": scores[1],
            "rule": scores[2],
        }
        if min(y.sum(), len(y) - y.sum()) >= 20:
            blocks = [np.flatnonzero(data[:, 0] == w) for w in np.unique(data[:, 0])]
            rng = np.random.default_rng(1222)
            diffs = []
            for _ in range(1000):
                ids = np.concatenate(
                    [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
                )
                labels = y[ids]
                if labels.min() != labels.max():
                    a, b, c = (auc(labels, p) for p in data[ids, 2:].T)
                    diffs.append([a - b, a - c])
            record["net_minus_raw_ci"], record["net_minus_rule_ci"] = np.quantile(
                diffs, [0.025, 0.975], axis=0
            ).T.tolist()
        result[name] = record
    return result


@torch.inference_mode()
def collect(folder, checkpoint):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    p = model(ck["variant"], ck["seed"]).eval()
    missing, extra = p.load_state_dict(ck["observers"], strict=False)
    assert not extra and not any(
        k in missing for k, m in p.named_parameters() if m.requires_grad
    )
    data = samples(folder, True)
    walls = sorted({row[4][0] for row in data})
    if len(walls) < 5 or set(walls).intersection(ck["train_groups"]):
        raise ValueError("need at least five unseen wall groups")
    x, scores, y, folds = [], [], [], []
    rules = defaultdict(list)
    for start in range(0, len(data), 64):
        batch = data[start : start + 64]
        inputs = p._inputs([r[0] for r in batch])
        pred = p(inputs, observer_only=True)[-1]
        distances = yaku_distances(
            inputs[7 + int(p.opponent_history)], inputs[2].size(1), hf.SINGLE_GOALS
        )
        for i, (o, a, t, _, key, _) in enumerate(batch):
            if not pred.active[i, a] or o.choices[a, 0] != 1:
                continue
            row = o.outcomes[o.outcomes[:, yd.PARENT] == a + 1][0]
            add_rules(
                rules, o, a, t, key[0], row, pred, (i, a), distances[i, a].numpy()
            )
            x.append(
                [
                    row[yd.SHANTEN],
                    row[yd.CLOSED],
                    row[yd.REACHED],
                    row[yd.YAKUHAI],
                    row[yd.FURITEN],
                    *row[yd.IMPROVING : yd.IMMEDIATE],
                    o.state[19],
                    o.state[4:8].sum(),
                    o.state[8],
                    o.candidates[a, -1],
                ]
            )
            scores.append(
                [float(pred.logits[i, a, 0]), *pred.details.turn_logits[i, a].tolist()]
            )
            y.append([t.result[0], *t.turns[:3]])
            folds.append(walls.index(key[0]) % 5)
    return *(np.asarray(z) for z in (x, scores, y, folds)), rules


def paired_interval(y, walls, baseline, combined):
    """Paired wall bootstrap of fixed out-of-fold scores, without refitting."""
    blocks = [np.flatnonzero(walls == w) for w in np.unique(walls)]
    rng = np.random.default_rng(1222)
    diffs = []
    for draw in rng.integers(len(blocks), size=(1000, len(blocks))):
        ix = np.concatenate([blocks[i] for i in draw])
        z = y[ix]
        if z.min() != z.max():
            diffs.append(auc(z, combined[ix]) - auc(z, baseline[ix]))
    return np.quantile(diffs, [0.025, 0.975]).tolist()


def evaluate(folder, checkpoint):
    x, scores, y, folds, rules = collect(folder, checkpoint)
    result = {"fixed_rules": summarize_rules(rules)}
    walls = np.array([row[0] for row in rules["win"]])
    for j, target in enumerate(("win", "ready_1", "ready_2", "ready_3")):
        ok = np.isin(y[:, j], [0, 1])
        features = x[ok]
        labels = y[ok, j]
        forecast = scores[ok, j]
        baseline = cross_fit(features, labels, folds[ok])
        combined = cross_fit(np.column_stack((features, forecast)), labels, folds[ok])
        for tag, cond in (
            ("all", np.ones(len(labels), dtype=bool)),
            ("one", features[:, 0] == 1),
            ("far", features[:, 0] >= 2),
        ):
            z = labels[cond]
            if not z.any() or z.all():
                continue
            result[target + "_" + tag] = {
                "n": len(z),
                "positive": int(z.sum()),
                "observer_auc": auc(z, forecast[cond]),
                "base_auc": auc(z, baseline[cond]),
                "combined_auc": auc(z, combined[cond]),
                "base_brier": np.mean((z - baseline[cond]) ** 2),
                "combined_brier": np.mean((z - combined[cond]) ** 2),
            }
            if target == "win" or tag == "one":
                result[target + "_" + tag]["combined_minus_base_ci"] = paired_interval(
                    z, walls[ok][cond], baseline[cond], combined[cond]
                )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("checkpoint", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(evaluate(**vars(ap.parse_args())), allow_nan=False, indent=2))
