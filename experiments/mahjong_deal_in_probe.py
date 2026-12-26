"""Separate legal ron at this discard from later deal-in in frozen self-play."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_own_forecast import score
from experiments.mahjong_parallel import ParallelTables
from experiments.mahjong_pretenpai_probe import select
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as opp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND


def collect(paths, aux):
    """All voluntary discards, plus one pre-tenpai sample per seat, hand and stage."""
    cases = [
        (s.obs, s.action, aux["forecast", id(s.obs)], aux[id(s.obs)])
        for path in paths
        for s in path.steps
        if id(s.obs) in aux and ("forecast", id(s.obs)) in aux
    ]
    return cases, [select(paths, aux, k) for k in (None, 1, 2, 3)]


def slots(o, a):
    # Keep one legal discard per face and colour, matching discard_targets.
    # A drawn duplicate can also have a separate action in the policy.
    actions = ordinary(o)
    poses = o.choices[actions, 2] - 1
    selected = o.choices[a, 2] - 1
    return poses, o.tokens[selected, 1]


def ordinary(o):
    c = o.choices
    actions = np.flatnonzero((c[:, 0] == 1) & (c[:, 1] != 1))
    _, indices = np.unique(o.tokens[c[actions, 2] - 1, 1], return_index=True)
    return actions[indices]


def direction(o, predictions):
    """Structural alignment only. Unplayed actions have no settlement labels."""
    a = ordinary(o)
    # The stage filter excludes tenpai, so each discard has one outcome.
    rows = o.outcomes
    out = rows[(rows[:, yd.PARENT, None] == a + 1).argmax(0)]
    n = out[:, yd.SHANTEN]
    suits = out[:, yd.WIDTH : yd.IMPROVING].reshape(len(a), 3, -1, 2)
    best = np.where(suits[..., 1] > 0, suits[..., 0], yd.INF).min(1)
    base = np.where(
        out[:, yd.POSSIBLE : yd.SHAPE], out[:, yd.DIST : yd.POSSIBLE], yd.INF
    )
    # Smaller is closer. For han, compare keeping more visible dora.
    distances = np.column_stack((base, best[:, :2], -o.candidates[a, -1]))
    pred = predictions[a]
    conditional = np.column_stack(
        (pred[:, hf.YAKU][:, :7] / np.maximum(pred[:, :1], 1e-12), pred[:, hf.HAN])
    )
    joint = np.column_stack((pred[:, hf.YAKU][:, :7], pred[:, hf.GROSS]))
    x, y = np.where((n[:, None] == n[None, :]) & (n[:, None] == n.min()))
    eligible = (distances[x] < distances[y]) & (distances[y] < yd.INF)
    for j, name in enumerate((*hf.GOALS[:7], "retained_dora")):
        pairs = eligible[:, j]
        if pairs.any():
            near, far = x[pairs], y[pairs]
            yield (
                name,
                [
                    float(0.5 + 0.5 * np.sign(values[near, j] - values[far, j]).mean())
                    for values in (conditional, joint)
                ],
            )


@torch.inference_mode()
def read(model, cases, stages, batch=64, comparisons=None, rival_yaku=None):
    """Score observations only. Settlement and concealed tiles supply labels later."""
    groups = [{id(o) for o, _, _ in rows} for rows in stages]
    immediate, future = [], []
    for start in range(0, len(cases), batch):
        obs, actions, targets, labels = zip(*cases[start : start + batch], strict=True)
        inputs = model._inputs(obs)
        _, _, pred, f = model(
            inputs,
            actor_only=True,
            predictions=True,
            forecast_predictions=True,
        )
        if (
            rival_yaku is not None
            and model.grouped_responses
            and f.players.yaku_logits is not None
        ):
            # Always use the same public feasibility test, even for WH/WI.
            available = hf.possible_yaku(inputs[1][:, PAD_HAND:]).numpy()
            estimates = f.players.conditional().numpy()
            for i, target in enumerate(targets):
                for j, result in enumerate(target.opponent_results):
                    if result[0] == 1:
                        rival_yaku.append(
                            (result, estimates[i, j], available[i, j], labels[i][j, 0])
                        )
        ready = pred[:, :, :1].sigmoid()
        prob = (ready * pred[:, :, 1 + opp.FACES : opp.SCORE_START].sigmoid()).numpy()
        costs = (
            torch.nn.functional.softplus(pred[:, :, opp.SCORE_START : opp.CALL_START])
            * opp.POINT_UNIT
            * 100
        ).numpy()
        idx = torch.arange(len(obs)), torch.as_tensor(actions)
        risk = (
            None
            if f.details.deal_in is None
            else f.details.deal_in[idx].sigmoid().numpy()
        )
        features = f.features[idx].numpy()
        allowed = f.possible[idx].numpy()
        for i, (o, a, t, y) in enumerate(
            zip(obs, actions, targets, labels, strict=True)
        ):
            if o.choices[a, 0] != 1:
                continue
            if comparisons is not None and any(id(o) in g for g in groups[1:]):
                for name, rates in direction(o, f.features[i].numpy()):
                    comparisons[name].append(rates)
            poses, face = slots(o, a)
            for j in range(3):
                ron = y[j, 1 + opp.FACES + poses]
                if y[j, 0] == 1 and (ron < 0).any():
                    raise ValueError("unlabelled discard")
                safe = o.safety[poses, j] != 0
                immediate.append(
                    np.column_stack(
                        (
                            ron > 0,
                            np.where(safe, 0, prob[i, j, poses]),
                            safe,
                            o.tokens[poses, 1] == face,
                            y[j, opp.SCORE_START + poses] * 100.0,
                            costs[i, j, poses],
                            np.full(len(poses), o.state[5 + j]),
                            np.full(len(poses), y[j, 0]),
                            np.full(len(poses), ready[i, j, 0].item()),
                        )
                    )
                )
            future.append(
                (
                    [id(o) in g for g in groups],
                    t.deal_in,
                    () if risk is None else risk[i],
                    t.result,
                    features[i],
                    allowed[i],
                )
            )
    return immediate, future


RIVAL_YAKU = ("chiitoitsu", "honitsu", "chinitsu")


def yaku_report(rows):
    """Conditional on the rival eventually winning. Observations repeat within a hand."""
    if not rows:
        return {}
    truth, predicted, feasible, ready = map(np.stack, zip(*rows, strict=True))
    result = {}
    for goal in RIVAL_YAKU:
        j = 1 + hf.GOALS.index(goal)
        legal = feasible[:, j]
        result[goal] = {
            name: score(truth[mask, j], predicted[mask, j])
            for name, mask in (
                ("all", np.ones(len(rows), dtype=bool)),
                ("possible", legal),
                ("possible_before_tenpai", legal & (ready == 0)),
            )
        }
    return result


def regression(y, p):
    return (
        {
            "n": len(y),
            "actual": float(y.mean()),
            "predicted": float(p.mean()),
            "actual_std": float(y.std()),
            "predicted_std": float(p.std()),
            "mae": float(abs(p - y).mean()),
            "median_mae": float(abs(y - np.median(y)).mean()),
            "corr": float(np.corrcoef(y, p)[0, 1]) if y.std() and p.std() else None,
        }
        if len(y)
        else {"n": 0}
    )


def within(groups, unknown):
    """Rank legal alternatives in the same decision against the same rival."""
    scores = []
    for rows in groups:
        if unknown:
            rows = rows[rows[:, 2] == 0]
        y = rows[:, 0] == 1
        if y.any() and not y.all():
            scores.append(auc(y, rows[:, 1]))
    return {
        "decisions_with_both": len(scores),
        "mean_auc": float(np.mean(scores)) if scores else None,
    }


def offers(groups):
    """One vote per turn and rival. The uniform baseline samples face and colour."""
    return {
        "decisions": len(groups),
        "picked": int(sum(g[g[:, 3] == 1, 0].sum() for g in groups)),
        "uniform_expected": float(sum(g[:, 0].mean() for g in groups)),
    }


def report(immediate, future):
    ron, p, safe, chosen, payment, cost, reach, tenpai, ready = np.concatenate(
        immediate
    ).T

    def evaluate(mask):
        return score(ron[mask], p[mask])

    picked = chosen == 1
    unknown = safe == 0
    # This is hypothetical legal ron, regardless of whether the rival takes it.
    exposed = [g for g in immediate if g[:, 0].any() and not g[:, 0].all()]
    actual_costs = payment[ron == 1]
    estimated_costs = cost[ron == 1]
    result = {
        "discards": len(future),
        "ready": score(tenpai[picked], ready[picked]),
        "ready_without_riichi": score(
            tenpai[picked & (reach == 0)], ready[picked & (reach == 0)]
        ),
        "immediate": {
            "all": score(ron, p),
            "picked": evaluate(picked),
            "unknown": evaluate(unknown),
            "unknown_ready": evaluate(unknown & (tenpai == 1)),
            "unknown_riichi": evaluate(unknown & (reach == 1)),
            "within": within(immediate, False),
            "within_unknown": within(immediate, True),
            "within_unknown_riichi": within([g for g in exposed if g[0, 6]], True),
            "avoidable": offers(exposed),
            "avoidable_riichi": offers([g for g in exposed if g[0, 6]]),
            "safe_ron": int(ron[~unknown].sum()),
            "cost": regression(actual_costs, estimated_costs),
            "cost_by_actual": {
                name: regression(actual_costs[mask], estimated_costs[mask])
                for name, mask in (
                    ("below_4000", actual_costs < 4000),
                    ("4000_to_7900", (actual_costs >= 4000) & (actual_costs < 8000)),
                    ("8000_up", actual_costs >= 8000),
                )
            },
        },
    }
    stages, dealt, forecast, actual, features, possible = map(
        np.stack, zip(*future, strict=True)
    )
    if not forecast.shape[1]:
        # WK no longer predicts long-horizon deal-in.
        return result
    result["future"] = {}
    for name, mask in zip(
        ("all", "first", "1", "2", "3+"),
        (np.ones(len(future), bool), *stages.T),
        strict=True,
    ):
        y, p = dealt[mask], forecast[mask]
        one = y.sum(1) == 1
        r = result["future"][name] = {
            "decisions": len(y),
            "vs_rival": score(y.flatten(), p.flatten()),
            # A sum of marginal probabilities is only a proxy for any deal-in.
            # Multiple winners make those events non-exclusive.
            "any_sum_proxy": score(y.any(1), p.sum(1).clip(max=1)),
            "single": int(one.sum()),
            "right_rival": int((p[one].argmax(1) == y[one].argmax(1)).sum()),
        }
        if name == "all":
            continue
        win = mask & (actual[:, hf.WIN] == 1)
        r["han"] = regression(actual[win, hf.HAN], features[win, hf.HAN])
        r["yaku"] = {}
        for j, goal in enumerate(hf.GOALS):
            k = hf.YAKU.start + j
            chance = features[win, k] / np.maximum(features[win, hf.WIN], 1e-12)
            hit = actual[win, k] == 1
            valid = possible[win, j]
            r["yaku"][goal] = {
                "given_win": score(hit, chance),
                "possible": score(hit[valid], chance[valid]),
                "joint": score(actual[mask, k] == 1, features[mask, k]),
            }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--matches", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--start", type=int, default=1000954000)
    args = ap.parse_args()
    if min(args.matches, args.workers) < 1:
        ap.error("expected positive workers and matches")
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    if not model.independent_hand or not model.discard_context:
        ap.error("requires independent hand forecasts and discard context")
    immediate, future = [], []
    comparisons = defaultdict(list)
    rival_yaku = []
    settled = Counter()
    rounds = 0
    with ParallelTables(model, args.workers) as pool:
        for i in range(0, args.matches, 16):
            aux = {}
            paths, stats = pool.collect(
                model,
                list(range(args.start + i, args.start + min(i + 16, args.matches))),
                game_type=169,
                supervision=aux,
            )
            now, later = read(
                model,
                *collect(paths, aux),
                comparisons=comparisons,
                rival_yaku=rival_yaku,
            )
            immediate.extend(now)
            future.extend(later)
            rounds += stats["rounds"]
            for name in ("winners", *RIVAL_YAKU):
                settled[name] += stats.get("settled." + name, 0)
            del paths, aux
    print(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint),
                start=args.start,
                matches=args.matches,
                rounds=rounds,
                settled_winning_seats=dict(settled),
                opponent_yaku_given_win=yaku_report(rival_yaku),
                direction={
                    name: {
                        "decisions": len(rows),
                        "conditional": float(np.mean(rows, 0)[0]),
                        "joint": float(np.mean(rows, 0)[1]),
                    }
                    for name, rows in comparisons.items()
                },
                **report(immediate, future),
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
