"""Four frozen Mahjong policies on rotated walls, with offline delayed-yaku scoring."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import binary_metrics
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong.policy import encode


def orders(wall):
    """Rotate all four seats and vary relative positions across six walls."""
    lineup = (0, *tuple(permutations((1, 2, 3)))[wall % 6])
    for seat in range(4):
        yield lineup[seat:] + lineup[:seat]


def record(table, index, pending, examples):
    """Only score an executed call. No targets are used to select moves."""
    choice = table.choices[index]
    if choice.kind not in open_yaku.CALLS and not (
        choice.kind == "discard" and pending.pending
    ):
        return
    obs = table.observation
    labels = open_yaku.targets(table.board, obs, encode(obs))
    labels = np.pad(labels, ((0, 0), (0, 1)), constant_values=-1)
    pending.observe(choice, index, labels)
    if labels[index, 2] >= 0:
        # LaterYaku resolves this array in place on reaching a yaku wait or winning.
        examples.append((obs, index, labels))


def predict_later(policy, examples):
    targets, scores = [], []
    for start in range(0, len(examples), 64):
        batch = examples[start : start + 64]
        inputs = policy._inputs([row[0] for row in batch])
        _, _, pred = policy(inputs, call_predictions=True)
        for row, (_, index, labels) in zip(pred, batch, strict=True):
            targets.append(labels[index, 2])
            scores.append(row[index, 2].sigmoid().item())
    return targets, scores


def score_later(targets, scores):
    result = binary_metrics(targets, scores)
    if targets:
        result["constant_brier"] = float(np.var(targets))
    return result


@torch.inference_mode()
def sampled_later(policies, start, games):
    """Score both predictors on held-out calls under each sampled continuation."""
    from experiments.mahjong_ppo import play

    if games < 1 or not policies or not all(p.structured_aux for p in policies):
        raise ValueError("need positive game count and policies with delayed heads")
    results = []
    for actor in policies:
        examples = []
        for seed in range(start, start + games, 8):
            labels = {}
            paths, _ = play(
                actor,
                range(seed, min(seed + 8, start + games)),
                game_type=169,
                supervision=labels,
            )
            for path in paths:
                for step in path.steps:
                    row = labels.get(("open", id(step.obs)))
                    if row is not None and row[step.action, 2] >= 0:
                        examples.append((step.obs, step.action, row))
        results.append([score_later(*predict_later(p, examples)) for p in policies])
    return results


@torch.inference_mode()
def compare(policies, start, walls):
    """Each policy plays against the other three, with no overrides or sampling."""
    if len(policies) != 4 or walls < 1:
        raise ValueError("expected four models and at least one wall")
    tables = {
        (i, order): Table((), start + i, 169)
        for i in range(walls)
        for order in orders(i)
    }
    pending = defaultdict(open_yaku.LaterYaku)
    examples = [[] for _ in policies]
    counts = [Counter() for _ in policies]
    ranks = np.zeros((walls, 4))
    while tables:
        groups = defaultdict(list)
        actions = {}
        for key, table in tables.items():
            if len(table.choices) == 1:
                actions[key] = 0
            else:
                groups[key[1][table.turn]].append(key)
        for player, keys in groups.items():
            model = policies[player]
            logits = model.action_logits([tables[k].observation for k in keys])
            for key, row in zip(keys, logits, strict=True):
                choices = tables[key].choices
                actions[key] = choose_greedy(choices, row[: len(choices)], model)
        for key, action in actions.items():
            wall, order = key
            t = tables[key]
            player = order[t.turn]
            record(t, action, pending[key, t.turn], examples[player])
            counts[player]["actions." + t.choices[action].kind] += 1
            t.play(action)
            if t.phase == "play":
                continue
            wins = t.result["wins"]
            for seat, player in enumerate(order):
                won = any(w["seat"] == seat for w in wins)
                tracked = pending.pop((key, seat), None)
                if tracked and won:
                    tracked.success()
                c = counts[player]
                c["rounds"] += 1
                c["wins"] += won
                c["deal_in"] += any(w.get("from") == seat for w in wins)
            if t.phase == "round":
                t.deal()
                continue
            scores = t.scores()
            ranking = sorted(range(4), key=lambda i: (-scores[i], i))
            for rank, seat in enumerate(ranking, 1):
                counts[order[seat]][f"rank.{rank}"] += 1
                ranks[wall, order[seat]] += rank / 4
            del tables[key]
    # Preserve the dependence between all four rotations of a wall.
    draws = np.random.default_rng(17).integers(walls, size=(10000, walls))
    results = []
    for i, policy in enumerate(policies):
        c = counts[i]
        delta = ranks[:, i] - ranks[:, 0]
        result = {
            "counts": dict(c),
            "mean_rank": float(ranks[:, i].mean()),
            "rank_delta_vs_first_ci95": np.quantile(
                delta[draws].mean(1), [0.025, 0.975]
            ).tolist(),
            "first_rate": c["rank.1"] / (walls * 4),
            "last_rate": c["rank.4"] / (walls * 4),
            "win_rate": c["wins"] / c["rounds"],
            "deal_in_rate": c["deal_in"] / c["rounds"],
        }
        if policy.structured_aux:
            # Compare both heads on the exact same actions and continuations.
            predictions = [predict_later(policy, rows) for rows in examples]
            result["later_by_acting_policy"] = [score_later(*p) for p in predictions]
            result["later_pooled"] = score_later(
                [y for targets, _ in predictions for y in targets],
                [s for _, scores in predictions for s in scores],
            )
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--start", type=int, default=1000200000)
    parser.add_argument("--walls", type=int, default=60)
    parser.add_argument(
        "--sampled-later",
        action="store_true",
        help="evaluate delayed yaku under each model's sampled self-play",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate = sampled_later if args.sampled_later else compare
    data = evaluate([load(p) for p in args.models], args.start, args.walls)
    print(json.dumps(dict(vars(args), results=data), indent=2, default=str))
