"""Compare frozen hand and tenpai predictors at exactly the same recorded decisions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_legacy_probe import paths
from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import binary_metrics
from experiments.mahjong_pairs import play_match
from play.mahjong.model import CHECKPOINTS
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.prospects import visible_tiles


def hand_metrics(target, estimate):
    """Evaluate expected copy counts, and ranking of distinct held faces."""
    target = np.asarray(target).reshape(-1, 34)
    estimate = np.asarray(estimate).reshape(-1, 34)
    hits = np.take_along_axis(target, np.argsort(-estimate)[:, :5], 1)
    return {
        "seats": len(target),
        "mean_tiles": float(target.sum(1).mean()),
        "predicted_tiles": float(estimate.sum(1).mean()),
        "total_mae": float(abs((estimate - target).sum(1)).mean()),
        "rmse": float(np.sqrt(np.mean((target - estimate) ** 2))),
        "mae": float(abs(target - estimate).mean()),
        "top5_precision": float((hits > 0).mean()),
        "presence_auc": binary_metrics((target > 0).ravel(), estimate.ravel()).get(
            "auc"
        ),
    }


def readiness(y, p):
    valid = y[:, 0] >= 0
    y, p = y[valid], p[valid]
    result = binary_metrics(y[:, 0], p[:, 0])
    if not len(y):
        return result
    result["constant_brier"] = float(y[:, 0].var())
    ready = y[:, 0] == 1
    if ready.any():
        wait, prob = y[ready, 1:35], p[ready, 1:35]
        order = np.argsort(-prob, axis=-1)
        result["waiting_faces"] = float(wait.sum(1).mean())
        result["wait_auc"] = binary_metrics(wait.ravel(), prob.ravel()).get("auc")
        for k in (1, 5):
            picked = np.take_along_axis(wait, order[:, :k], 1)
            result[f"wait_top{k}_any"] = float(picked.any(1).mean())
    return result


def next_discards(moves, samples, drawn):
    """Relative targets for scoring only, excluding discards from later hands."""
    labels = {}
    future = {}
    for step in reversed(range(len(moves))):
        row = moves[step]
        seat, deal = row["seat"], row["deal"]
        if step in samples:
            held = samples[step]
            items = []
            for j in (1, 2, 3):
                event = future.get((deal, (seat + j) % 4))
                if event is None:
                    items.append((34, False, False))
                else:
                    tile, direct = event
                    items.append((tile // 4, direct, tile in held[j - 1]))
            labels[step] = items
        if row["action"][0] in ("discard", "riichi"):
            future[deal, seat] = row["action"][1], drawn[step]
    return np.asarray([labels[i] for i in sorted(labels)])


def throw_metrics(future, predicted):
    targets, drawn, held = future.transpose(2, 0, 1)
    actual = targets != 34
    correct = predicted == targets

    def score(mask):
        return {
            "n": int(mask.sum()),
            "top1": float(correct[mask].mean()) if mask.any() else None,
        }

    return {
        "no_discard": int((~actual).sum()),
        "actual": score(actual),
        "tsumogiri": score(actual & (drawn == 1)),
        "from_hand": score(actual & (drawn == 0)),
        "held_now": score(held == 1),
    }


def replay(folder, seed, side, stride, *, inspect_move=None):
    game, path = paths(folder, seed, side)
    data = game.read_bytes()
    record = json.loads(data)
    steps, observations, labels, random, active = [], [], [], [], []
    for i, row in enumerate(record["moves"]):
        row["step"] = i

    samples, drawn = {}, {}

    def inspect(t, row):
        if inspect_move is not None:
            # A forced discard can change the evidence before the next scored turn.
            inspect_move(t, row)
        if row["action"][0] in ("discard", "riichi"):
            view = t.observation
            drawn[row["step"]] = bool(view.drawn and row["action"][1] == view.hand[-1])
        if t.turn % 2 != side or row["forced"] or t.choices[0].kind != "discard":
            return
        steps.append(row["step"])
        if (len(steps) - 1) % stride:
            return
        o = t.observation
        observations.append(o)
        samples[row["step"]] = [
            set(t.board.players[(o.seat + i) % 4].hand) for i in (1, 2, 3)
        ]
        target = opponents.discard_targets(
            t.board,
            o,
            points=True,
            public_players=True,
            calls=True,
            opponent_tiles=True,
        )
        labels.append(target)
        active.append([not o.seats[(o.seat + i) % 4].reached for i in range(4)])
        unseen = np.full(34, 4.0)
        for tile in visible_tiles(o):
            unseen[tile // 4] -= 1
        size = np.array(
            [
                13 - 3 * sum(k != "chakan" for k, *_ in o.seats[(o.seat + i) % 4].melds)
                for i in (1, 2, 3)
            ]
        )
        truth = target[:3, opponents.CALL_START : opponents.CALL_START + 34]
        if not np.array_equal(truth.sum(1), size) or (truth.sum(0) > unseen).any():
            raise ValueError(f"public inventory differs at {seed} step {row['step']}")
        random.append(unseen[None] * size[:, None] / unseen.sum())

    result = play_match(
        Table((), seed, 169),
        seed,
        side,
        record["moves"],
        None,
        None,
        inspect_move=inspect,
        candidate="ppo",
    )
    if json.loads(json.dumps(result, default=int)) != record["match"]:
        raise ValueError("replay mismatch")
    with np.load(path) as cache:
        if cache["game"].item() != hashlib.sha256(
            data
        ).hexdigest() or not np.array_equal(cache["steps"], steps):
            raise ValueError("stale Web AI predictions")
        web = cache["pred"][::stride]
        held = cache["held"][::stride] if "held" in cache else None
    future = next_discards(record["moves"], samples, drawn)
    return (
        observations,
        np.stack(labels),
        np.stack(active),
        np.stack(random),
        web,
        held,
        future,
    )


@torch.inference_mode()
def measure(folder, checkpoints, pairs, stride=1):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        not 1 <= pairs <= cfg["pairs"]
        or stride < 1
        or cfg["web"] != list(CHECKPOINTS[:3])
        or cfg["game_type"] != 169
    ):
        raise ValueError("expected matching web AI and positive sample sizes")
    models = {str(path): load(path) for path in checkpoints}
    results = {name: [] for name in models}
    labels, active, random, web, held = [], [], [], [], []
    following = []
    stop = cfg["start"] + cfg["pairs"]
    for seed in range(stop - pairs, stop):
        for side in (0, 1):
            rows, y, mask, ref, sl, hand, future = replay(folder, seed, side, stride)
            following.append(future)
            labels.append(y)
            active.append(mask)
            random.append(ref)
            web.append(sl)
            if hand is not None:
                held.append(hand)
            for name, m in models.items():
                for start in range(0, len(rows), 64):
                    chunk = rows[start : start + 64]
                    _, _, pred, pub, *counts = m(
                        m._inputs(chunk),
                        actor_only=True,
                        predictions=True,
                        public_predictions=True,
                        count_predictions=m.opponent_tiles,
                        forecast_predictions=True,
                    )
                    throws = counts.pop().players.discards[..., :34].argmax(-1).numpy()
                    mean = (
                        (counts[0].softmax(-1) * torch.arange(5)).sum(-1).numpy()
                        if counts
                        else None
                    )
                    results[name].append(
                        (pred.sigmoid().numpy(), pub.sigmoid().numpy(), mean, throws)
                    )
    y = np.concatenate(labels)
    mask = np.concatenate(active)
    obs = y[:, :3, :35][mask[:, 1:]]
    hand = y[:, :3, opponents.CALL_START : opponents.CALL_START + 34]
    out = {
        "start": stop - pairs,
        "games": 2 * pairs,
        "stride": stride,
        "decisions": len(y),
        "web": readiness(obs, np.concatenate(web)[mask[:, 1:]]),
        "unseen_proportional": hand_metrics(hand, np.concatenate(random)),
        "checkpoints": {},
    }
    if len(held) == 2 * pairs:
        out["web_hand"] = hand_metrics(hand, np.concatenate(held))
    for name, batches in results.items():
        pred, pub, means, throws = zip(*batches, strict=True)
        pred, pub = np.concatenate(pred), np.concatenate(pub)
        report = {
            "next_discard": throw_metrics(
                np.concatenate(following), np.concatenate(throws)
            ),
            "public": readiness(obs, pub[:, 1:][mask[:, 1:]]),
            "corrected": readiness(obs, pred[:, :, :35][mask[:, 1:]]),
            "self_public": readiness(y[:, 3, :35][mask[:, 0]], pub[:, 0][mask[:, 0]]),
        }
        if means[0] is not None:
            mean = np.concatenate(means)
            report["concealed"] = hand_metrics(hand, mean[:, 1:])
            self_hand = y[:, 3, opponents.CALL_START : opponents.CALL_START + 34]
            valid = self_hand[:, 0] >= 0
            if valid.any():
                report["public_self_hand"] = hand_metrics(
                    self_hand[valid], mean[valid, 0]
                )
        out["checkpoints"][name] = report
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument(
        "--pairs",
        type=int,
        default=10,
        help="last N paired seeds with legacy predictions",
    )
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(args.folder, args.checkpoints, args.pairs, args.stride),
            indent=2,
            allow_nan=False,
        )
    )
