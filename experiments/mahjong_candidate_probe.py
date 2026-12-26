"""Replay public decisions for CPU cost, shanten progress and riichi defense."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import binary_metrics
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.history import relative_history
from vlm_rl.envs.mahjong.policy import FACE, riichi_features
from vlm_rl.envs.mahjong.shape import distance


def decisions(folder, pairs, *, public_players=False):
    cfg = json.loads((folder / "config.json").read_text())
    if not 1 <= pairs <= cfg["pairs"]:
        raise ValueError("expected a positive number of available pairs")
    samples = []

    def inspect(t, row):
        if row["forced"]:
            return
        o = t.observation
        # Engine labels are only for scoring an independently encoded observation.
        labels = (
            opponents.discard_targets(
                t.board, o, points=True, public_players=public_players
            )
            if o.choices[0].kind == "discard"
            else None
        )
        samples.append((o, labels))

    for seed in range(cfg["start"], cfg["start"] + pairs):
        for side in (0, 1):
            d = json.loads((folder / f"{seed}-{side}.json").read_bytes())
            replay = play_match(
                Table((), seed, 169),
                seed,
                side,
                d["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(replay, default=int)) != d["match"]:
                raise ValueError("replay mismatch")
    return samples


def public_metrics(rows):
    """Compare the two stages on exactly the same non-riichi opponents."""
    labels, public, corrected = map(np.stack, zip(*rows, strict=True))

    def summarize(targets, logits):
        known = targets[:, 0] >= 0
        targets, logits = targets[known], logits[known]
        p = torch.from_numpy(logits).sigmoid().numpy()
        stats = binary_metrics(targets[:, 0], p[:, 0])
        ready = targets[:, 0] == 1
        if ready.any():
            top = np.argsort(-logits[ready, 1:], axis=-1)[:, :5]
            matches = np.take_along_axis(targets[ready, 1:], top, axis=-1)
            stats["wait_top5_any"] = float(matches.any(-1).mean())
        return stats

    # The stored label order is the three opponents followed by self.
    return {
        "self_pre_draw": summarize(labels[:, 3], public[:, 0]),
        "opponents_public": summarize(
            labels[:, :3].reshape(-1, 35), public[:, 1:].reshape(-1, 35)
        ),
        "opponents_corrected": summarize(
            labels[:, :3].reshape(-1, 35), corrected.reshape(-1, 35)
        ),
    }


@torch.inference_mode()
def measure(folder, pairs, checkpoints):
    models = [load(p) for p in checkpoints]
    samples = decisions(
        folder, pairs, public_players=any(p.public_players for p in models)
    )
    if not all(
        p.yaku_features
        and p.match_format == models[0].match_format
        and p.structured_aux == models[0].structured_aux
        and p.opponent_history == models[0].opponent_history
        and (p.shape_projection is None) == (models[0].shape_projection is None)
        for p in models
    ):
        raise ValueError("use checkpoints from the same yaku-feature experiment")
    elapsed = defaultdict(list)
    counts = [Counter() for _ in models]
    ready = [([], []) for _ in models]
    comparisons = [[] for _ in models]
    for start in range(0, len(samples), 64):
        batch = samples[start : start + 64]
        items = []
        for obs, _ in batch:
            tick = perf_counter()
            encoded = models[0].encode(obs)
            ms = (perf_counter() - tick) * 1000
            x = encoded.outcomes
            group = "response"
            if obs.choices[0].kind == "discard":
                group = (
                    "discard_tenpai"
                    if (x[:, yd.SHANTEN] == 0).any()
                    else "discard_other"
                )
            elapsed[group].append((ms, len(x)))
            items.append(encoded)
        for model, stats, scores, comparison in zip(
            models, counts, ready, comparisons, strict=True
        ):
            routed = model.actor_decoder.gate is not None
            encoded = items
            if (
                model.opponent_history
                and model.public_players != models[0].public_players
            ):
                encoded = [
                    replace(
                        item,
                        previous=relative_history(
                            obs, include_self=model.public_players
                        ),
                    )
                    for (obs, _), item in zip(batch, items, strict=True)
                ]
            if model.riichi_context and not models[0].riichi_context:
                encoded = [
                    replace(item, riichi=riichi_features(obs))
                    for (obs, _), item in zip(batch, encoded, strict=True)
                ]
            if (
                (model.yaku_widths and not models[0].yaku_widths)
                or (model.call_routes and not models[0].call_routes)
                or (model.discard_context and not models[0].discard_context)
                or (model.plans and not models[0].plans)
                or (model.has_forecast and not models[0].has_forecast)
            ):
                encoded = [model.encode(obs) for obs, _ in batch]
            logits, _, pred, *extra = model(
                model._inputs(encoded),
                actor_only=True,
                predictions=True,
                public_predictions=model.public_players,
                return_gate=routed,
            )
            if routed:
                stats.update("slot_" + str(i) for i in extra.pop().argmax(-1).tolist())
            for i, ((obs, label), item, actions, estimates) in enumerate(
                zip(batch, items, logits, pred, strict=True)
            ):
                if obs.choices[0].kind != "discard":
                    continue
                if model.public_players:
                    target = label[:, :35].copy()
                    for j in range(4):
                        if obs.seats[(obs.seat + j + 1) % 4].reached:
                            target[j] = -1
                    comparison.append(
                        (target, extra[0][i].numpy(), estimates[:, :35].numpy())
                    )
                index = choose_greedy(obs.choices, actions, model)
                tile = obs.choices[index].tiles[0]
                danger = set()
                ippatsu = set()
                for j, target in enumerate(label[:3]):
                    opponent = obs.seats[(obs.seat + j + 1) % 4]
                    announced = opponent.reached
                    if not announced:
                        scores[0].append(int(target[0]))
                        scores[1].append(float(estimates[j, 0].sigmoid()))
                    for pos, amount in enumerate(target[opponents.SCORE_START :]):
                        if amount < 0:
                            continue
                        if announced:
                            danger.add(FACE[obs.hand[pos]])
                            if opponent.ippatsu:
                                ippatsu.add(FACE[obs.hand[pos]])
                        if model.opponents.points is not None:
                            value = (
                                float(
                                    torch.nn.functional.softplus(
                                        estimates[j, opponents.SCORE_START + pos]
                                    )
                                )
                                * opponents.POINT_UNIT
                            )
                            stats["ron_labels"] += 1
                            stats["point_error_sum"] += abs(value - int(amount)) * 100
                legal = {FACE[c.tiles[0]] for c in obs.choices}
                if danger & legal and legal - danger:
                    stats["riichi_choices"] += 1
                    stats["immediate_ron"] += int(FACE[tile] in danger)
                    # At least one alternative avoids every declared opponent.
                    if ippatsu & legal:
                        stats["ippatsu_choices"] += 1
                        stats["ippatsu_ron"] += int(FACE[tile] in ippatsu)
                if not obs.drawn:
                    continue
                before = distance(
                    np.bincount([t // 4 for t in obs.hand[:-1]], minlength=34)
                )[0]
                rows = item.outcomes
                values = dict(
                    zip(rows[:, yd.PARENT] - 1, rows[:, yd.SHANTEN], strict=True)
                )
                if min(values.values()) < before <= max(values.values()):
                    stats["can_reduce"] += 1
                    stats["reduced"] += int(values[index] < before)
    for stats, scores, comparison in zip(counts, ready, comparisons, strict=True):
        if comparison:
            stats["public_players"] = public_metrics(comparison)
        if stats["ron_labels"]:
            stats["ron_mae_points"] = stats.pop("point_error_sum") / stats["ron_labels"]
        stats["unannounced_tenpai"] = binary_metrics(*scores)
    timing = {}
    for kind, rows in elapsed.items():
        ms, sizes = np.array(rows).T
        timing[kind] = {
            "n": len(ms),
            "mean_ms": float(ms.mean()),
            "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "max_rows": int(sizes.max()),
        }
    return {
        "encoding": timing,
        "greedy": dict(zip(map(str, checkpoints), counts, strict=True)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--pairs", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(measure(args.folder, args.pairs, args.checkpoints), indent=2))
