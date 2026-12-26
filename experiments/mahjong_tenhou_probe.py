"""Evaluation only. No optimizer, model updates or identifiers in the model input."""

import argparse
from collections import defaultdict
import gzip
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_observer_eval import Metrics
from experiments.mahjong_observer_fit import model
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_probe import past
from experiments.mahjong_tenhou_archive import FORMAT, public_events
from vlm_rl.envs.mahjong import opponents as op, discard_calls
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.history import WINDOW
from vlm_rl.envs.mahjong.board import MahjongBoard
from vlm_rl.envs.mahjong.env import decision_view


def forecast_behavior(rows):
    """Recovery of tendencies from public prior frequency, no fitted parameters."""
    results = defaultdict(list)
    for row in rows:
        prior = row["history"]
        if min(map(len, prior)) < 4:
            continue
        truth = np.asarray(row["behavior"])
        for i, topic in enumerate(("open", "riichi")):
            p = np.array(
                [
                    np.mean(np.asarray(past)[:, 11 if i == 0 else 7] > 0)
                    for past in prior
                ]
            )
            counts = np.asarray(row["past_counts"])
            longer = counts[:, i + 1] / counts[:, 0]
            results[topic].extend(
                (y, p, np.roll(p, 1), longer, np.roll(longer, 1))
                for y in truth[:, :, i]
            )
    out = {}
    for topic, group in results.items():
        y, p, rotated, longer, other = np.stack(group).transpose(1, 0, 2).reshape(5, -1)
        if not y.any() or y.all():
            continue
        out[topic] = dict(
            seats=len(y),
            frequency=round(float(y.mean()), 5),
            past_auc=round(auc(y, p), 5),
            other_auc=round(auc(y, rotated), 5),
            past_128_auc=round(auc(y, longer), 5),
            other_128_auc=round(auc(y, other), 5),
        )
    return out


def snapshot(row, offset):
    """First free discard after offset public moves, before its riichi decision."""
    board = MahjongBoard(row["game_type"], play_mode="log_self_play")
    moves = []
    previous = tuple(tuple(tuple(r) for r in p) for p in row["history"])
    pending = None
    for i, (event, move) in enumerate(public_events(row["first"])):
        tag = event[0]
        if tag == "reach" and event[2] == 1:
            pending = event
            continue
        if tag == "defg":
            seat, tile = event[1:3]
            player = board.players[seat]
            if len(moves) >= offset and not player.is_reached:
                view = decision_view(
                    board,
                    seat,
                    ("defg", seat, player.tiles_cannot_be_thrown),
                    tuple(moves),
                    previous,
                )[0]
                if not any(c.tiles == (tile,) for c in view.choices):
                    raise ValueError("recorded illegal discard")
                y = op.discard_targets(
                    board,
                    view,
                    points=True,
                    public_players=True,
                    calls=True,
                    opponent_tiles=True,
                    rank_changes=True,
                    turn_forecasts=True,
                )
                # The action and its actual response are labels only.
                call = np.zeros(3, dtype=np.float32)
                for future in row["first"][i + 1 :]:
                    if future[0] in ("reach", "dora"):
                        continue
                    if future[0] == "n" and future[1] in ("chi", "pon", "daiminkan"):
                        call[(future[2] - seat) % 4 - 1] = 1
                    break
                return view, y, view.hand.index(tile), call
            if pending:
                board.process_reach(pending)
                pending = None
        getattr(board, "process_" + tag)(event)
        if move:
            moves.append(move)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    if extra or any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    ):
        raise ValueError("missing observer weights")
    return policy.requires_grad_(False), ck["variant"]


def examples(rows, policy):
    for i, row in enumerate(rows):
        # Phase is scheduled independently of the deal and future results.
        decision = snapshot(row, 12 + (i * 17) % 49)
        if decision is not None:
            view, y, slot, call = decision
            yield policy.encode(view), y, slot, call


def score(policy, batch, metrics, *, extended=False):
    records, truth, slots, calls = zip(*batch, strict=True)
    y = torch.as_tensor(np.stack(truth))[:, :3]
    ready = y[..., 0]
    w = y[..., 1:35]
    ron = y[..., 35 : op.SCORE_START]
    safe = torch.as_tensor(np.stack([o.safety.T for o in records])) != 0
    for mode, values in metrics.items():
        obs = records if mode == "correct" else [past((o,), mode)[0] for o in records]
        inputs = policy._inputs(obs)
        z, _, counts, seat, _ = policy(inputs, observer_only=True)
        prob = z[..., 0].sigmoid()
        values.add(
            "tenpai_no_riichi", ready, prob, (ready >= 0) & (inputs[0][:, 5:8] == 0)
        )
        values.add("wait", w, z[..., 1:35].sigmoid(), (w >= 0) & (y[..., op.SAFE] == 0))
        values.add(
            "ron_ready",
            ron,
            prob[..., None] * z[..., 35 : op.SCORE_START].sigmoid(),
            (ron >= 0) & ~safe,
        )
        p = discard_calls.probabilities(z[..., -discard_calls.SIZE :])
        p = p[torch.arange(len(batch)), torch.tensor(slots)].reshape(-1, 3, 3).sum(-1)
        values.add(
            "called", torch.as_tensor(np.stack(calls)), p, inputs[0][:, 5:8] == 0
        )
        if extended:
            held = y[..., op.COUNT_START : op.ROUTE_START]
            values.add(
                "held", held > 0, 1 - counts[:, 1:].softmax(-1)[..., 0], held >= 0
            )
            amount = (
                torch.nn.functional.softplus(z[..., op.SCORE_START : op.CALL_START])
                * 8000
            )
            values.error(
                "ron_payment_mae",
                y[..., op.SCORE_START : op.CALL_START].float() * 100,
                amount,
                ron > 0,
            )
            # One decision per round. Snapshot has no first-tenpai timestamp.
            # Shape labels use hidden counts only after predictions are complete.
            shape, valid = wp.seat_targets(
                seat._replace(whole_logits=None), truth, op.COUNT_START
            )
            active = valid[:, 1:].any(-1)
            flags = shape[:, 1:].amax(-2)
            for i, name in enumerate(wp.SHAPES):
                values.add(
                    "shape." + name,
                    flags[..., i],
                    seat.whole_logits[:, 1:, i].sigmoid(),
                    active,
                )
            suji = wp.POSITIONS.index("full_suji")
            possible = (
                wp.unpack(seat.river_codes[:, 1:], torch.float32)[..., wp.S + suji]
                .bool()
                .any(-1)
            )
            values.add(
                "full_suji_possible",
                flags[..., wp.S + suji],
                seat.position_logits[:, 1:, suji].sigmoid(),
                active & possible,
            )


@torch.inference_mode()
def style_probe(path, checkpoint, *, limit):
    """One scheduled draw per round on the disjoint player evaluation split."""
    policy, variant = load(checkpoint)
    if variant != "wn" or path.name != "test.jsonl.gz":
        raise ValueError("expected WN and the held-out style archive")
    metrics = {mode: Metrics() for mode in ("correct", "clear", "rotate")}
    batch = []
    matches = rounds = n = 0
    users = set()
    with gzip.open(path, "rt") as f:
        for line in islice(f, limit):
            row = json.loads(line)
            if not row.get("probe_only"):
                raise ValueError("expected diagnostic sample")
            matches += 1
            users.update(row["users"])
            # Frozen before the match. Keep the observer's own past fixed.
            prior = [h[:WINDOW] for h in row["previous"]]
            for events in row["rounds"]:
                scheduled = 12 + (rounds * 17) % 49
                rounds += 1
                sample = snapshot(
                    dict(game_type=169, first=events, history=prior), scheduled
                )
                if sample is None:
                    continue
                view, labels, slot, call = sample
                batch.append((policy.encode(view), labels, slot, call))
                n += 1
                if len(batch) == 32:
                    score(policy, batch, metrics, extended=True)
                    batch.clear()
    if batch:
        score(policy, batch, metrics, extended=True)
    return dict(
        variant=variant,
        matches=matches,
        roster=len(users),
        rounds=rounds,
        decisions=n,
        window=WINDOW,
        scores={k: v.report() for k, v in metrics.items()},
    )


@torch.inference_mode()
def probe(path, checkpoint, *, limit=512):
    if limit < 1:
        raise ValueError("expected a positive match limit")
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in islice(f, limit)]
    if not rows or not all(
        r.get("format") == FORMAT and r.get("evaluation_only") for r in rows
    ):
        raise ValueError("expected a Tenhou evaluation archive")
    policy, variant = load(checkpoint)
    metrics = {mode: Metrics() for mode in ("correct", "clear", "rotate")}
    pool = [r for r in rows if min(map(len, r["history"])) >= 4]
    matches = pool
    n = 0
    batch = []
    for row in examples(matches, policy):
        batch.append(row)
        n += 1
        if len(batch) == 32:
            score(policy, batch, metrics)
            batch.clear()
    if batch:
        score(policy, batch, metrics)
    return dict(
        variant=variant,
        matches=len(rows),
        sampled=len(matches),
        seats_with_128=sum(s[0] == 128 for r in matches for s in r["past_counts"]),
        decisions=n,
        behavior=forecast_behavior(rows),
        scores={k: v.report() for k, v in metrics.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--style-test", action="store_true")
    args = vars(parser.parse_args())
    evaluate = style_probe if args.pop("style_test") else probe
    print(json.dumps(evaluate(**args), indent=2, allow_nan=False))
