"""Joint WN and history training on scheduled Tenhou discards, for diagnostics only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.mahjong_history_archive import read_game
from experiments.mahjong_observer_eval import Metrics
from experiments.mahjong_style_pretrain import (
    Matches,
    StylePrior,
    rate,
    select_games,
    tensors,
)
from experiments.mahjong_style_prior import groups
from experiments.mahjong_style_targets import TASKS
from experiments.mahjong_tenhou_archive import hands, public_events
from experiments.mahjong_tenhou_probe import load, snapshot
from vlm_rl.envs.mahjong import discard_calls
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.hands import waits
from vlm_rl.envs.mahjong.history import EMPTY
from vlm_rl.envs.mahjong.history_encoder import SeatStyle, StyleCondition
from vlm_rl.envs.mahjong.policy import encode
from vlm_rl.envs.mahjong.response_decoder import expand_events
from vlm_rl.envs.mahjong.turn_forecast import ENDED, HORIZON


def light_input(view):
    # Discard-only snapshots: the four seat rivers are the only wait codes read.
    obs = encode(
        view,
        opponent_history=True,
        public_players=True,
        riichi_context=True,
        tile_safety=True,
    )
    codes = []
    for i in range(4):
        seat = view.seats[(view.seat + i) % 4]
        n = (
            seat.reach_discards.index(True) + 1
            if any(seat.reach_discards)
            else len(seat.discards)
        )
        declaration = seat.discards[n - 1] // 4 if seat.reached else -1
        codes.append(
            wp.river_codes(frozenset(t // 4 for t in seat.discards[:n]), declaration)
        )
    return (
        obs.state,
        expand_events(obs.tokens, view.history),
        obs.previous,
        obs.riichi,
        np.asarray(codes, np.int16),
        obs.safety,
    )


def future(events, view, labels, slot, call):
    """Fill the executed response and the rivals' next three post-discard labels."""
    order = [(view.seat + i) % 4 for i in (1, 2, 3)]
    post = {s: [] for s in order}
    owned = [list(r) for r in events[0][3]]
    moves = 0
    _, target = discard_calls.begin(labels, view.seat, slot)
    for event, move in public_events(events):
        if event[0] == "tuvw":
            owned[event[1]].append(event[2])
        if move is None:
            continue
        s = move.seat
        if moves == len(view.history) + 1 and move.kind in discard_calls.CALLS:
            target[order.index(s), discard_calls.CALLS.index(move.kind)] = 1
        for tile in (
            move.tiles[-1:]
            if move.kind == "chakan"
            else [t for j, t in enumerate(move.tiles) if j != move.called]
        ):
            owned[s].remove(tile)
        if (
            moves > len(view.history)
            and s in post
            and move.kind in ("riichi", "discard")
            and len(post[s]) < HORIZON
        ):
            counts = np.bincount([t // 4 for t in owned[s]], minlength=34)
            post[s].append(int(bool(waits(counts))))
        moves += 1
    if not np.array_equal(target.sum(1), call):
        raise ValueError("wrong response boundary")
    for i, s in enumerate(order):
        labels[i, op.TURNS] = post[s] + [ENDED] * (HORIZON - len(post[s]))


def decisions(src, key, stride):
    for hand_index, events in enumerate(hands(read_game(src, key))):
        if hand_index % stride != key % stride:
            continue
        offset = 12 + (key + 17 * hand_index) % 49
        sample = snapshot({"game_type": 169, "first": events, "history": EMPTY}, offset)
        if sample is not None:
            view, y, slot, call = sample
            future(events, view, y, slot, call)
            yield light_input(view), y, view.seat, slot, call


def stack(records):
    return tuple(
        pad_sequence([torch.from_numpy(r) for r in rows], batch_first=True)
        if i == 1
        else torch.from_numpy(np.stack(rows))
        for i, rows in enumerate(zip(*records, strict=True))
    )


def batches(data, rows, directory, stride):
    selected = set(rows // 4)
    with (directory / "games.bin").open("rb") as src:
        for i in range(len(data.paths)):
            x, base = data.read(i)
            batch = []
            which = []
            for j, key in enumerate(x["keys"]):
                if base // 4 + j not in selected:
                    continue
                for obs, y, s, slot, call in decisions(src, int(key), stride):
                    batch.append(
                        (obs, y, len(which) + ((s + np.arange(4)) % 4), slot, call)
                    )
                which.extend(range(4 * j, 4 * j + 4))
            if batch:
                yield i, np.array(which), batch


def inputs(batch):
    obs, labels, indices, slots, calls = zip(*batch, strict=True)
    return (
        stack(obs),
        labels,
        torch.from_numpy(np.stack(indices)),
        torch.tensor(slots),
        torch.from_numpy(np.stack(calls)),
    )


def predictions(policy, adapter, z, chunk, mode):
    obs, labels, indices, slots, calls = inputs(chunk)
    cond = None
    if mode != "none":
        profiles = z[indices]
        # Never exchange an opponent with the observer. There is no personal
        # adjustment to the public self estimate in this test.
        others = profiles[:, 1:]
        if mode == "swap":
            others = others.roll(1, 1)
        cond = StyleCondition(
            adapter, torch.cat((torch.zeros_like(profiles[:, :1]), others), 1)
        )
    return policy.discard_observers(*obs, seat_memory=cond), obs, labels, slots, calls


def metrics(m, out):
    (pred, _, counts, _), obs, labels, slots, calls = out
    y = torch.from_numpy(np.stack(labels))[:, :3]
    active = obs[0][:, 5:8] == 0
    m.add("tenpai", y[..., 0], pred[..., 0].sigmoid(), active)
    wait = y[..., 1:35]
    m.add("wait", wait, pred[..., 1:35].sigmoid(), (wait >= 0) & (y[..., op.SAFE] == 0))
    held = y[..., op.COUNT_START : op.ROUTE_START]
    m.add("held", held > 0, 1 - counts[:, 1:].softmax(-1)[..., 0], held >= 0)
    ron = y[..., 35 : op.SCORE_START]
    m.add(
        "ron_ready",
        ron,
        pred[..., 35 : op.SCORE_START].sigmoid(),
        (ron >= 0) & (obs[-1].transpose(1, 2) == 0),
    )
    turns = op.turn_distribution(pred)
    for j in range(HORIZON):
        t = y[..., op.TURNS][..., j]
        m.add(f"ready_{j + 1}", t, turns[..., j, 1], (t >= 0) & (t != ENDED) & active)
    p = discard_calls.probabilities(pred[..., -discard_calls.SIZE :])
    actual = p[torch.arange(len(y)), slots].reshape(-1, 3, 3).sum(-1)
    m.add("called", calls, actual, active)


def run(
    directory,
    checkpoint,
    prior,
    output,
    mode,
    seed,
    epochs,
    threads,
    stride,
    limit,
):
    if stride < 1 or epochs < 1:
        raise ValueError("positive stride and epochs required")
    torch.set_num_threads(threads)
    start = time.monotonic()
    policy, variant = load(checkpoint)
    if variant != "wn":
        raise ValueError("requires WN")
    for name in ("public_state", "public_inputs", "public_encoder", "opponents"):
        getattr(policy, name).requires_grad_(True)
    ck = torch.load(prior, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if not cfg["probe_only"] or ck["tasks"] != TASKS:
        raise ValueError("wrong pretraining source")
    splits, meta = groups(directory)
    if meta["window"] != cfg["window"]:
        raise ValueError("window mismatch")
    train, test = [
        Matches(directory, s, splits[s], meta["window"]) for s in ("fit", "test")
    ]
    rows = select_games(len(train.keys), cfg["matches"])
    if not torch.equal(rate(train.counts[rows]), ck["model"]["base"]):
        raise ValueError("pretraining roster does not match this training split")
    if limit:
        rows = rows[: 4 * limit]
    torch.manual_seed(seed)
    encoder = StylePrior(ck["model"]["base"], cfg["window"])
    if mode == "warm":
        encoder.load_state_dict(ck["model"])
    # The rough future-match head is discarded for the situation-specific loss.
    encoder.readout.requires_grad_(False)
    adapter = SeatStyle(policy.public_state.out_features, encoder.project.out_features)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in policy.parameters() if p.requires_grad],
                "lr": 0.00005,
            },
            {
                "params": [p for p in encoder.parameters() if p.requires_grad],
                "lr": 0.0001,
            },
            {"params": adapter.parameters(), "lr": 0.001},
        ]
    )
    batches_fit = list(batches(train, rows, directory, stride))
    print(
        "fit",
        sum(len(b) for _, _, b in batches_fit),
        time.monotonic() - start,
        flush=True,
    )
    rng = np.random.default_rng(seed)
    before = encoder.history.face.weight.detach().clone()
    wn_before = policy.public_state.weight.detach().clone()
    for epoch in range(epochs):
        policy.train()
        encoder.train()
        for j, i in enumerate(rng.permutation(len(batches_fit))):
            file, which, batch = batches_fit[i]
            x, _ = train.read(file)
            opt.zero_grad(set_to_none=True)
            z = (
                encoder(*tensors(x, train.window, None, None, which))[0]
                if mode != "none"
                else None
            )
            # One history encoding per seat per table, even for many decisions.
            losses = []
            for offset in range(0, len(batch), 32):
                chunk = batch[offset : offset + 32]
                (a, p, c, seat), _, y, *_ = predictions(policy, adapter, z, chunk, mode)
                parts = op.losses(a, y, public_logits=p, count_logits=c, profiles=seat)
                losses.append(
                    sum(parts.values()) / len(parts) * len(chunk) / len(batch)
                )
            loss = sum(losses)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]],
                1,
                error_if_nonfinite=True,
            )
            opt.step()
            if j % 30 == 0:
                print(
                    "train",
                    epoch,
                    j,
                    float(loss.detach()),
                    time.monotonic() - start,
                    flush=True,
                )
    fit_seconds = time.monotonic() - start
    policy.eval()
    encoder.eval()
    scores = {
        m: Metrics()
        for m in (("correct", "swap", "none") if mode != "none" else ("none",))
    }
    test_decisions = 0
    with torch.no_grad():
        for file, which, batch in batches(
            test,
            np.arange(4 * limit if limit else len(test.ids)),
            directory,
            stride,
        ):
            test_decisions += len(batch)
            x, _ = test.read(file)
            z = None
            if mode != "none":
                z = torch.cat(
                    [
                        encoder(*tensors(x, test.window, None, None, c))[0]
                        for c in np.array_split(which, max(1, len(which) // 16))
                    ]
                )
            for offset in range(0, len(batch), 32):
                for key, m in scores.items():
                    metrics(
                        m,
                        predictions(
                            policy, adapter, z, batch[offset : offset + 32], key
                        ),
                    )
    result = {
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "probe_only": True,
        "prior": cfg,
        "train_games": len(rows) // 4,
        "train_decisions": sum(len(b) for _, _, b in batches_fit),
        "test_games": limit or len(test.keys),
        "test_decisions": test_decisions,
        "stride": stride,
        "history_update_norm": (before - encoder.history.face.weight.detach())
        .norm()
        .item(),
        "public_update_norm": (wn_before - policy.public_state.weight.detach())
        .norm()
        .item(),
        "fit_seconds": fit_seconds,
        "seconds": time.monotonic() - start,
        "metrics": {k: v.report() for k, v in scores.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    torch.save(
        {
            "probe_only": True,
            "mode": mode,
            "style": encoder.state_dict(),
            "adapter": adapter.state_dict(),
            "observers": {
                k: p.detach() for k, p in policy.named_parameters() if p.requires_grad
            },
        },
        output.with_suffix(".pt"),
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "checkpoint", "prior", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=("warm", "scratch", "none"), default="warm")
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    run(**vars(p.parse_args()))
