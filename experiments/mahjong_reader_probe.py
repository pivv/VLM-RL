"""Observer-only comparison on two temporally separate compact WH replay windows."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_aux_replay import expand
from experiments.mahjong_mixed import load
from experiments.mahjong_own_forecast import score
from experiments.mahjong_replay_pages import packed_state
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import placement, rank_risk
from vlm_rl.envs.mahjong.policy import KINDS, PAD_HAND, _tile_embeddings, tc


def replay(path, n, seed, exclude=()):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not data["config"].get("normal_only_predictors"):
        raise ValueError("need natural replay")
    packed = packed_state(data["aux_replay"], Path(path).parent)
    blobs = packed["packed"].numpy()
    limits = np.r_[0, packed["packed_lengths"].numpy().cumsum()]
    seen = set(exclude)
    rows = []
    for i in np.random.default_rng(seed).permutation(len(limits) - 1):
        blob = blobs[limits[i] : limits[i + 1]].tobytes()
        if blob in seen:
            continue
        seen.add(blob)
        row = expand(blob)
        if row.defense is not None:
            rows.append(row)
            if len(rows) == n:
                break
    if len(rows) != n:
        raise ValueError("need more distinct replay")
    return rows, seen


def safety(events):
    # Same public rules as face_safety. Rows here are expanded melds.
    discard = KINDS.index("discard")
    riichi = KINDS.index("riichi")
    move = events[:, :, 0]
    target = events.new_tensor([1, 2, 3, 0])[None, :, None]
    seat = events[:, None, :, 5] == target
    turn = (events[:, None, :, 6] > 0) & seat
    ix = torch.arange(events.size(1))[None, None]
    last = (ix * turn).amax(2, keepdim=True)
    declared = (ix * (seat & (move[:, None] == riichi))).amax(2, keepdim=True)
    thrown = ((move == discard) | (move == riichi))[:, None]
    valid = thrown & (seat | (ix > last) | ((declared > 0) & (ix > declared)))
    return (
        events.new_zeros(len(events), 4, 34).scatter_add_(
            2, ((events[:, None, :, 1] - 1) % 34).expand(-1, 4, -1), valid.long()
        )
        > 0
    )


def predict(p, rows):
    # Use only the public network and private tile reader, never run PPO.
    state, t, _, _, _, prev, flags, _, _, safe, *_ = p._inputs([r.obs for r in rows])
    h = tc.summarize(
        _tile_embeddings(p.public_inputs, t[:, :PAD_HAND]), t[:, :PAD_HAND, 0] == 0
    )
    public, facts = p._public_memory(state, t, details=True, previous=prev, flags=flags)
    players = p.opponents.public_queries(state, t, public, prev, flags)
    context = rank_risk.context(
        state, placement.overtake_thresholds(state, p.defense_ladder)
    )
    z, *_, counts, pub = p.opponents(
        state,
        t,
        h,
        KINDS.index("discard"),
        KINDS.index("riichi"),
        public=players,
        tile_inputs=(public, facts, p.public_inputs.face),
        safety=safe,
        rank_context=context,
    )
    return z, counts, pub, safety(t)


@torch.no_grad()
def metrics(p, rows):
    chunks = [predict(p, rows[i : i + 64]) for i in range(0, len(rows), 64)]
    z, c, _, safe = [torch.cat(col) for col in zip(*chunks, strict=True)]
    y = torch.tensor(np.stack([r.defense[:3] for r in rows]))
    active = torch.tensor(np.stack([r.obs.state[5:8] == 0 for r in rows]))
    wait = y[:, :, 1:35].masked_fill(safe[:, :3], 0)
    ready = active & (y[..., 0] == 1) & (wait == 1).any(-1)
    pred = z[..., 1:35].masked_fill(safe[:, :3], -torch.inf)
    top = wait.gather(2, pred.topk(5, dim=2).indices)[ready]
    held = y[..., op.COUNT_START : op.ROUTE_START]
    n = held.sum(-1)
    mass = 1 - c[:, 1:].softmax(-1)[..., 0]
    a, b = [0, 0, 1], [1, 2, 2]
    mask = ((n[:, a] == n[:, b]) & active[:, a] & active[:, b])[:, :, None] & (
        (held[:, a] > 0) != (held[:, b] > 0)
    )
    sign = ((mass[:, a] - mass[:, b]) * (held[:, a] - held[:, b]))[mask]
    ron = y[..., 35:49]
    risk = z[..., 35:49]
    allowed = torch.tensor(np.stack([r.obs.safety.T == 0 for r in rows]))
    pairs = ((ron == 1) & allowed)[..., None] & ((ron == 0) & allowed)[:, :, None, :]
    order = (risk[..., None] - risk[:, :, None, :]).sign()
    size = pairs.sum((-1, -2))
    auc = (order * pairs).sum((-1, -2)) / size.clamp_min(1) * 0.5 + 0.5
    return {
        "ready": score(y[..., 0][active].numpy(), z[..., 0].sigmoid()[active].numpy()),
        "waits": len(top),
        "top1": float(top[:, 0].float().mean()),
        "top5": float(top.any(-1).float().mean()),
        "holders": len(sign),
        "holder_accuracy": float(0.5 + 0.5 * sign.sign().mean()),
        "risk_sets": int((size > 0).sum()),
        "risk_auc": float(auc[size > 0].mean()),
    }


def compare(args):
    if args.train.parent != args.test.parent or args.train.name >= args.test.name:
        raise ValueError("expected a later checkpoint from the same run")
    train, seen = replay(args.train, args.rows, args.seed)
    test, _ = replay(args.test, args.test_rows, args.seed + 1, seen)
    base = load(args.train)
    if base.wait_profiles or not base.table_context:
        raise ValueError("expected WH")
    result = {
        "training": str(args.train),
        "validation": str(args.test),
        "rows": len(train),
        "test_rows": len(test),
        "seed": args.seed,
    }
    for early in (False, True):
        p = deepcopy(base)
        head = p.opponents
        head.tiles.early_hand = early
        modules = [
            head.tiles.read,
            head.tiles.private_read,
            head.tiles.count,
            head.tiles.adjust,
            head.ron,
            head.ready_wait,
            head.wait_evidence,
        ]
        params = [x.requires_grad_(True) for m in modules for x in m.parameters()]
        opt = torch.optim.Adam(params, lr=0.0003)
        name = "early" if early else "late"
        result[name] = [metrics(p, test)]
        print(name, 0, result[name][0], flush=True)
        rng = np.random.default_rng(args.seed)
        for epoch in range(args.epochs):
            start = perf_counter()
            ix = rng.permutation(len(train))
            for i in range(0, len(train), 64):
                rows = [train[k] for k in ix[i : i + 64]]
                z, c, pub, safe = predict(p, rows)
                terms = op.losses(
                    z,
                    [r.defense for r in rows],
                    public_logits=pub,
                    count_logits=c,
                    safe_faces=safe,
                )
                loss = sum(
                    terms[k]
                    for k in (
                        "tenpai",
                        "wait",
                        "public_tenpai",
                        "public_wait",
                        "ron",
                        "concealed_counts",
                        "holder_pair",
                        "wait_pair",
                    )
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
            cost = perf_counter() - start
            data = metrics(p, test)
            result[name].append(dict(data, seconds=cost))
            print(name, epoch + 1, data, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--test-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1222)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = compare(args)
    if args.out:
        args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
