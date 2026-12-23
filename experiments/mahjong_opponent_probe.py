"""Read-only probes for the frozen PPO. Hidden hands supply labels only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import KINDS


def labels(table, tiles):
    """Test legal ron offers at this instant, without sampling opponents' actions."""
    board, me = table.board, table.turn
    others = [(me + i) % 4 for i in (1, 2, 3)]
    ready = [board.check_player_is_tenpai(p) for p in others]
    eligible = [
        p
        for p in others
        if not board.players[p].is_furiten and not board.players[p].is_temp_furiten
    ]
    danger = [
        any(board.compute_agari_availables(p, me, tile, "ron") for p in eligible)
        for tile in tiles
    ]
    return ready, danger


def examples(t, row, policy):
    """One structural tenpai label per unannounced seat, one ron label per face."""
    obs = t.observation
    tiles = {}
    for c in obs.choices:
        if c.kind == "discard":
            tiles.setdefault(c.tiles[0] // 4, c.tiles[0])
    encoded = policy.encode(obs)
    player, tile = [], []
    seats = [(obs.seat + d) % 4 for d in (1, 2, 3)]
    others = [obs.seats[p] for p in seats]
    # Cheap, observable comparison features. No hand labels used in construction.
    for p, seat in zip(seats, others, strict=True):
        player.append(
            [obs.remaining, len(seat.discards), len(seat.melds), p == obs.dealer]
        )
    discarded = [{x // 4 for x in seat.discards} for seat in others]
    for face in tiles:
        tile.append(
            [
                face >= 27,
                min(face % 9, 8 - face % 9) if face < 27 else 0,
                encoded.state[54 + face],
                sum(face in pile for pile in discarded),
                sum(
                    s.reached and face not in pile
                    for s, pile in zip(others, discarded, strict=True)
                ),
            ]
        )
    ready, danger = labels(t, tiles.values())
    chosen = obs.choices[row["index"]].tiles[0] // 4
    ids = [obs.hand.index(x) + 1 for x in tiles.values()]
    targets = np.zeros((3, 34), dtype=np.float32)
    for j, p in enumerate(seats):
        targets[j, list(t.board.players[p].waiting_type)] = 1
    return (
        encoded,
        player,
        tile,
        ready,
        danger,
        list(tiles).index(chosen),
        ids,
        list(tiles),
        targets,
    )


def seat_history(encoded, h, relative):
    """Read only moves made by this seat. Keep the count signal by summing."""
    tokens = encoded.tokens
    mask = (tokens[:, 6] > 0) & (tokens[:, 5] == relative)
    return h[1 : 1 + len(tokens)][mask].sum(0)


@torch.inference_mode()
def collect(folder, policy, cfg, split, legacy=False, candidates=None):
    # A forward hook captures the actual layer output, before the actor/critic heads.
    output = []
    hook = policy.encoder.register_forward_hook(lambda _m, _args, h: output.append(h))
    seats, faces, waits = [], [], []
    candidates = candidates or {}
    baseline = {
        name: {"legal_ron": [], "unannounced_tenpai": [], "waits": []}
        for name in ([*candidates, "legacy"] if legacy else candidates)
    }
    decision = 0
    for i in range(cfg["pairs"]):
        seed = cfg["start"] + i
        for parity in (0, 1):
            record = json.loads((folder / f"{seed}-{parity}.json").read_bytes())
            rows = []
            steps = []
            for step, move in enumerate(record["moves"]):
                move["step"] = step

            def inspect(t, row, parity=parity, rows=rows, steps=steps):
                if (
                    t.turn % 2 == parity
                    and not row["forced"]
                    and t.choices[0].kind == "discard"
                ):
                    rows.append((*examples(t, row, policy), t.observation))
                    steps.append(row["step"])

            replay = play_match(
                Table((), seed, 169),
                seed,
                parity,
                record["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(replay, default=int)) != record["match"]:
                raise ValueError("replay mismatch")
            predicted = None
            if legacy and i >= split:
                from experiments.mahjong_legacy_probe import paths

                game, path = paths(folder, seed, parity)
                with np.load(path) as cache:
                    if cache["game"].item() != hashlib.sha256(
                        game.read_bytes()
                    ).hexdigest() or not np.array_equal(cache["steps"], steps):
                        raise ValueError("stale predictions")
                    predicted = cache["pred"]
                    if predicted.shape != (len(rows), 3, 35):
                        raise ValueError("wrong prediction dimensions")
            for start in range(0, len(rows), 64):
                chunk = rows[start : start + 64]
                _, values = policy(policy._inputs([x[0] for x in chunk]))
                h = output.pop().numpy()
                aux = {}
                if i >= split:
                    for name, candidate in candidates.items():
                        _, _, logits = candidate(
                            candidate._inputs([x[-1] for x in chunk]), predictions=True
                        )
                        aux[name] = logits.sigmoid().numpy()
                for k, (
                    ob,
                    players,
                    tiles,
                    ready,
                    danger,
                    choice,
                    ids,
                    kinds,
                    targets,
                    _,
                ) in enumerate(chunk):
                    decision += 1
                    predictions = {}
                    if predicted is not None:
                        predictions["legacy"] = predicted[start + k]
                    predictions.update((name, p[k]) for name, p in aux.items())
                    for model, prob in predictions.items():
                        # Approximate a union over opponents. Use the same
                        # guaranteed-safe river rule for both predictors.
                        cond = (
                            prob[:, 1:35][:, kinds]
                            if model == "legacy"
                            else prob[:, 35:][:, np.asarray(ids) - 1]
                        )
                        risk = prob[:, 0:1] * cond
                        for r in ob.tokens:
                            if (
                                r[0] in (KINDS.index("discard"), KINDS.index("riichi"))
                                and r[5]
                            ):
                                risk[r[5] - 1, np.asarray(kinds) == (r[1] - 1) % 34] = 0
                        baseline[model]["legal_ron"].extend(
                            1 - np.prod(1 - risk, axis=0)
                        )
                    for j, public in enumerate(players):
                        if ready[j]:
                            waits.append(
                                [
                                    i < split,
                                    ob.state[5 + j],
                                    *targets[j],
                                    *h[k, 0],
                                    *seat_history(ob, h[k], j + 1),
                                ]
                            )
                            for model, prob in predictions.items():
                                baseline[model]["waits"].append(prob[j, 1:35])
                        if not ob.state[5 + j]:  # exclude already declared riichi
                            for model, prob in predictions.items():
                                baseline[model]["unannounced_tenpai"].append(prob[j, 0])
                            seats.append(
                                [
                                    i < split,
                                    j,
                                    ready[j],
                                    values[k].item(),
                                    decision,
                                    *public,
                                    *h[k, 0],
                                    *seat_history(ob, h[k], j + 1),
                                ]
                            )
                    # Compare legal tile kinds within a single decision.
                    for j, public in enumerate(tiles):
                        faces.append(
                            [
                                i < split,
                                j == 0,
                                danger[j],
                                j == choice,
                                *public,
                                *h[k, ids[j]],
                            ]
                        )
    hook.remove()
    return (
        np.asarray(seats),
        np.asarray(faces),
        np.asarray(waits),
        {
            name: {k: np.asarray(v) for k, v in preds.items()}
            for name, preds in baseline.items()
        },
    )


def logistic(x, y, train):
    """A fixed ridge penalty. Fit centering, scaling and weights on training seeds."""
    x = torch.tensor(x, dtype=torch.float64)
    y = torch.tensor(y[train], dtype=x.dtype)
    x = (x - x[train].mean(0)) / x[train].std(0, unbiased=False).clamp_min(1e-6)
    a = x[train]
    w = torch.zeros((a.size(1) + 1, *y.shape[1:]), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            a @ w[1:] + w[0], y, reduction="sum"
        ) / len(a)
        loss = loss + 1e-4 * w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (x[~train] @ w[1:].detach() + w[0].detach()).sigmoid().numpy()


def auc(y, p):
    """Pairwise ranking accuracy with half credit for a tie."""
    neg = np.sort(p[y == 0])
    pos = p[y == 1]
    return float(
        (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean()
        / (2 * len(neg))
    )


def binary_metrics(y, p):
    """Report threshold performance as well as ranking, especially for rare events."""
    y, p = np.asarray(y), np.asarray(p)
    stats = {"candidates": len(y), "positive": int(y.sum())}
    if not len(y):
        return stats
    selected = p >= 0.5
    stats.update(
        brier=float(np.mean((p - y) ** 2)),
        called_positive=int(selected.sum()),
        precision=float(y[selected].mean()) if selected.any() else None,
        recall=float(selected[y == 1].mean()) if y.any() else None,
    )
    if 0 < y.sum() < len(y):
        stats["auc"] = auc(y, p)
    return stats


def wait_metrics(waits, baseline):
    """Predict each of 34 faces only for structurally ready opponents."""
    train = waits[:, 0].astype(bool)
    y = waits[:, 2:36]
    test = y[~train]
    results = {}
    context, history = np.split(waits[:, 36:], 2, axis=1)
    preds = {
        "frequency": np.broadcast_to(y[train].mean(0), test.shape),
        "latent": logistic(context, y, train),
        "seat_history_sum": logistic(history, y, train),
        "context_and_history": logistic(waits[:, 36:], y, train),
    }
    for method, predictions in baseline.items():
        preds[method] = predictions["waits"]
    for name, mask in (
        ("all", np.ones(len(test), dtype=bool)),
        ("unannounced", waits[~train, 1] == 0),
        ("riichi", waits[~train, 1] == 1),
    ):
        if not mask.any():
            continue
        stats = results[name] = {"test": int(mask.sum())}
        for key, prob in preds.items():
            order = np.argsort(-prob[mask], axis=1, kind="stable")
            hits = np.take_along_axis(test[mask], order, axis=1)
            stats[key] = {
                "top1": float(hits[:, 0].mean()),
                "top5": float(hits[:, :5].any(axis=1).mean()),
            }
    return results


def measure(seats, faces, waits, baseline):
    result = {}
    for task, data, offset, width in (
        ("unannounced_tenpai", seats, 5, 4),
        ("legal_ron", faces, 4, 5),
    ):
        train, label = data[:, 0].astype(bool), data[:, 2]
        obs, hidden = data[:, offset : offset + width], data[:, offset + width :]
        y = label[~train]
        stats = result[task] = {"test": len(y), "positive": int(y.sum())}
        tests = {"public": obs, "latent": hidden, "combined": data[:, offset:]}
        if task == "unannounced_tenpai":
            context, by_seat = np.split(hidden, 2, axis=1)
            tests["latent"] = context
            tests["combined"] = np.column_stack((obs, context))
            tests["seat_history_sum"] = by_seat
            tests["critic_scalar"] = data[:, 3:4]
            # Hold time, table, opponent type and absence of riichi fixed.
            # In this experiment PPO's two adjacent opponents are both SL.
            test = data[~train]
            _, left, right = np.intersect1d(
                test[test[:, 1] == 0, 4], test[test[:, 1] == 2, 4], return_indices=True
            )
            left = np.flatnonzero(test[:, 1] == 0)[left]
            right = np.flatnonzero(test[:, 1] == 2)[right]
            one = y[left] != y[right]
            pos = np.where(y[left[one]], left[one], right[one])
            neg = np.where(y[left[one]], right[one], left[one])
            stats["one_adjacent_ready"] = len(pos)
            stats["next_ready"] = int(y[left[one]].sum())
        else:
            starts = np.flatnonzero(data[~train, 1])
            chosen = data[~train, 3]
            groups = [
                i
                for i in np.split(np.arange(len(y)), starts[1:])
                if 0 < y[i].sum() < len(i)
            ]
            stats.update(
                mixed_decisions=len(groups),
                uniform_risk=float(np.mean([y[i].mean() for i in groups])),
                chosen_risk=float(np.mean([y[i] @ chosen[i] for i in groups])),
            )
        tests.update(dict.fromkeys(baseline))
        for name, x in tests.items():
            if name in baseline:
                p = baseline[name][task]
            elif task == "unannounced_tenpai":
                p = np.empty_like(y)
                for j in range(3):  # independent readout per relative seat
                    subset = data[:, 1] == j
                    p[subset[~train]] = logistic(
                        x[subset], label[subset], train[subset]
                    )
            else:
                p = logistic(x, label, train)
            metrics = binary_metrics(y, p)
            if task == "legal_ron":
                metrics["within_decision_auc"] = float(
                    np.mean([auc(y[i], p[i]) for i in groups])
                )
            elif len(pos):
                metrics["adjacent_accuracy"] = float(
                    np.mean((p[pos] > p[neg]) + 0.5 * (p[pos] == p[neg]))
                )
            stats[name] = metrics
    result["waits"] = wait_metrics(waits, baseline)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--train-pairs", type=int, default=35)
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="load predictions from mahjong_legacy_probe",
    )
    ap.add_argument(
        "--candidate",
        type=Path,
        action="append",
        default=[],
        help="PPO checkpoint with opponent heads, repeat for multiple checkpoints",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((args.folder / "config.json").read_bytes())
    if not 0 < args.train_pairs < cfg["pairs"]:
        ap.error("need disjoint training and test pairs")
    checkpoint = Path(cfg["checkpoint"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != cfg["sha256"]:
        ap.error("evaluation checkpoint has changed")
    policy = load(checkpoint)
    candidates = {}
    for path in args.candidate:
        name = "aux_" + path.stem
        if sum(p.stem == path.stem for p in args.candidate) > 1:
            name = path.parent.name + "/" + path.stem
        if name in candidates:
            ap.error("candidate checkpoint names must be distinct")
        candidate = load(path)
        if candidate.opponents is None or (candidate.shape_projection is not None) != (
            policy.shape_projection is not None
        ):
            ap.error("expected opponent heads and matching hand feature settings")
        candidates[name] = candidate
    tables = collect(
        args.folder, policy, cfg, args.train_pairs, args.legacy, candidates
    )
    print(
        json.dumps(
            dict(
                train_pairs=args.train_pairs,
                test_pairs=cfg["pairs"] - args.train_pairs,
                **measure(*tables),
            ),
            indent=2,
            allow_nan=False,
        )
    )
