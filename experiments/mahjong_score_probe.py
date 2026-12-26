"""Score settled opponent wins from a mid-hand view, grouped by paired wall seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import score_forecast as sf
from vlm_rl.envs.mahjong.policy import KINDS, PAD_HAND


@torch.inference_mode()
def collect(p, files, threshold):
    rows = []
    for path in files:
        game = json.loads(path.read_bytes())
        match = game["match"]
        seed, side = match["seed"], match["ppo"][0]
        table = Table((), seed, 169)
        sampled = set()

        def inspect(t, move, sampled=sampled, side=side, seed=seed, match=match):
            if t.turn % 2 != side or move["forced"] or t.choices[0].kind != "discard":
                return
            v = t.observation
            key = (move["deal"], t.turn)
            if v.remaining > threshold or key in sampled:
                return
            sampled.add(key)
            # Sample time and viewpoint are independent of the ultimate winner.
            for win in match["rounds"][move["deal"]]["wins"]:
                if win["seat"] != t.turn:
                    rows.append(
                        (
                            p.encode(v),
                            (win["seat"] - t.turn - 1) % 4,
                            sf.target(win),
                            seed,
                        )
                    )

        result = play_match(
            table,
            seed,
            side,
            game["moves"],
            None,
            None,
            inspect_move=inspect,
            candidate="ppo",
        )
        if json.loads(json.dumps(result, default=int)) != match:
            raise ValueError(f"mismatch in {path}")
    chunks = []
    memory = []

    def capture(module, args):
        memory.append(args[0][:, 1:])

    hook = p.player_forecast.register_forward_pre_hook(capture)
    try:
        for i in range(0, len(rows), 64):
            enc, seat, y, seeds = zip(*rows[i : i + 64], strict=True)
            x = p._inputs(enc)
            p(x, actor_only=True)
            index = (range(len(enc)), list(seat))
            fixed, opened = [v[index] for v in sf.visible_fu(x[1][:, PAD_HAND:], KINDS)]
            dealer = x[0][:, 9:12][index]
            chunks.append(
                {
                    "state": memory.pop()[index].numpy(),
                    "fixed": fixed.numpy(),
                    "dealer": dealer.numpy(),
                    "opened": opened.numpy(),
                    "riichi": x[0][:, 5:8][index].numpy(),
                    "labels": np.array(y),
                    "seeds": np.array(seeds),
                }
            )
    finally:
        hook.remove()
    return {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


def probe(x, targets, train):
    """Matched linear readouts, fitted on training seeds only."""
    x0 = x
    x = torch.as_tensor(x, dtype=torch.float64)
    x = (x - x[train].mean(0)) / x[train].std(0, unbiased=False).clamp_min(1e-5)
    labels = torch.as_tensor(targets[train])
    y = labels[:, 2].double() / 8000
    classes = (13, len(sf.FU), len(sf.POINTS), len(sf.LIMITS), 1, 1)
    w = x.new_zeros((x.size(1) + 1, sum(classes)), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=120, line_search_fn="strong_wolfe")

    def pred(ix):
        return (x[ix] @ w[1:] + w[0]).split(classes, -1)

    point_targets = sf.point_distribution(labels[:, 2])
    mix_targets = (labels[:, 3:] / x.new_tensor(sf.LIMITS)).clamp_max(1)
    lower = np.maximum(20 + x0[:, -4], 30 * x0[:, -2])
    impossible = torch.as_tensor(np.array(sf.FU) < lower[:, None])

    def loss():
        opt.zero_grad()
        han, fu, points, contribution, raw, log = pred(train)
        fu = fu.masked_fill(impossible[train], -1e4)
        terms = (
            F.cross_entropy(han, labels[:, 0] - 1)
            + F.cross_entropy(fu, labels[:, 1], ignore_index=-1)
            - (point_targets * points.log_softmax(-1)).sum(-1).mean()
            + F.binary_cross_entropy_with_logits(
                contribution, mix_targets, reduction="none"
            )
            .sum(-1)
            .mean()
            + F.mse_loss(raw[:, 0], y)
            + F.mse_loss(log[:, 0], y.log())
            + 0.02 * w[1:].square().sum()
        )
        terms.backward()
        return terms

    opt.step(loss)
    with torch.no_grad():
        han, fu, points, contribution, raw, log = pred(~train)
        smear = (y.log() - pred(train)[-1][:, 0]).exp().mean()
        mix = (contribution.sigmoid() * x.new_tensor(sf.LIMITS)).sum(1)
        fu = fu.masked_fill(impossible[~train], -1e4).softmax(-1)
        freq = labels[:, 1][labels[:, 1] >= 0].bincount(minlength=len(sf.FU)).double()
        prior = (freq / freq.sum()).expand_as(fu)
        status = x0[:, -2:].astype(int) @ [1, 2]
        simple = prior.clone()
        for group in np.unique(status):
            selected = (status == group) & train & (targets[:, 1] >= 0)
            if selected.any():
                simple[status[~train] == group] = torch.tensor(
                    np.bincount(targets[selected, 1], minlength=len(sf.FU))
                    / selected.sum()
                )

        return {
            "han": han.softmax(-1) @ x.new_tensor(range(1, 14)),
            "weighted": mix.clamp(1, 13),
            "fu": fu,
            "fu_prior": prior,
            "fu_open_riichi": simple,
            "points": points.softmax(-1) @ x.new_tensor(sf.POINTS),
            "raw": raw[:, 0].clamp_min(0.125) * 8000,
            "log": log[:, 0].exp() * 8000,
            "log_mean": log[:, 0].exp() * 8000 * smear,
            "mean": torch.full_like(log[:, 0], y.mean() * 8000),
        }


def compare(data):
    labels = data["labels"]
    fixed = data["fixed"]
    seats = data["state"]
    folds = np.unique(data["seeds"], return_inverse=True)[1] % 5
    x = np.column_stack((seats, fixed, data["dealer"], data["opened"], data["riichi"]))
    cols = {}
    for k in range(5):
        pred = probe(x, labels, folds != k)
        for name, v in pred.items():
            cols.setdefault(name, np.zeros((len(labels), *v.shape[1:])))[folds == k] = (
                v.numpy()
            )
    results = {}
    for name, p in cols.items():
        if name.startswith("fu"):
            mask = labels[:, 1] >= 0
            y = labels[mask, 1]
            results[name] = {
                "accuracy": float((y == p[mask].argmax(-1)).mean()),
                "brier": float(((p[mask] - np.eye(len(sf.FU))[y]) ** 2).sum(-1).mean()),
            }
        else:
            y = labels[:, 0 if name in ("han", "weighted") else 2]
            results[name] = {
                "mae": float(abs(y - p).mean()),
                "rmse": float(np.sqrt(((y - p) ** 2).mean())),
                "observed": float(y.mean()),
                "predicted": float(p.mean()),
            }
    return {
        "views": len(labels),
        "paired_seeds": len(np.unique(data["seeds"])),
        "scores": results,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--threshold", type=int, default=50)
    args = ap.parse_args()
    torch.set_num_threads(1)
    files = sorted(args.folder.glob("*-[01].json"))
    print(
        json.dumps(
            compare(collect(load(args.checkpoint), files, args.threshold)), indent=2
        )
    )
