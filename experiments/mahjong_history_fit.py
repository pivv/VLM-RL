"""Diagnostic-only readouts for the public history encoder. No PPO checkpoints are written."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mahjong_history_data import CONTEXT, GAMES_PER_CHUNK, TASKS, WINDOW
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_style_fit import interval
from vlm_rl.envs.mahjong.history_encoder import MODES, PlayerHistoryEncoder

OUTPUTS = (*TASKS, "wait", "held")
WIDTH = len(TASKS) + 68
SLICES = [
    *(slice(i, i + 1) for i in range(len(TASKS))),
    slice(-68, -34),
    slice(-34, None),
]


def history_rows(bounds, offsets, rotate=False):
    """Shift to another player in the same match at exactly the same round."""
    start, end = bounds.T
    if rotate:
        p = torch.searchsorted(offsets, end.contiguous(), right=True) - 1
        other = p // 4 * 4 + (p + 1) % 4
        end = offsets[other + 1] - (offsets[p + 1] - end)
        start = offsets[other]
    ids = end[:, None] - 1 - torch.arange(WINDOW)
    return ids.masked_fill(ids < start[:, None], -1)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if not data["probe_only"]:
            raise ValueError("requires history diagnostic archive")
        b = SimpleNamespace(
            **{k: torch.from_numpy(data[k]) for k in data.files if k != "probe_only"}
        )
    b.real = history_rows(b.history, b.offsets)
    b.other = history_rows(b.history, b.offsets, True)
    b.labels = b.labels.float()
    return b


class Diagnostic(nn.Module):
    def __init__(self, width=32, layers=2):
        super().__init__()
        self.current = nn.Sequential(
            nn.Linear(CONTEXT, 64), nn.GELU(), nn.Linear(64, width), nn.LayerNorm(width)
        )
        self.base = nn.Linear(width, WIDTH)
        self.past = PlayerHistoryEncoder(width=width, layers=layers, window=WINDOW)
        self.heads = nn.ModuleDict(
            {
                m: nn.Linear(31 if m == "stats" else width, WIDTH, bias=False)
                for m in ("stats", *MODES)
            }
        )
        for layer in self.heads.values():
            nn.init.zeros_(layer.weight)

    def read(self, bank, rows, q, z):
        n = (rows >= 0).sum(-1, keepdim=True)
        stats = self.past.statistics(bank, rows) * n / (n + 4)
        result = {"stats": z + self.heads["stats"](stats)}
        for mode in MODES:
            result[mode] = z + self.heads[mode](self.past(bank, rows, q, mode))
        return result


def loss(logits, y):
    known = y >= 0
    error = (
        F.binary_cross_entropy_with_logits(logits, y.clamp_min(0), reduction="none")
        * known
    )
    # One task per scalar head or 34-face group. No negatives for missing labels.
    return sum(
        error[:, s].sum() / known[:, s].sum().clamp_min(1) for s in SLICES
    ) / len(SLICES)


def fit(net, paths, epochs, seed, base):
    rng = np.random.default_rng(seed)
    for p in net.current.parameters():
        p.requires_grad_(base)
    for p in net.base.parameters():
        p.requires_grad_(base)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003 if base else 0.001)
    for epoch in range(epochs):
        losses = []
        for j in rng.permutation(len(paths)):
            b = load(paths[j])
            q = net.current(b.context)
            z = net.base(q)
            if base:
                objective = loss(z, b.labels)
            else:
                bank = net.past.encode(b.board, b.actions, b.result)
                pred = net.read(bank, b.real, q, z)
                objective = sum(loss(p, b.labels) for p in pred.values()) / len(pred)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(objective.item())
        print(
            "context" if base else "history",
            epoch + 1,
            round(float(np.mean(losses)), 6),
            flush=True,
        )


def compare(labels, predictions, people):
    out = {}
    for task, slice_ in zip(OUTPUTS, SLICES, strict=True):
        known = labels[:, slice_] >= 0
        y = labels[:, slice_][known]
        if not 0 < y.sum() < len(y):
            continue
        ids = np.broadcast_to(people[:, None], known.shape)[known]
        preds = {k: v[:, slice_][known].astype(float) for k, v in predictions.items()}
        err = {k: (p - y) ** 2 for k, p in preds.items()}
        scores = {}
        for k, p in preds.items():
            scores[k] = {
                "auc": round(auc(y, p), 6),
                "brier": round(float(err[k].mean()), 7),
            }
            if k != "empty" and not k.endswith("_swap"):
                for label, ref in (("empty", "empty"), ("swap", k + "_swap")):
                    gap = err[ref] - err[k]
                    scores[k][label] = {
                        "gain": round(float(gap.mean()), 7),
                        "person_ci": interval(gap, ids),
                    }
        out[task] = {"rows": len(y), "positive": int(y.sum()), "scores": scores}
    return out


@torch.inference_mode()
def evaluate(net, paths):
    labels, people, probs = [], [], []
    for path in paths:
        b = load(path)
        q = net.current(b.context)
        z = net.base(q)
        bank = net.past.encode(b.board, b.actions, b.result)
        pred = {"empty": z, **net.read(bank, b.real, q, z)}
        pred.update({k + "_swap": v for k, v in net.read(bank, b.other, q, z).items()})
        probs.append({k: v.sigmoid().numpy() for k, v in pred.items()})
        labels.append(b.labels.numpy())
        people.append(b.ids.numpy())
    return compare(
        np.concatenate(labels),
        {k: np.concatenate([r[k] for r in probs]) for k in probs[0]},
        np.concatenate(people),
    )


def run(directory, output, epochs=3, seed=1222, threads=2, width=32, layers=2):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    net = Diagnostic(width, layers)
    source = json.loads((directory / "index.json").read_text())

    def cohort(split):
        files = sorted(directory.glob(f"{split}-*.npz"))
        players = []
        for i, path in enumerate(files):
            chunk = load(path)
            if path.name != f"{split}-{i:04d}.npz" or len(chunk.offsets) != (
                1 + 4 * min(GAMES_PER_CHUNK, source[split] - i * GAMES_PER_CHUNK)
            ):
                raise ValueError(f"unexpected {split} chunk")
            players.append(chunk.ids.numpy())
        if (
            not files
            or len(files) != (source[split] + GAMES_PER_CHUNK - 1) // GAMES_PER_CHUNK
        ):
            raise ValueError(f"incomplete {split} archive")
        return files, np.concatenate(players)

    train, a = cohort("fit")
    test, b = cohort("test")
    if np.intersect1d(a, b).size:
        raise ValueError("shared player")
    print(len(a), len(b), flush=True)
    fit(net, train, 5, seed, True)
    fit(net, train, epochs, seed, False)
    scores = evaluate(net.eval(), test)
    result = {
        "source": source,
        "train_people": len(set(a)),
        "test_people": len(set(b)),
        "train_decisions": len(a),
        "test_decisions": len(b),
        "seed": seed,
        "width": width,
        "layers": layers,
        "epochs": epochs,
        "window": WINDOW,
        "params": sum(p.numel() for p in net.parameters()),
        "results": scores,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    run(**vars(p.parse_args()))
