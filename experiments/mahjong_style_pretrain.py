"""Pretrain an anonymous public-history encoder on the next match, outside PPO."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mahjong_style_prior import CHUNK, groups, jobs
from experiments.mahjong_style_targets import BLOCKS, TASKS
from vlm_rl.envs.mahjong.history_encoder import PlayerHistoryEncoder


class StylePrior(nn.Module):
    """A shared past-hand Transformer and a small centered style bottleneck.

    Population rates are fitted separately. Only differences between players
    should be rewarded, so the style logits have no trainable intercept.
    """

    def __init__(self, base, window, width=24, latent=8):
        super().__init__()
        self.history = PlayerHistoryEncoder(
            width=width, layers=1, heads=2, window=window
        )
        # Train on unordered subsets of the window without learning a spurious age.
        self.history.age.requires_grad_(False)
        self.project = nn.Linear(width + 31, latent, bias=False)
        self.center = nn.BatchNorm1d(latent, affine=False)
        self.readout = nn.Linear(latent, len(TASKS), bias=False)
        nn.init.normal_(self.readout.weight, std=0.01)
        self.register_buffer("base", base)

    def forward(self, board, actions, result, ids, lengths):
        if not len(board):
            z = self.base.new_zeros(len(ids), self.project.out_features)
            return z, self.base + self.readout(z)
        bank = self.history.encode(board, actions, result)
        # Pooled mode only uses past hands, never a query from the future game.
        summary = self.history.read(bank, ids, None, "pooled")
        evidence = self.history.statistics(bank, ids)
        h = self.project(torch.cat((summary, evidence), -1))
        z = self.center(h)
        n = lengths.to(z)[:, None]
        z = z * (n / (n + 8))
        return z, self.base + self.readout(z)


def sample_ids(lengths, window, draws, rng):
    """Uniform subsampling without replacement for training, exact windows at test."""
    ends = lengths.cumsum()
    starts = ends - lengths
    n = lengths.clip(max=window)
    size = window if draws is None else min(draws, window)
    if size < 1:
        raise ValueError("empty sampling window")
    pos = np.broadcast_to(np.arange(size), (len(n), size)).copy()
    if size < window:
        # Sample across all age bands. Keep the ordering used by public memory.
        large = n > size
        pos[large] = (
            (pos[large] + rng.random(pos[large].shape)) * n[large, None] / size
        ).astype(int)
    return np.where(pos < n[:, None], pos + starts[:, None], -1), n


def tensors(x, window, draws, rng, which):
    rowids, n = sample_ids(x["lengths"], window, draws, rng)
    ids = rowids[which]
    valid = ids >= 0
    rows = ids[valid]
    if not len(rows):
        return tuple(
            torch.from_numpy(t)
            for t in (
                x["board"][:0],
                x["actions"][:0, None, :],
                x["result"][:0],
                ids,
                n[which],
            )
        )
    ids[valid] = np.arange(len(rows))
    sizes = x["sizes"]
    starts = sizes.cumsum() - sizes
    positions = np.arange(sizes[rows].max())
    mask = positions < sizes[rows, None]
    idx = starts[rows, None] + positions
    actions = x["actions"][np.where(mask, idx, 0)]
    actions[~mask] = 0
    return tuple(
        torch.from_numpy(t)
        for t in (x["board"][rows], actions, x["result"][rows], ids, n[which])
    )


class Matches:
    def __init__(self, directory, split, entries, window):
        self.paths = [
            directory / f"prior-{split}-{job[2]:04d}.npz"
            for job in jobs(directory, split, entries, window)
        ]
        self.ids = np.array([r[1] for r in entries]).flatten()
        self.keys = np.array([r[2] for r in entries])
        self.window = window
        with np.load(directory / f"outcomes-{split}.npz", allow_pickle=False) as z:
            if (
                not z["probe_only"]
                or tuple(z["tasks"]) != TASKS
                or not np.array_equal(z["keys"], self.keys)
            ):
                raise ValueError("outcome rows not aligned")
            self.counts = torch.from_numpy(
                z["counts"].transpose(0, 2, 1, 3).reshape(len(self.ids), 2, -1)
            ).float()
        if (self.counts[:, 0] > self.counts[:, 1]).any() or self.counts.min() < 0:
            raise ValueError("bad labels")
        self.split = split

    def read(self, i):
        with np.load(self.paths[i], allow_pickle=False) as file:
            x = {k: file[k] for k in file.files}
        lo = i * CHUNK
        if (
            not x["probe_only"]
            or x["window"] != self.window
            or not np.array_equal(x["keys"], self.keys[lo : lo + CHUNK])
            or not np.array_equal(x["ids"], self.ids[4 * lo : 4 * (lo + CHUNK)])
            or x["lengths"].sum() != len(x["board"])
            or x["sizes"].sum() != len(x["actions"])
        ):
            raise ValueError("unpaired public history")
        return x, lo * 4


def rate(counts):
    wins, n = counts.double().sum(0)
    return torch.logit((wins + 0.5) / (n + 1)).float()


def terms(logits, counts):
    # Binomial negative log likelihood. Conditional targets with no exposure
    # have zero gradient. One weight per family rather than 34 per tile task.
    yes, n = counts.unbind(1)
    costs = F.softplus(logits) * n - logits * yes
    return torch.stack([costs[:, s].sum() / n[:, s].sum().clamp_min(1) for s in BLOCKS])


def train(net, train_data, rows, epochs, draws, seed):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    include = np.zeros(len(train_data.ids), bool)
    include[rows] = True
    for step in range(epochs):
        started = time.monotonic()
        losses = []
        for i in rng.permutation(len(train_data.paths)):
            x, offset = train_data.read(i)
            choice = np.flatnonzero(include[offset : offset + len(x["ids"])])
            if len(choice) < 2:
                continue
            inputs = tensors(x, train_data.window, draws, rng, choice)
            y = train_data.counts[choice + offset]
            _, logits = net(*inputs)
            loss = terms(logits, y).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            losses.append(loss.item())
            if step == 0 and len(losses) == 10:
                print(
                    "10 batches", round(time.monotonic() - started, 2), "s", flush=True
                )
        print(
            "epoch",
            step + 1,
            len(losses),
            float(np.mean(losses)),
            round(time.monotonic() - started, 2),
            "s",
            flush=True,
        )


@torch.inference_mode()
def embed(net, data, rows, windows):
    """Only model inputs, never the match targets."""
    net.eval()
    include = np.zeros(len(data.ids), bool)
    include[rows] = True
    columns = {w: [] for w in windows}
    lengths = []
    ids = []
    for i in range(len(data.paths)):
        x, offset = data.read(i)
        which = np.flatnonzero(include[offset : offset + len(x["ids"])])
        if not len(which):
            continue
        lengths.extend(x["lengths"][which])
        ids.extend(which + offset)
        for j in range(0, len(which), 16):
            pick = which[j : j + 16]
            for w in windows:
                args = tensors(x, w, None, None, pick)
                columns[w].append(net(*args)[0])
    if not np.array_equal(rows, ids):
        raise ValueError("expected rows in chronological order")
    return {f"z{w}": torch.cat(v).numpy() for w, v in columns.items()}, np.asarray(
        lengths
    )


def select_games(n, size):
    # Nested subsets with the same time span. Never select seats by their labels.
    if size == 0:
        size = n
    if not 1 <= size <= n:
        raise ValueError("invalid number of training matches")
    games = np.sort(np.random.default_rng(9001).permutation(n)[:size])
    return (4 * games[:, None] + np.arange(4)).flatten()


def latest_per_player(rows, people):
    return np.sort(list({people[i]: i for i in rows}.values()))


def run(directory, output, size, seed, epochs, draws, threads):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    splits, meta = groups(directory)
    window = meta["window"]
    train_data, test = [
        Matches(directory, s, splits[s], window) for s in ("fit", "test")
    ]
    rows = select_games(len(train_data.keys), size)
    anchors = latest_per_player(rows, train_data.ids)
    config = {
        "probe_only": True,
        "seed": seed,
        "matches": len(rows) // 4,
        "fit_people": len(anchors),
        "test_people": len(set(test.ids)),
        "window": window,
        "draws": draws,
        "epochs": epochs,
    }
    print(config, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    net = StylePrior(rate(train_data.counts[rows]), window)
    train(net, train_data, rows, epochs, draws, seed)
    torch.save(
        {"config": config, "tasks": TASKS, "model": net.state_dict()},
        output / "style-probe.pt",
    )
    print("fitting seconds", round(time.monotonic() - start, 2), flush=True)
    z, lengths = embed(
        net, test, np.arange(len(test.ids)), sorted({min(16, window), window})
    )
    ref, _ = embed(net, train_data, anchors, [window])
    np.savez(
        output / "vectors.npz",
        **z,
        reference=ref[f"z{window}"],
        lengths=lengths,
        base=net.base.numpy(),
        weight=net.readout.weight.detach().numpy(),
        test_keys=test.keys,
        probe_only=True,
    )
    config["seconds"] = round(time.monotonic() - start, 2)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    print(config, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--draws", type=int, default=12)
    run(**vars(p.parse_args()))
