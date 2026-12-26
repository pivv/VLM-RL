"""Independent, probe-only fits. No human-trained weights are exported to PPO."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mahjong_opponent_probe import auc
from vlm_rl.envs.mahjong.opponents import PastHands

BATCH = 256
MODES = ("pool16", "pool128", "query128")


class Data:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            if not d["probe_only"]:
                raise ValueError("must use style diagnostic data")
            self.x = torch.from_numpy(d["context"])
            game, seat, rel, label = torch.from_numpy(d["rows"]).long().T
            self.y = label.float()
            self.users = d["users"]
            self.ids = self.users[game, seat]
            self.history = torch.from_numpy(d["history"]).flatten(0, 1)
            self.true = game * 4 + seat
            # Rival identities rotate relative to the discarder, never to self.
            self.other = game * 4 + (seat + torch.where(rel == 3, -2, 1)) % 4
            self.games = game.numpy()

    def summary(self):
        n = np.bincount(self.ids)
        return dict(
            matches=len(self.users),
            roster=len(np.unique(self.users)),
            respondents=int((n > 0).sum()),
            with_50=int((n >= 50).sum()),
            with_100=int((n >= 100).sum()),
            offers=len(self.y),
            calls=int(self.y.sum()),
            full_profiles=int(self.history[self.true, 127].any(1).sum()),
        )


class History(nn.Module):
    """Conditional residual vanishes exactly when a player has no history."""

    def __init__(self, mode, dim=32):
        super().__init__()
        self.window = 16 if mode == "pool16" else 128
        self.past = PastHands(dim)
        self.past.age = nn.Parameter(torch.zeros(self.window))
        self.cold = nn.Parameter(torch.zeros(dim))
        self.query = nn.Linear(64, dim, bias=False) if mode == "query128" else None
        self.read = nn.Sequential(
            nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 1, bias=False)
        )

    def forward(self, h, context):
        h = h[:, : self.window]
        if self.query is None:
            z = self.past(h, self.cold)
        else:
            # A single context-dependent read per opponent over hand summaries.
            values = self.past.encode(h / self.past.scale)
            q = self.query(context)
            scores = (values * q[:, None]).sum(-1) / q.size(-1) ** 0.5
            scores = scores + self.past.score(values).squeeze(-1) + self.past.age
            weights = F.pad(
                scores.masked_fill(~h.any(-1).bool(), -torch.inf), (1, 0)
            ).softmax(-1)
            z = weights[:, :1] * self.cold + (weights[:, 1:, None] * values).sum(1)
        return (self.read(z) - self.read(self.cold)).squeeze(-1)


def fit_base(train, test, epochs, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.LayerNorm(train.x.size(1)),
        nn.Linear(train.x.size(1), 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(epochs):
        for ix in torch.randperm(len(train.x)).split(BATCH):
            loss = F.binary_cross_entropy_with_logits(
                model(train.x[ix]).squeeze(1), train.y[ix]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        for d in (train, test):
            d.hidden = model[:-1](d.x)
            d.logits = model[-1](d.hidden).squeeze(1)


def train_head(train, mode, epochs, seed, *, lengths=None):
    torch.manual_seed(seed)
    head = History(mode)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ix in torch.randperm(len(train.x), generator=gen).split(BATCH):
            h = train.history[train.true[ix]]
            if lengths is not None:
                n = lengths[torch.randint(len(lengths), (len(ix),), generator=gen)]
                h = h.masked_fill(
                    (torch.arange(h.size(1)) >= n[:, None])[:, :, None], 0
                )
            z = head(h, train.hidden[ix])
            loss = F.binary_cross_entropy_with_logits(train.logits[ix] + z, train.y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return head


def fit_history(train, test, mode, epochs, seed):
    head = train_head(train, mode, epochs, seed)
    with torch.no_grad():
        for key, rows in (("actual", test.true), ("rotate", test.other)):
            delta = torch.cat(
                [
                    head(test.history[rows[ix]], test.hidden[ix])
                    for ix in torch.arange(len(rows)).split(BATCH)
                ]
            )
            yield mode + "." + key, (test.logits + delta).sigmoid().numpy()


def interval(diff, group, repeats=2000):
    """Bootstrap the paired reduction in Brier, resampling whole clusters."""
    idx = np.unique(group, return_inverse=True)[1]
    counts = np.bincount(idx)
    totals = np.bincount(idx, weights=diff)
    rng = np.random.default_rng(1222)
    dist = []
    for start in range(0, repeats, 100):
        sample = rng.integers(
            len(counts), size=(min(100, repeats - start), len(counts))
        )
        dist.extend(totals[sample].sum(1) / counts[sample].sum(1))
    return [round(float(x), 7) for x in np.quantile(dist, [0.025, 0.975])]


def equal_players(diff, users):
    """Give a player with one decision the same weight as a frequent player."""
    index = np.unique(users, return_inverse=True)[1]
    means = np.bincount(index, weights=diff) / np.bincount(index)
    return dict(
        brier_reduction=round(float(means.mean()), 7),
        person_ci=interval(means, np.arange(len(means))),
        person_sd=round(float(means.std(ddof=1)), 7) if len(means) > 1 else None,
    )


def compare(test, estimates):
    y = test.y.numpy()
    err = {k: (probs.astype(float) - y) ** 2 for k, probs in estimates.items()}
    results = {}
    for k, p in estimates.items():
        results[k] = dict(auc=round(auc(y, p), 6), brier=round(float(err[k].mean()), 7))
    comparisons = {}
    for name in MODES:
        a = name + ".actual"
        baselines = ["empty", name + ".rotate"]
        if name == "pool128":
            baselines.append("pool16.actual")
        if name == "query128":
            baselines.append("pool128.actual")
        for b in baselines:
            gap = err[b] - err[a]
            comparisons[a + " vs " + b] = dict(
                brier_reduction=round(float(gap.mean()), 7),
                person_ci=interval(gap, test.ids),
                match_ci=interval(gap, test.games),
                equal_players=equal_players(gap, test.ids),
            )
    return dict(scores=results, contrasts=comparisons)


def run(directory, epochs=5, seeds=3):
    train = Data(directory / "fit.npz")
    test = Data(directory / "test.npz")
    if np.intersect1d(train.users, test.users).size:
        raise ValueError("person shared between fit and test")
    result = dict(
        train=train.summary(), test=test.summary(), epochs=epochs, seeds=[], overlap=0
    )
    estimates = {}
    for seed in range(1222, 1222 + seeds):
        fit_base(train, test, epochs, seed)
        ys = {"empty": test.logits.sigmoid().numpy()}
        for mode in MODES:
            ys.update(fit_history(train, test, mode, epochs, seed))
        result["seeds"].append(
            dict(
                seed=seed,
                brier={
                    k: round(float(np.mean((v - test.y.numpy()) ** 2)), 7)
                    for k, v in ys.items()
                },
            )
        )
        for k, v in ys.items():
            estimates[k] = estimates.get(k, 0) + v / seeds
    return result | compare(test, estimates)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
