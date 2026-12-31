"""Final-rank and remaining-score forecast from settled self-play boards."""

import argparse
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.mahjong_rank_probe import ORDERS
from experiments.run_storage import atomic
from experiments.run_storage import digest as file_digest
from vlm_rl.envs.mahjong.placement import BONUS

PROGRESS = "progress"
# Experimental S recipe. These values are also part of the resume contract.
SELF_GRP = {"interval": 64, "window": 2048, "held": 32, "epochs": 20, "seed": 1223}


def archive(out, data):
    """Retain the exact GRP bytes independently of rolling recovery files."""
    sha = hashlib.sha256(data).hexdigest()
    path = out / "arena-grp" / f"{sha}.pt"
    if not path.is_file() or file_digest(path) != sha:
        path.parent.mkdir(exist_ok=True)
        with atomic(path) as stream:
            stream.write(data)
    return path


def proxy(boards, utility=BONUS):
    """Compare hard current placement with a progress-weighted, tie-averaged proxy."""
    scores = boards[:, 3:]
    bonus = torch.as_tensor(utility, device=scores.device, dtype=torch.float32)
    current = bonus[(-scores).argsort(stable=True).argsort()]
    same = scores[:, :, None] == scores[:, None, :]
    tied = (same * current[:, None]).sum(-1) / same.sum(-1)
    # A heuristic. Keep initial dealer order for actual final settlement only.
    progress = (boards[:, 1] / boards[:, 0]).clamp(0, 1)
    # A non-zero-sum utility must have the same four-seat total throughout.
    mean = bonus.mean()
    return current, mean + (tied - mean) * progress[:, None]


class Estimate(NamedTuple):
    order_logits: torch.Tensor
    ranks: torch.Tensor
    score_change: torch.Tensor
    remaining_return: torch.Tensor


class GlobalReward(nn.Module):
    """Input [B, 7] = length (4/8), next round, honba, four scores in points.

    Applies only at unfinished hand boundaries, in initial East-first seat order.
    At match end use the engine settlement directly. No action or PPO inputs.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("orders", F.one_hot(torch.tensor(ORDERS) - 1, 4).float())
        self.register_buffer("bonus", torch.tensor(BONUS, dtype=torch.float))
        self.project = nn.Linear(15, 32)
        self.seats = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0, activation="gelu", norm_first=True, batch_first=True
        )
        self.read = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 5))

    def forward(self, boards):
        length, index, honba = boards[:, :3].float().unbind(1)
        scores = boards[:, 3:].float()
        pot = 100000 - scores.sum(1)
        seat = torch.arange(4, device=boards.device)
        rank = (-scores).argsort(stable=True).argsort()
        context = torch.stack(
            (length / 8, index / 8, (length - index) / 8, honba / 5, pot / 4000), -1
        )
        x = torch.cat(
            (
                context[:, None].expand(-1, 4, -1),
                ((scores - 25000) / 10000)[..., None],
                (seat / 3)[None, :, None].expand(len(scores), -1, -1),
                F.one_hot(rank, 4),
                F.one_hot((seat - index.long()[:, None]) % 4, 4),
            ),
            -1,
        )
        y = self.read(self.seats(self.project(x)))
        logits = torch.einsum("bsr,ksr->bk", y[..., :4], self.orders)
        ranks = torch.einsum("bk,ksr->bsr", logits.softmax(-1), self.orders)
        delta = 10000 * y[..., 4]
        # The current deposits are eventually assigned, including on a draw.
        delta = delta - delta.mean(1, keepdim=True) + pot[:, None] / 4
        return Estimate(logits, ranks, delta, delta + ranks @ self.bonus)


@lru_cache(maxsize=1)
def frozen(path, digest, *, device="cpu"):
    """Load the same fixed evaluator once per worker, outside PPO's RNG."""
    return frozen_bytes(Path(path).read_bytes(), digest, device=device)


def frozen_bytes(data, digest, *, device="cpu"):
    """Verify the bytes before decoding a standalone or embedded GRP."""
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("GRP checkpoint changed during training")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = GlobalReward()
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).to(device)


@torch.no_grad()
def placement(model, boards, utility=BONUS):
    """Expected training placement utility [boards, seats] in raw point units.

    Keep actual hand payments. Only bring the expected rank bonus forward.
    Predicting future raw score changes as well is a separate experiment.
    """
    if model == PROGRESS:
        return proxy(torch.as_tensor(boards), utility)[1]
    ranks = model(torch.as_tensor(boards)).ranks
    return ranks @ torch.as_tensor(utility, device=ranks.device, dtype=ranks.dtype)


def examples(games):
    boards, order, change, seeds, weights = [], [], [], [], []
    for game in games:
        label = ORDERS.index(tuple(game["ranks"]))
        # Undo the engine settlement with the actual game bonus, even for S.
        final = [
            25000 + 1000 * points - BONUS[r - 1]
            for points, r in zip(game["points"], game["ranks"], strict=True)
        ]
        for row in game["boundaries"]:
            boards.append([game["length"], *row])
            order.append(label)
            change.append([f - s for f, s in zip(final, row[2:], strict=True)])
            seeds.append(game["seed"])
            weights.append(1 / len(game["boundaries"]))
    return tuple(map(torch.tensor, (boards, order, change, seeds, weights)))


def device_examples(rows):
    """Same labels as examples(), with one contiguous block per natural match."""
    seeds = rows[:, 0].long()
    x = rows[:, 1:8].long()
    ranks = rows[:, 8:12].long()
    orders = ranks.new_tensor(ORDERS)
    order = (orders[None] == ranks[:, None]).all(-1).long().argmax(1)
    scores = 25000 + 1000 * rows[:, 12:] - ranks.new_tensor(BONUS)[ranks - 1]
    change = (scores - x[:, 3:]).float()
    _, indices, counts = torch.unique_consecutive(
        seeds, return_inverse=True, return_counts=True
    )
    return x, order, change, seeds, (1 / counts[indices].double()).float()


def fit(boards, orders, change, weight, test, epochs, *, generator=None):
    model = GlobalReward().to(boards.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    ix = (~test).nonzero().flatten()
    for _ in range(epochs):
        shuffle = torch.randperm(len(ix), device=ix.device, generator=generator)
        for batch in ix[shuffle].split(256):
            p = model(boards[batch])
            ce = F.cross_entropy(p.order_logits, orders[batch], reduction="none")
            mse = ((p.score_change - change[batch]) / 10000).square().mean(1)
            loss = ((ce + mse) * weight[batch]).sum() / weight[batch].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    return model.eval()


def train(games, epochs, seed):
    boards, orders, change, seeds, weight = examples(games)
    unique = seeds.unique()
    if len(unique) < 2:
        raise ValueError("need at least two distinct wall seeds with normal deals")
    # Keep every hand, seat and rerun on the same wall in a single split.
    held = unique[
        torch.randperm(len(unique), generator=torch.Generator().manual_seed(seed))[::5]
    ]
    test = torch.isin(seeds, held)
    model = fit(boards, orders, change, weight, test, epochs)
    with torch.no_grad():
        pred = model(boards[test])
        target = model.orders[orders[test]]
        truth = target.argmax(-1)
        current = (-boards[test, 3:]).argsort(stable=True).argsort()
        w = weight[test].double()

        def mean(rows):
            return float((w * rows.double().mean(1)).sum() / w.sum())

        metrics = {
            "train_seeds": len(unique) - len(held),
            "test_seeds": len(held),
            "test_boards": int(test.sum()),
            "current_accuracy": mean(current == truth),
            "accuracy": mean(pred.ranks.argmax(-1) == truth),
            "brier": mean((pred.ranks - target).square().sum(-1)),
            "nll": mean(-(target * pred.ranks.clamp_min(1e-12).log()).sum(-1)),
            "score_mae": mean((pred.score_change - change[test]).abs()),
            "unchanged_score_mae": mean(change[test].abs()),
        }
        # PPO consumes the expected placement bonus, not the most likely rank.
        for prefix, dist in (
            ("current_", F.one_hot(current, 4).float()),
            ("", pred.ranks),
        ):
            metrics[prefix + "bonus_rmse"] = (
                mean(((dist - target) @ model.bonus).square()) ** 0.5
            )
    return model, metrics


class SelfGRP:
    """One rank potential per collection batch, trained on past normal matches.

    Keep a bounded buffer separate from PPO and auxiliary replay. Checkpoints
    carry this buffer and the active evaluator's file name and digest. No log
    or other policy is needed to reconstruct the next update.
    """

    def __init__(self, out, config, state=None, *, utility=BONUS, device="cpu"):
        self.device = torch.device(device)
        self.rows = None
        self.utility = utility
        self.out = out
        self.config = config
        self.state = (
            state
            if state is not None
            else {"games": [], "seen": 0, "last_fit": 0, "active": None}
        )
        if self.state["active"]:
            frozen(*self.source(), device=self.device)

    def source(self):
        active = self.state["active"]
        if active is None:
            return PROGRESS
        return str(self.out / active["file"]), active["sha256"]

    def observe(self, stats, *, paths=()):
        if stats["start"] != "normal":
            return
        games = self.state["games"]
        new = stats.get("grp", ())
        # Each unfinished boundary names the next hand. A West renchan
        # contributes another hand, but only one entry per hanchan.
        if new and all(g["length"] == 8 for g in new):
            west = [sum(b[0] >= 8 for b in g["boundaries"]) for g in new]
            stats["west_sample"] = len(west)
            stats["west_matches"] = sum(n > 0 for n in west)
            stats["west_hands"] = sum(west)
        if new and paths:
            from vlm_rl.envs.mahjong.wu_rollout import placement_rows

            rows = placement_rows(paths, self.device)
            if rows is not None:
                if len(rows) != sum(len(g["boundaries"]) for g in new):
                    raise ValueError("GRP device/archive length mismatch")
                if self.rows is None and games:
                    # One upload when resuming an older/portable checkpoint.
                    self.rows = torch.tensor(
                        [
                            [g["seed"], g["length"], *b, *g["ranks"], *g["points"]]
                            for g in games
                            for b in g["boundaries"]
                        ],
                        device=self.device,
                        dtype=torch.float64,
                    )
                if self.rows is not None:
                    rows = torch.cat((self.rows, rows))
            self.rows = rows
        elif new:
            self.rows = None
        games.extend(new)
        self.state["seen"] += len(new)
        del games[: -self.config["window"]]
        if self.rows is not None:
            self.rows = self.rows[-sum(len(g["boundaries"]) for g in games) :]

    def refresh(self, iteration):
        """Validate on the newest untouched walls before collecting iteration."""
        cfg, state = self.config, self.state
        if state["seen"] - state["last_fit"] < cfg["interval"]:
            return None
        games = state["games"]
        if len({g["seed"] for g in games}) != len(games):
            raise ValueError("self GRP requires distinct training wall seeds")
        if self.rows is not None:
            x, order, change, walls, weights = device_examples(self.rows)
        else:
            x, order, change, walls, weights = (
                row.to(self.device) for row in examples(games)
            )
        held = torch.isin(
            walls,
            torch.tensor(
                [g["seed"] for g in games[-cfg["held"] :]], device=self.device
            ),
        )
        generator = None
        if self.device.type == "cuda":
            generator = torch.Generator(device=self.device).manual_seed(cfg["seed"])
        # Do not perturb policy initialization, minibatch shuffle or CUDA RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"])
            model = fit(
                x, order, change, weights, held, cfg["epochs"], generator=generator
            )
        target = torch.tensor(self.utility, device=self.device).float()[
            torch.tensor(ORDERS, device=self.device)[order[held]] - 1
        ]
        w = weights[held].double()

        def rmse(evaluator):
            error = placement(evaluator, x[held], self.utility) - target
            return float(((w * error.square().mean(1)).sum() / w.sum()).sqrt())

        baseline = rmse(PROGRESS)
        previous = (
            rmse(frozen(*self.source(), device=self.device))
            if state["active"]
            else baseline
        )
        candidate = rmse(model)
        report = {
            "iteration": iteration,
            "normal_matches": state["seen"],
            "train_matches": len(games) - cfg["held"],
            "held_matches": cfg["held"],
            "held_boards": int(held.sum()),
            "progress_rmse": baseline,
            "previous_rmse": previous,
            "candidate_rmse": candidate,
            "accepted": candidate < min(baseline, previous),
        }
        if report["accepted"]:
            # WU can split one schedule step across an arena boundary or GPUs.
            # Each fit consumes more matches even when the step is unchanged.
            path = self.out / f"grp-{iteration:04}-{state['seen']}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "metrics": report,
                    "config": cfg,
                    "utility": self.utility,
                },
                tmp,
            )
            tmp.replace(path)
            state["active"] = {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        state["last_fit"] = state["seen"]
        return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics", type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", default=20, type=int)
    ap.add_argument("--seed", default=1223, type=int)
    args = ap.parse_args()
    if args.epochs < 1 or args.out.exists():
        ap.error("use positive epochs and a new output path")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    games = []
    for path in args.metrics:
        with path.open() as rows:
            for line in rows:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row.get("kind") == "self_play" and row.get("start") == "normal":
                    games.extend(row.get("grp", ()))
    model, metrics = train(games, args.epochs, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as output:
        torch.save(
            {
                "model": model.state_dict(),
                "metrics": metrics,
                "seed": args.seed,
                "epochs": args.epochs,
            },
            output,
        )
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
