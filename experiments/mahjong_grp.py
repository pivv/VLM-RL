"""Final-rank and remaining-score forecast from settled self-play boards."""

import argparse
import hashlib
import io
import json
from copy import deepcopy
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
# Preserve the exact previous recipe for checkpoint upgrades.
WU_GAPS_GRP = {
    "inputs": "gaps",
    "interval": 64,
    "epochs": 1,
    "lr": 0.0002,
    "seed": 1223,
}
# Large WU validates on each fresh cohort before learning from it once.
WU_SELF_GRP = {**WU_GAPS_GRP, "inputs": "global"}
TRANSFER_POINTS = (1000, 4000, 12000)
TRANSFER_TOLERANCE = 0.01
PROBE_BOARDS = 4096
ROLLBACK_STREAK = 3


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

    def __init__(self, inputs="rank"):
        super().__init__()
        self.inputs = inputs
        self.register_buffer("orders", F.one_hot(torch.tensor(ORDERS) - 1, 4).float())
        self.register_buffer("bonus", torch.tensor(BONUS, dtype=torch.float))
        if inputs == "global":
            width = 64
            self.context = self._embed(5)
            self.project = self._embed(11)
            self.seats = nn.Sequential(self._block(width), self._block(width))
        else:
            # Keep the original state_dict keys and shapes for frozen judges.
            width = 32
            self.project = nn.Linear({"rank": 15, "gaps": 16}[inputs], width)
            self.seats = self._block(width)
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 5))

    @staticmethod
    def _embed(features):
        return nn.Sequential(nn.Linear(features, 64), nn.GELU(), nn.Linear(64, 64))

    @staticmethod
    def _block(width):
        return nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0,
            activation="gelu",
            norm_first=True,
            batch_first=True,
        )

    def forward(self, boards):
        length, index, honba = boards[:, :3].float().unbind(1)
        scores = boards[:, 3:].float()
        pot = 100000 - scores.sum(1)
        seat = torch.arange(4, device=boards.device)
        distance = (seat - index.long()[:, None]) % 4
        if self.inputs == "rank":
            standing = F.one_hot((-scores).argsort(stable=True).argsort(), 4)
        else:
            # Dealer turns on the regular schedule, including the current hand.
            # In extensions only the current dealer is guaranteed a turn.
            left = (length - index).long()[:, None].clamp_min(1)
            turns = ((left - distance + 3) // 4).clamp_min(0)
            standing = torch.stack(
                (
                    *((scores - scores.roll(-k, 1)) / 10000 for k in (1, 2, 3)),
                    turns / 2,
                    distance / 3,
                ),
                -1,
            )
        context = torch.stack(
            (length / 8, index / 8, (length - index) / 8, honba / 5, pot / 4000), -1
        )
        players = torch.cat(
            (
                ((scores - 25000) / 10000)[..., None],
                (seat / 3)[None, :, None].expand(len(scores), -1, -1),
                standing,
                F.one_hot(distance, 4),
            ),
            -1,
        )
        if self.inputs == "global":
            table = self.context(context)[:, None]
            tokens = torch.cat((table, self.project(players)), 1)
            # Only seats vote on the 24 orders. Token zero exchanges context.
            seats = self.seats(tokens)[:, 1:]
        else:
            x = torch.cat((context[:, None].expand(-1, 4, -1), players), -1)
            seats = self.seats(self.project(x))
        y = self.read(seats)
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
        model = GlobalReward(state.get("inputs", "rank"))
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
    return _update(model, opt, boards, orders, change, weight, ix, epochs, generator)


def _update(model, opt, boards, orders, change, weight, ix, epochs, generator):
    model.train()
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


def _warm_start(model, active):
    """Copy the accepted evaluator without mutating the frozen worker cache."""
    weights = active.state_dict()
    if active.inputs == "rank" and model.inputs == "gaps":
        # Replace the old one-hot contribution with its four-seat mean.
        # Keep context, score, initial seat, dealer and the full trunk intact.
        old = weights["project.weight"]
        weights["project.bias"] = weights["project.bias"] + old[:, 7:11].mean(1)
        weights["project.weight"] = torch.cat(
            (old[:, :7], old.new_zeros(len(old), 5), old[:, 11:]), 1
        )
    model.load_state_dict(weights)


def _transfers(x, points):
    """All ordered transfers that keep the match alive and deposits fixed."""
    scores = x[:, 3:]
    # Unique keys preserve initial East priority on ties.
    keys = 4 * scores - torch.arange(4, device=x.device)
    gap = keys[:, None, :] - keys[:, :, None]
    passed = (gap > 0) & (gap < 4 * points)
    climbs = passed.any(-1, keepdim=True) | ((gap > 0) & (gap < 8 * points))
    legal = (gap != 0) & (scores[:, None, :] >= points)
    legal &= ((x[:, 1, None] < x[:, 0, None]) | (scores + points < 30000))[:, :, None]
    i, receiver, payer = legal.nonzero(as_tuple=True)
    changed = x[i]
    row = torch.arange(len(i), device=x.device)
    changed[row, 3 + receiver] += points
    changed[row, 3 + payer] -= points
    return i, receiver, payer, changed, climbs[i, receiver, payer]


def _probe(judge, boards, before, utility):
    """Each transfer checks both seats. Only the pooled rate affects selection."""
    by_points = {}
    for points in TRANSFER_POINTS:
        i, receiver, payer, changed, climbs = _transfers(boards, points)
        after = (
            torch.cat([placement(judge, b, utility) for b in changed.split(8192)])
            if len(i)
            else before[:0]
        )
        delta = after - before[i]
        row = torch.arange(len(i), device=i.device)
        drops = delta[row, receiver] < -TRANSFER_TOLERANCE
        rises = delta[row, payer] > TRANSFER_TOLERANCE
        down, up, gains, wrong = torch.stack(
            [drops.sum(), rises.sum(), climbs.sum(), (drops & climbs).sum()]
        ).tolist()
        by_points[str(points)] = {
            "n": len(i),
            "drops": down,
            "rises": up,
            "climbs": gains,
            "climb_drops": wrong,
        }
    checks = 2 * sum(s["n"] for s in by_points.values())
    violations = sum(s["drops"] + s["rises"] for s in by_points.values())
    return {
        "by_points": by_points,
        "checks": checks,
        "rate": violations / checks if checks else None,
    }


def _decision(delta, se, rate, limit):
    """Use match-paired errors. A tie, even at zero SE, keeps the incumbent."""
    if delta is None:
        return "first"
    if se is None:
        return "hold"
    if delta > 2 * se:
        return "worse"
    if delta < -2 * se:
        if rate is not None and rate > limit:
            return "monotonicity"
        return "accept"
    return "hold"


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
        self.continual = config.get("inputs") in ("gaps", "global")
        self.model = self.opt = None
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
        if not self.continual:
            del games[: -self.config["window"]]
        if self.rows is not None:
            self.rows = self.rows[-sum(len(g["boundaries"]) for g in games) :]

    def _learner(self, saved, compatible):
        if self.model is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.config["seed"])
                model = GlobalReward(self.config["inputs"]).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.config["lr"])
            if saved:
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
            elif compatible is not None:
                _warm_start(model, compatible)
            self.model, self.opt = model, opt
        return self.model.eval(), self.opt

    def _continue(self, iteration, games, x, order, change, weights):
        state, cfg = self.state, self.config
        active = frozen(*self.source(), device=self.device) if state["active"] else None
        saved = state.get("learner", {})
        # Prior continual checkpoints stored a 32-wide gaps learner without a tag.
        # Keep the old scoring file and pending matches through the one-time switch.
        inputs = cfg["inputs"]
        if saved and saved.get("inputs", "gaps") != inputs:
            if inputs != "global" or saved.get("inputs", "gaps") != "gaps":
                raise ValueError("incompatible WU GRP learner")
            saved = {}
        # A 32-wide evaluator cannot seed or restore a 64-wide candidate.
        # Until its first promotion, train across cohorts without resetting it.
        compatible = active
        if inputs == "global" and active is not None and active.inputs != inputs:
            compatible = None
        model, opt = self._learner(saved, compatible)
        target = x.new_tensor(self.utility, dtype=torch.float32)[
            x.new_tensor(ORDERS)[order] - 1
        ]
        lengths = x.new_tensor([len(g["boundaries"]) for g in games])
        # Isolate probe sampling from PPO and GRP minibatch shuffling.
        rng = torch.Generator().manual_seed(cfg["seed"] + state["seen"])
        sample = torch.randperm(len(x), generator=rng)[:PROBE_BOARDS].to(x.device)
        boards = x[sample]

        def assess(judge):
            pred = torch.cat([placement(judge, b, self.utility) for b in x.split(8192)])
            error = (pred.double() - target).square().mean(1)
            # A hanchan has a single final outcome. Keep its seats and hands
            # together when pairing errors, including repeated dealer turns.
            mse = torch.segment_reduce(error, "mean", lengths=lengths)
            probe = (
                None
                if judge == PROGRESS
                else _probe(judge, boards, pred[sample], self.utility)
            )
            return mse, probe

        baseline, _ = assess(PROGRESS)
        old_mse, previous_probe = (
            assess(active) if active is not None else (baseline, None)
        )
        previous = float(old_mse.mean().sqrt())
        # An untrained or just-converted model must first see a training cohort.
        candidate = probe = mean_delta = se = None
        if saved:
            new_mse, probe = assess(model)
            candidate = float(new_mse.mean().sqrt())
            delta = (new_mse - old_mse) / 1e6  # squared thousands of points
            mean_delta = float(delta.mean())
            if len(delta) > 1:
                se = float(delta.std() / len(delta) ** 0.5)
        # Epsilon-Prism v760's pooled tolerance, without per-amount gates.
        previous_rate = previous_probe and previous_probe["rate"]
        limit = max(0.005, 1.5 * (previous_rate or 0))
        decision = _decision(mean_delta, se, probe and probe["rate"], limit)
        accepted = decision == "accept"
        rejected = saved.get("rejected", 0) + 1 if saved and not accepted else 0
        streak = (
            saved.get("worse_streak", 0) + 1
            if decision == "worse" and compatible is not None
            else 0
        )
        rollback = None
        if streak >= ROLLBACK_STREAK:
            _warm_start(model, compatible)
            if "active_optimizer" in state:
                # Optimizer.load_state_dict can share tensors on the same device.
                opt.load_state_dict(deepcopy(state["active_optimizer"]))
                rollback = "adamw"
            else:
                # Before the first promotion under this policy only the
                # evaluator weights exist. Do not reuse the rejected moments.
                opt.state.clear()
                rollback = "weights"
        rollbacks = saved.get("rollbacks", 0) + int(rollback is not None)
        report = {
            "iteration": iteration,
            "normal_matches": state["seen"],
            "train_matches": len(games),
            "held_matches": len(games),
            "held_boards": len(x),
            "progress_rmse": float(baseline.mean().sqrt()),
            "previous_rmse": previous,
            "candidate_rmse": candidate,
            "paired_mse_delta": mean_delta,
            "paired_mse_se": se,
            "accepted": accepted,
            "rejected": rejected,
            "candidate_trained": saved.get("matches", 0),
            "decision": decision,
            "probe_boards": len(boards),
            "previous_probe": previous_probe,
            "candidate_probe": probe,
            "violation_limit": limit,
            "worse_streak": streak,
            "rollback": rollback,
            "rollbacks": rollbacks,
            "lr": opt.param_groups[0]["lr"],
            "initial": "learner"
            if saved
            else compatible.inputs
            if compatible
            else "new",
            "candidate_inputs": inputs,
            "previous_inputs": active.inputs if active is not None else PROGRESS,
            "unavailable_matches": state["seen"] - state["last_fit"] - len(games),
        }
        # Keep scoring weights and their optimizer at the same pre-update step.
        if report["accepted"]:
            self._publish(model, report)
            state["active_optimizer"] = deepcopy(opt.state_dict())
        generator = torch.Generator(device=self.device).manual_seed(
            cfg["seed"] + state["seen"]
        )
        _update(
            model,
            opt,
            x,
            order,
            change,
            weights,
            torch.arange(len(x), device=self.device),
            cfg["epochs"],
            generator,
        )
        state["learner"] = {
            "inputs": inputs,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "matches": report["candidate_trained"] + len(games),
            "rejected": rejected,
            "worse_streak": 0 if rollback else streak,
            "rollbacks": rollbacks,
        }
        state["last_fit"] = state["seen"]
        # practice_contexts samples the last 64 matches. These rows are never
        # evaluated or fitted again, including across a recovery checkpoint.
        del state["games"][:-64]
        self.rows = None
        return report

    def refresh(self, iteration):
        """Validate on the newest untouched walls before collecting iteration."""
        cfg, state = self.config, self.state
        if state["seen"] - state["last_fit"] < cfg["interval"]:
            return None
        games = state["games"]
        if self.continual:
            # A legacy recovery file can contain only the final 2,048 matches.
            fresh = state["seen"] - state["last_fit"]
            if not games or ("learner" in state and len(games) < fresh):
                raise ValueError("missing pending WU GRP matches")
            games = games[-fresh:]
        if len({g["seed"] for g in games}) != len(games):
            raise ValueError("self GRP requires distinct training wall seeds")
        if self.rows is not None:
            rows = self.rows[-sum(len(g["boundaries"]) for g in games) :]
            x, order, change, walls, weights = device_examples(rows)
        else:
            x, order, change, walls, weights = (
                row.to(self.device) for row in examples(games)
            )
        if self.continual:
            return self._continue(iteration, games, x, order, change, weights)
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
            self._publish(model, report)
        state["last_fit"] = state["seen"]
        return report

    def _publish(self, model, report):
        # WU can split one schedule step across an arena boundary or GPUs.
        path = self.out / f"grp-{report['iteration']:04}-{self.state['seen']}.pt"
        tmp = path.with_suffix(".tmp")
        metadata = {"inputs": model.inputs} if self.continual else {}
        torch.save(
            {
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "metrics": report,
                "config": self.config,
                "utility": self.utility,
                **metadata,
            },
            tmp,
        )
        tmp.replace(path)
        self.state["active"] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **metadata,
        }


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
