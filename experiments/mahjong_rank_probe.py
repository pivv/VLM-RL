"""Cross-validated final ranking from public round boundaries, isolated from PPO."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history import EMPTY, FEATURES, finish_hand

ORDERS = tuple(permutations(range(1, 5)))


def examples(rounds):
    """Features at the next deal before seeing anyone's new tiles."""
    previous = EMPTY
    for r in rounds:
        k = r["next_round"]
        if k is None:
            break
        moves = [
            PublicMove(
                m["seat"], m["kind"], tuple(m["tiles"]), m.get("tsumogiri", False)
            )
            for m in r["actions"]
        ]
        previous = finish_hand(previous, moves)
        history = np.stack(
            [np.mean(seat, axis=0) if seat else np.zeros(FEATURES) for seat in previous]
        )
        pts = np.asarray(r["scores"])
        order = np.argsort(-pts, kind="stable").argsort()
        # The four scores exclude riichi deposits. A joint softmax cancels
        # additive features shared by every seat, so interact them with score.
        score = (pts - 25000) / 10000
        seat = np.arange(4)
        dealer = (seat - k) % 4
        potential = np.stack(
            [
                score,
                np.maximum(0, score),
                (seat == 0),
                seat / 3,
                dealer == 0,
                (pts.max() - pts) / 10000,
                (pts - pts.min()) / 10000,
            ],
            axis=1,
        )
        base = np.column_stack((potential, np.eye(4)[order], np.eye(4)[dealer]))
        state = np.column_stack(
            (
                base,
                base * min(k, 8) / 8,
                score * (k >= 7),
                score * r["next_honba"] / 5,
                score * (100000 - pts.sum()) / 4000,
            )
        )
        yield state, history, order


def predict(train, x, y, weights):
    """Shared linear utility per seat and rank, normalized over 24 valid orders."""
    scale = x[train].flatten(0, 1).std(0).clamp_min(0.1)
    x = x / scale
    label = F.one_hot(torch.tensor(ORDERS) - 1, 4).double()
    design = torch.einsum("nsf,ksr->nkfr", x, label).flatten(2)
    coef = torch.zeros(design.size(-1), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([coef], max_iter=60, line_search_fn="strong_wolfe")
    features, truth, w = design[train], y[train], weights[train]

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(features @ coef, truth, reduction="none")
        objective = (w * loss).sum() / w.sum() + 0.01 * coef.square().sum()
        objective.backward()
        return objective

    opt.step(closure)
    return (design[~train] @ coef.detach()).softmax(-1)


def evaluate(matches):
    boards, previous, target, groups, weight, current = [], [], [], [], [], []
    for match in matches:
        rows = list(examples(match["rounds"]))
        for state, hist, order in rows:
            boards.append(state)
            current.append(order)
            previous.append(hist)
            target.append(ORDERS.index(tuple(match["ranks"])))
            groups.append(match["seed"])
            weight.append(1 / len(rows))
    seeds, group = np.unique(groups, return_inverse=True)
    if len(seeds) < 4:
        raise ValueError("need at least four distinct wall seeds with unfinished games")
    group = torch.tensor(group)
    # Arena seeds rotate the focal seat modulo four. Shuffle *groups* before
    # assigning folds, keeping all lineups and all rounds on a wall together.
    folds = torch.tensor(np.random.default_rng(1223).permutation(len(seeds)) % 4)[group]
    y = torch.tensor(target)
    w = torch.tensor(weight, dtype=torch.double)
    state = torch.from_numpy(np.stack(boards)).double()
    history = torch.from_numpy(np.stack(previous)).double()
    permutations_4 = F.one_hot(torch.tensor(ORDERS) - 1, 4).double()
    truth = permutations_4[y]
    standing = (
        (torch.from_numpy(np.stack(current)) == truth.argmax(-1)).double().mean(-1)
    )
    result = {
        "matches": len(matches),
        "seeds": len(seeds),
        "nonterminal_rounds": len(y),
        "current_rank_accuracy": float(w @ standing / w.sum()),
    }
    metrics = []
    for name, x in [
        ("board", state),
        ("board_and_history", torch.cat((state, history), -1)),
    ]:
        pred = torch.zeros(len(y), 24, dtype=torch.double)
        for fold in range(4):
            train = folds != fold
            pred[~train] = predict(train, x, y, w)
        marginal = torch.einsum("nk,ksr->nsr", pred, permutations_4)
        brier = (marginal - truth).square().sum(-1).mean(-1)
        nll = -(truth * marginal.log()).sum(-1).mean(-1)
        acc = (marginal.argmax(-1) == truth.argmax(-1)).double().mean(-1)
        result[name] = {
            k: float(w @ v / w.sum())
            for k, v in (("nll", nll), ("brier", brier), ("accuracy", acc))
        }
        metrics.append(nll)
    # Paired seed-block resampling of held-out losses, without refitting.
    diff = metrics[1] - metrics[0]
    block = torch.zeros(len(seeds), dtype=w.dtype)
    num = block.scatter_add(0, group, w * diff).numpy()
    den = block.scatter_add(0, group, w).numpy()
    draw = np.random.default_rng(1223).integers(len(seeds), size=(5000, len(seeds)))
    result["history_minus_board_nll_95"] = np.quantile(
        num[draw].sum(1) / den[draw].sum(1), [0.025, 0.975]
    ).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    games = [json.loads(path.read_text())["match"] for path in args.replays]
    report = evaluate(games)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
