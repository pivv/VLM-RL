"""Measure what the frozen Transformer retains before its final action projection."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from experiments.dalmuti_counterfactual import load, replay
from experiments.dalmuti_opportunity_features import replay_bank


def readout(x, y, q, ridge=1.0):
    """One ridge probe per output. Fit scaling and intercept on historical deals only."""
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.01)
    a = ((x - mean) / scale).double()
    b = y.double()
    w = torch.linalg.solve(
        a.T @ a + ridge * torch.eye(a.shape[1]), a.T @ (b - b.mean(0))
    )
    return ((q - mean) / scale).double() @ w + b.mean(0)


def stats(y, estimate):
    if not y.numel():
        return {"n": 0, "correct": 0, "mae": None}
    err = (estimate - y).abs()
    return {
        "n": y.numel(),
        "correct": int((estimate.round() == y).sum()),
        "mae": float(err.mean()),
    }


@torch.no_grad()
def activations(model, observations):
    blocks = []
    for start in range(0, len(observations), 32):
        obs = observations[start : start + 32]
        x = model._inputs(obs)
        mem, mask, q, invalid, actor_in, value = model.head_features(x)
        hidden = model.actor[:-1](actor_in)
        logits = model.action_logits(x, hidden, invalid)
        mem = mem.masked_fill(mask.unsqueeze(-1), 0)
        seats, ranks, hand, hist = mem[:, 1:].split(x[1][:-1], dim=1)
        pooled = torch.cat(
            [
                mem[:, 0],
                seats[:, 0],
                seats[:, 1],
                seats[:, 1:].sum(1),
                ranks.sum(1),
                hand.sum(1),
                hist[:, 0],
                hist[:, 1:].sum(1),
            ],
            dim=1,
        )
        # A single shared readout for all physical hand tokens and all candidate moves.
        # The labels are used only by the diagnostic, never fed to the actor.
        cards = [
            (i, j, o.hand.count(r))
            for i, o in enumerate(obs)
            for j, r in enumerate(o.hand)
        ]
        moves = [
            (i, j, len(a.cards), o.hand.count(a.cards[0]))
            for i, o in enumerate(obs)
            for j, a in enumerate(o.choices)
            if not o.table and a.kind == "play"
        ]
        i, j, n = torch.tensor(cards, dtype=torch.long).reshape(-1, 3).T
        s, t, m, held = torch.tensor(moves, dtype=torch.long).reshape(-1, 4).T
        # Within one rank, compare different submission sizes in the same state.
        # The ordering of the two candidates carries no feature information.
        pairs = [
            (i, j, k, len(a.cards) - len(b.cards))
            for i, o in enumerate(obs)
            if not o.table and o.choices[0].kind == "play"
            for (j, a), (k, b) in combinations(enumerate(o.choices), 2)
            if a.cards[0] == b.cards[0] and len(a.cards) != len(b.cards)
        ]
        row, left, right, diff = torch.tensor(pairs, dtype=torch.long).reshape(-1, 4).T
        blocks.append(
            {
                "cls": mem[:, 0],
                "pooled": pooled,
                "hand_sum": hand.sum(1),
                "value": value[:, None],
                "ranks": ranks,
                "hand": hand[i, j],
                "copies": n,
                "query": q[s, t],
                "actor_in": actor_in[s, t],
                "hidden": hidden[s, t],
                "length": m,
                "held": held,
                "logit": logits[s, t, None],
                "pair_in": actor_in[row, left] - actor_in[row, right],
                "pair_hidden": hidden[row, left] - hidden[row, right],
                "pair_logit": (logits[row, left] - logits[row, right])[:, None],
                "pair_diff": diff,
                "counts": torch.tensor(
                    [[o.hand.count(r) for r in range(1, 14)] for o in obs]
                ),
            }
        )
        # Isolate the actual projections before adding action context or CLS value.
        for name, layer in (
            ("actor_sum", model.actor_hand),
            ("critic_sum", model.critic_hand),
        ):
            if layer is not None:
                blocks[-1][name] = layer(blocks[-1]["hand_sum"])
    return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}


def count_metrics(y, pred):
    return {
        "all_ranks": stats(y, pred),
        "present": stats(y[y > 0], pred[y > 0]),
        "three_plus": stats(y[y >= 3], pred[y >= 3]),
        "twelves": stats(y[:, 11], pred[:, 11]),
        "five_plus_twelves": stats(y[y[:, 11] >= 5, 11], pred[y[:, 11] >= 5, 11]),
        "joker": stats(y[:, 12], pred[:, 12]),
        "full_hand": int((y == pred.round()).all(1).sum()),
    }


def evaluate(old, new, ridge=1.0):
    y = old["counts"]
    truth = new["counts"]
    report = {}
    labels = torch.cat([y, y.sum(1, keepdim=True)], dim=1)
    for key in ("cls", "hand_sum", "pooled", "actor_sum", "critic_sum", "value"):
        if key not in old:
            continue
        p = readout(old[key], labels, new[key], ridge)
        report[key] = count_metrics(truth, p[:, :13])
        report[key]["total"] = stats(truth.sum(1), p[:, 13])
    # Test each contextual rank token independently, with one shared decoder.
    r = readout(
        old["ranks"].flatten(0, 1), y.flatten(), new["ranks"].flatten(0, 1), ridge
    )
    report["rank_token"] = count_metrics(truth, r.view_as(truth))
    for key, label in (
        ("hand", "copies"),
        ("query", "length"),
        ("actor_in", "length"),
        ("hidden", "length"),
        ("logit", "length"),
    ):
        pred = readout(old[key], old[label], new[key], ridge)
        v = new[label]
        report[key] = {
            "all": stats(v, pred),
            "three_plus": stats(v[v >= 3], pred[v >= 3]),
        }
    # For the same leads, distinguish the proposed length (including wilds)
    # from the number of cards held of the leading printed rank.
    for key in ("query", "actor_in", "hidden"):
        pred = readout(old[key], old["held"], new[key], ridge)
        v = new["held"]
        report[key]["held"] = stats(v, pred)
        report[key]["held_three_plus"] = stats(v[v >= 3], pred[v >= 3])
    for key in ("pair_in", "pair_hidden", "pair_logit"):
        x = old[key]
        d = old["pair_diff"]
        pred = readout(torch.cat([x, -x]), torch.cat([d, -d]), new[key], ridge)
        report[key] = stats(new["pair_diff"], pred)
        report[key]["sign_correct"] = int(
            (pred.sign() == new["pair_diff"].sign()).sum()
        )
    # Direct preferences from the frozen PPO scores, without fitting a decoder.
    gap = new["pair_logit"].flatten() * new["pair_diff"].sign()
    report["policy"] = {
        "pairs": len(gap),
        "prefers_smaller": int((gap < 0).sum()),
        "prefers_larger": int((gap > 0).sum()),
        "mean_larger_probability": float(gap.double().sigmoid().mean())
        if len(gap)
        else None,
        "within_five_percent": int(((-gap.abs()).exp() >= 0.95).sum()),
    }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "historical", "original", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--replay-checkpoint",
        type=Path,
        help="Original actor that generated the recorded deals",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load(args.checkpoint).requires_grad_(False)
    ids, ref = replay_bank(args.historical, args.original)
    original_actor = load(args.replay_checkpoint) if args.replay_checkpoint else model
    roots = replay(original_actor, args.source, autonomous=True)
    train = activations(model, [s.obs for s in ref])
    test = activations(model, [s.obs for s in roots])
    result = {
        "history_deals": len(set(ids)),
        "history_obs": len(ref),
        "test_deals": len({s.deal for s in roots}),
        "test_obs": len(roots),
        "metrics": evaluate(train, test),
        "weak_ridge": evaluate(train, test, 1e-5),
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(result)
