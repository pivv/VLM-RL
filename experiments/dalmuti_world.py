"""Train a latent world model on logged learner decisions and real branches."""

import argparse
import json
from pathlib import Path

import torch

from experiments.dalmuti import ACTION_ID, load_policy
from experiments.dalmuti_successor import sample
from vlm_rl.envs.dalmuti import JESTER
from vlm_rl.world import LatentWorld


@torch.no_grad()
def encode(policy, rows):
    """Frozen Transformer representation of public state and a legal action.

    Keep contextual tokens in addition to the value readout. Pool by group to
    retain set size information without exposing any seat's private cards.
    """
    states, actions = [], []
    for i in range(0, len(rows), 32):
        chunk = rows[i : i + 32]
        x = policy._inputs([o for o, _ in chunk])
        mem, mask, queries, _ = policy._memory(x)
        mem = mem.masked_fill(mask.unsqueeze(-1), 0)
        sizes = x[1]
        seats, ranks, hand, history = mem[:, 1:].split(sizes[:-1], dim=1)
        states.append(
            torch.cat(
                [
                    mem[:, 0],
                    seats[:, 0],
                    seats[:, 1],
                    seats[:, 1:].sum(1),
                    ranks.sum(1),
                    hand.sum(1),
                    history[:, 0],
                    history[:, 1:].sum(1),
                ],
                dim=1,
            )
        )
        actions.append(queries[torch.arange(len(chunk)), [j for _, j in chunk]])
    return torch.cat(states), torch.cat(actions)


def dataset(encoder, examples):
    # Each sampled move and its alternative start from the same public state.
    z, a = encode(encoder, [(e.obs, e.action) for e in examples])
    done = torch.tensor([e.following is None for e in examples])
    future = torch.zeros_like(z)
    future[~done] = encode(
        encoder, [(e.following, 0) for e in examples if e.following is not None]
    )[0]
    moves = [e.obs.choices[e.action] for e in examples]
    return {
        "z": z,
        "a": a,
        "future": future,
        "done": done,
        "deal": torch.tensor([e.deal for e in examples]),
        "identity": torch.tensor([ACTION_ID[m] for m in moves]),
        "wild": torch.tensor([JESTER in m.cards for m in moves]),
        "next_lead": torch.tensor(
            [e.following is not None and not e.following.table for e in examples]
        ),
        "next_size": torch.tensor(
            [len(e.following.hand) if e.following else 0 for e in examples]
        ),
    }


def fit(data, mask):
    torch.manual_seed(567)
    model = LatentWorld(data["z"].size(1), data["a"].size(1))
    model.fit(*(data[k][mask] for k in ("z", "a", "future", "done", "deal")))
    return model.eval()


def probe(model, data, train, validation, test):
    """The two human-readable labels below are only used AFTER fitting dynamics."""
    z, a, y, done = (data[k] for k in ("z", "a", "future", "done"))
    pred = model(z, a)
    uncertainty = pred.disagreement
    limit = uncertainty[validation].quantile(0.90)
    counts = data["identity"][train].bincount(minlength=len(ACTION_ID))
    support = counts[data["identity"]]
    known = (support >= 5) & (uncertainty <= limit)
    # Same reference across variants. Only states actually visited by PPO.
    bank = z[
        (data["deal"] < data["deal"][validation].min())
        & (torch.arange(len(z)) % 2 == 0)
    ]
    actual = model.novelty(y[test], bank)
    estimated = model.novelty(pred.following[test], bank)
    valid = (~done[test]).reshape(-1, 2).all(1)
    safe = known[test].reshape(-1, 2).all(1)

    def pair_score(pairs):
        if not pairs.any():
            return {"pairs": 0}
        pred_delta = estimated.view(-1, 2)[pairs].diff(dim=1).flatten()
        true_delta = actual.view(-1, 2)[pairs].diff(dim=1).flatten()
        return {
            "pairs": int(pairs.sum()),
            "correct": float((0.5 + 0.5 * (pred_delta * true_delta).sign()).mean()),
            "gain_over_random": float((0.5 * pred_delta.sign() * true_delta).mean()),
        }

    real = model.normalize(y)
    forecast = model.normalize(pred.following)
    err = (forecast - real).square().mean(1)
    baseline = (model.normalize(z) - real).square().mean(1)
    rows = train & ~done
    labels = torch.stack([data["next_lead"].float(), data["next_size"].float()], dim=1)
    design = torch.cat([real[rows], torch.ones(int(rows.sum()), 1)], 1)
    weights = torch.linalg.solve(
        design.T @ design + torch.eye(design.size(1)), design.T @ labels[rows]
    )

    def readout(h, mask):
        out = h[mask] @ weights[:-1] + weights[-1]
        return {
            "lead_accuracy": float(
                ((out[:, 0] > 0.5) == data["next_lead"][mask]).float().mean()
            ),
            "hand_mae": float((out[:, 1] - data["next_size"][mask]).abs().mean()),
        }

    def group(mask):
        active = mask & ~done
        if not active.any():
            return {"n": 0}
        return {
            "n": int(active.sum()),
            "latent_mse": float(err[active].mean()),
            "relative_mse": float(err[active].mean() / baseline[active].mean()),
            "disagreement": float(uncertainty[active].mean()),
            "high_disagreement": float((uncertainty[active] > limit).float().mean()),
            "unseen": int((support[active] == 0).sum()),
            "trusted": int(known[active].sum()),
            **readout(forecast, active),
        }

    report = {
        "train_actions": int(train.sum()),
        "test_actions": int(test.sum()),
        "terminal_brier": float(
            (pred.terminal[test] - done[test].float()).square().mean()
        ),
        "next_state_probe": readout(real, test & ~done),
        "carry_probe": readout(model.normalize(z), test & ~done),
        "all": group(test),
        "wild": group(test & data["wild"]),
        "ordinary": group(test & ~data["wild"]),
        "novelty": pair_score(valid),
        "supported_novelty": pair_score(valid & safe),
    }
    return report, {
        "world": model.state_dict(),
        "config": model.config,
        "counts": counts,
        "limit": limit,
        "bank": bank,
    }


def experiment(encoder_path, data, out, train_end=200, test_start=240):
    train = data["deal"] < train_end
    test = data["deal"] >= test_start
    validation = ~(train | test)
    if not train.any() or not test.any() or not validation.any():
        raise ValueError("need separate train, calibration and test deals")
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, mask in [
        ("withheld", train & ~data["wild"]),
        ("ppo_only", train & (torch.arange(len(train)) % 2 == 0)),
        ("branched", train),
    ]:
        model = fit(data, mask)
        val = validation if name != "withheld" else (validation & ~data["wild"])
        report[name], saved = probe(model, data, mask, val, test)
        if name == "branched":
            encoder = load_policy(encoder_path)
            torch.save(
                {**saved, "attention": encoder.config, "model": encoder.state_dict()},
                out / "world.pt",
            )
        print(name, json.dumps(report[name]), flush=True)
    (out / "world.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("league", type=Path)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = dataset(load_policy(args.encoder), sample(args.league, 300))
    experiment(args.encoder, data, args.out)
