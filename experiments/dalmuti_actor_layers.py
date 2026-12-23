"""Diagnose state variation in saved Dalmuti actors, without playing any games."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_token_probe import ARCHIVE, MODELS, calibration


def centered_components(scores):
    # Constants across siblings vanish when the action tree normalizes each choice.
    return torch.cat(
        [x - x.mean(-1, keepdim=True) for x in scores.split((2, 13, 14, 3), -1)], -1
    )


def layers(model, x, *, slot=None):
    """Follow the actual selected token. Average over routes for the sampling actor."""
    t = model.towers
    tokens, pad = model.state_tokens(x)
    state = t.first(tokens, src_key_padding_mask=pad)
    selected, _, scores, candidates = t.route(state, pad)
    if slot is not None:
        if not 1 <= slot < candidates.size(1):
            raise ValueError("invalid autonomous slot")
        strategies = candidates[:, slot : slot + 1]
        weights = state.new_ones((len(state), 1))
    elif model.config["context"] == "ste":
        strategies = selected
        weights = state.new_ones((len(state), 1))
    else:
        strategies = candidates[:, 1:]
        weights = (scores[:, 1:] / t.gate.temperature).softmax(1)
    result = {"first_global": state[:, 0], "critic": t.critic_state(tokens, pad)}
    route_values = {"strategy": strategies}
    n, k, d = strategies.shape
    actor = torch.cat(
        (strategies.reshape(n * k, 1, d), state.repeat_interleave(k, 0)), dim=1
    )
    padding = F.pad(pad.repeat_interleave(k, 0), (1, 0), value=False)
    for i, block in enumerate(t.actor_blocks, 1):
        actor = block(actor, src_key_padding_mask=padding)
        route_values[f"block_{i}"] = actor[:, 0].reshape(n, k, d)
    out = actor[:, 0]
    for key, op in zip(("norm", "linear", "gelu"), model.actor, strict=True):
        out = op(out)
        route_values[key] = out.reshape(n, k, d)
    raw = model.conditional.heads(out).reshape(n, k, -1)
    route_values["logits"] = raw
    route_values["relative_logits"] = centered_components(raw)
    for key, val in route_values.items():
        result[key] = (weights.unsqueeze(-1) * val).sum(1)
    return result


def variation(x):
    """Centered energy and rank are different. Report both, as well as raw scale."""
    x = x.double()
    dx = x - x.mean(0)
    rms = x.square().mean().sqrt()
    sd = dx.square().mean().sqrt()
    eig = torch.linalg.eigvalsh(dx.T @ dx).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-24)
    return {
        "rms": float(rms),
        "state_sd": float(sd),
        "relative_sd": float(sd / rms.clamp_min(1e-12)),
        "effective_rank": float((-torch.special.xlogy(p, p).sum()).exp())
        if eig.sum() > 1e-24
        else 0.0,
    }


@torch.inference_mode()
def features(model, obs, slot=None):
    stats = {}
    for start in range(0, len(obs), 64):
        x = model._inputs(obs[start : start + 64])
        for key, v in layers(model, x, slot=slot).items():
            stats.setdefault(key, []).append(v)
    return {k: torch.cat(v) for k, v in stats.items()}


def targets(obs):
    # Observable labels only. Nothing is fed into the policy or used to tune it.
    return torch.tensor(
        [
            [
                len(o.hand),
                o.hand.count(12),
                min(n for s, n in enumerate(o.sizes) if s != o.seat and n > 0),
            ]
            for o in obs
        ],
        dtype=torch.float64,
    )


def decode(train, x, y, labels):
    """Ridge regression with per-feature scaling from the fit split only."""
    center = train.mean(0)
    scale = train.std(0, correction=0).clamp_min(1e-8)
    a = ((train - center) / scale).double()
    b = ((x - center) / scale).double()
    w = torch.linalg.solve(a.T @ a + torch.eye(a.size(1)), a.T @ (y - y.mean(0)))
    pred = b @ w + y.mean(0)
    err = (labels - pred).square().sum(0)
    total = (labels - labels.mean(0)).square().sum(0)
    return dict(
        zip(
            ("hand_size", "twelves", "min_opponent_hand"),
            (1 - err / total).tolist(),
            strict=True,
        )
    )


@torch.inference_mode()
def measure(model, obs, fit, slot=None):
    x = features(model, obs, slot)
    train = features(model, fit, slot)
    y, labels = targets(fit), targets(obs)
    return {
        k: {**variation(v), "r2": decode(train[k], v, y, labels)} for k, v in x.items()
    }


@torch.inference_mode()
def head_stats(head):
    # Remove the four unidentifiable group offsets from both W and b.
    w = centered_components(head.weight.T).T.double()
    b = centered_components(head.bias).double()
    energy = torch.linalg.svdvals(w).square()
    return {
        "leading_fraction": float(energy[0] / energy.sum().clamp_min(1e-24)),
        "bias_rms": float(b.square().mean().sqrt()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--out", type=Path, default=Path("runs/dalmuti-actor-layers"))
    p.add_argument("--steps", nargs="+", type=int, default=[0, 20, 80, 160, 320, 600])
    p.add_argument(
        "--policies", nargs="+", choices=("ste", "sample"), default=("ste", "sample")
    )
    p.add_argument("--slot", type=int)
    p.add_argument(
        "--limit", type=int, default=1024, help="0 uses the entire held-out set"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    groups = held_out(ARCHIVE)
    obs = groups["lead"] + groups["response"]
    indices = torch.randperm(len(obs), generator=torch.Generator().manual_seed(391))
    obs = [obs[i] for i in indices[: args.limit or None].tolist()]
    seen = set(obs)
    fit = [o for o in calibration(ARCHIVE) if o not in seen]
    args.out.mkdir(exist_ok=True, parents=True)
    for key in args.policies:
        for step in args.steps:
            path = Path("runs") / f"{MODELS[key]}-{args.replica}/update-{step:08d}.pt"
            model = load(path)
            if (
                not model.ste
                or model.towers.gate.ready
                or model.config["context"] != key
            ):
                raise ValueError("expected autonomous gate")
            report = {
                "seed": 200 + args.replica,
                "games": step * 10,
                "slot": args.slot,
                "n": len(obs),
                "fit_n": len(fit),
                "head": head_stats(model.conditional.heads),
                "layers": measure(model, obs, fit, args.slot),
            }
            name = f"{key}-{args.replica}-{step:04d}.json"
            (args.out / name).write_text(json.dumps(report, indent=2))
            print(name, flush=True)


if __name__ == "__main__":
    main()
