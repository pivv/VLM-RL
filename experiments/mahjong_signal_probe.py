"""Offline W audit. No optimizer, rollout, action labels or checkpoint writes."""

import argparse
import json
from pathlib import Path

import torch

from experiments.mahjong_curriculum import endgame_table
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_mixed import load
from vlm_rl.envs.mahjong import wait_profiles as wp

# Projections receiving the same data, each on its own tower. Measure the
# output gradient separately from the actual local effect (gradient x input).
PROJECTIONS = {
    "global": ("state", "critic_inputs.state"),
    "shape": ("shape_projection", "critic_inputs.shape_projection"),
    "safety": ("actor_safety", "critic_safety"),
    "opponents": ("actor_routes", "critic_routes"),
    "neighbors": ("neighborhood", "critic_features.neighborhood"),
    "beliefs": ("tile_beliefs", "critic_features.tile_beliefs"),
    "rules": ("actions.outcomes.project", "critic_features.actions.outcomes.project"),
    "own": ("actor_decoder.forecast.project", "critic_forecast.prospects"),
    "rank": ("actor_decoder.forecast.rank_project", "critic_forecast.rank_project"),
}


def cases(n, seed):
    result = {kind: [] for kind in ("discard", "riichi", "chi", "pon", "ron")}
    for i in range(n):
        base = seed + i * 8
        for kind, stage, offset in (
            ("discard", "pressure_drill", i % 8),
            ("riichi", "wait_drill", 2 * (i % 2)),
            ("pon", "call_drill", i % 2),
            ("chi", "call_drill", 2 + i % 2),
        ):
            table, _, pair = decision_table(base + offset, 169, stage, base)
            result[kind].append((table.observation, pair))
        table, _ = endgame_table(seed + i, 169, False, i % 3)
        result["ron"].append((table.observation, (0, 1)))
    return result


def signals(model, cases, discard=False):
    data = model._inputs([o for o, _ in cases])
    c = data[2]
    index = torch.arange(len(c))
    left, right = torch.tensor([pair for _, pair in cases]).unbind(1)
    seen = {}
    hooks = []
    projections = dict(PROJECTIONS)
    if model.wait_profiles:
        projections.update(
            wait_faces=("actor_wait", "critic_wait"),
            wait_river=("actor_wait_position", "critic_wait_position"),
            wait_prospects=(
                "actor_decoder.forecast.wait_project",
                "critic_forecast.early.wait_project",
            ),
        )
    if model.compact_waits:
        projections["wait_prospects"] = (
            "actor_decoder.forecast.project",
            "critic_forecast.early.project",
        )
    for key, paths in projections.items():
        for j, path in enumerate(paths):

            def save(module, args, output, key=(j, key)):
                seen[key] = (args[0], output, module)

            if model.independent_hand and j == 1 and key in ("own", "rank"):
                path = "critic_forecast.early." + (
                    "project" if key == "own" else "rank_project"
                )
            hooks.append(model.get_submodule(path).register_forward_hook(save))
    try:
        logits, v, q = model(data, action_values=True)
    finally:
        for handle in hooks:
            handle.remove()

    def logit(a):
        if not discard:
            return logits[index, a]
        # Compare tile marginals instead of single riichi/dama rows.
        same = c[..., 2] == c[index, a, 2, None]
        return logits.masked_fill(~same, -torch.inf).logsumexp(-1)

    odds = logit(right) - logit(left)
    if not torch.isfinite(odds).all():
        raise ValueError("probe selected a masked or missing choice")

    def flat(a):
        return a.detach().reshape(len(c), -1, a.size(-1))

    result = {}
    for name, objective, tower in (
        ("actor", odds, 0),
        ("v", v, 1),
        ("q_gap", q[index, right] - q[index, left], 1),
    ):
        outputs = [seen[tower, k][1] for k in projections]
        gradients = torch.autograd.grad(
            objective.sum(), outputs, retain_graph=name != "q_gap", allow_unused=True
        )
        rows = {}
        for key, g in zip(projections, gradients, strict=True):
            x, y, layer = seen[tower, key]
            if model.compact_waits and key in ("own", "wait_prospects"):
                # The shared linear output has the same upstream gradient.
                # Attribute each part using only its own columns.
                cols = (
                    slice(-wp.WIDTH, None)
                    if key == "wait_prospects"
                    else slice(None, -wp.WIDTH)
                )
                x = x[..., cols]
                y = torch.nn.functional.linear(x, layer.weight.detach()[:, cols])
            if g is None:
                rows[key] = None
                continue
            # Each projection is linear, called once, without cross-example
            # attention. d(score)/dW = sum_tokens g * x.T for each example.
            weight_grad = flat(g).transpose(1, 2) @ flat(x)
            rows[key] = {
                "grad": float(flat(g).flatten(1).norm(dim=1).mean()),
                "weight_grad": float(weight_grad.flatten(1).norm(dim=1).mean()),
                "local_effect": float((flat(y) * flat(g)).sum((1, 2)).abs().mean()),
            }
        result[name] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1000610000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    torch.set_num_threads(1)
    batch = cases(args.count, args.seed)
    for checkpoint in args.checkpoints:
        model = load(checkpoint).requires_grad_(True)
        if model.critic_features is None:
            parser.error("use a W or W0 checkpoint with an aligned critic")
        results = {k: signals(model, v, k == "discard") for k, v in batch.items()}
        print(
            json.dumps(
                {
                    "checkpoint": str(checkpoint),
                    "count": args.count,
                    "seed": args.seed,
                    "results": results,
                },
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
