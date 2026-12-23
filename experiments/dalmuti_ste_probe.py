"""Fixed-state diagnostics for hard Dalmuti strategy gates, without sampling actions."""

import argparse
import json
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_hand_dependency import held_out


@torch.inference_mode()
def probe(model, observations):
    """Compare top two routes on identical states. Count execution mass separately."""
    if not model.ste or not observations:
        raise ValueError("need a hard-gated policy and nonempty observations")
    t = model.towers
    tv, changed, routes, margins, execution = [], [], [], [], []
    for i in range(0, len(observations), 64):
        inputs = model._inputs(observations[i : i + 64])
        tokens, pad = model.state_tokens(inputs)
        state = t.first(tokens, src_key_padding_mask=pad)
        g, choices, scores, candidates = t.route(state, pad)
        if model.config["context"] == "sample":
            execution.append((scores / t.gate.temperature).softmax(-1))
        else:
            execution.append(choices)
        second = scores.masked_fill(choices.bool(), -torch.inf).argmax(-1)
        alt = candidates[torch.arange(len(second)), second][:, None]
        routes.append(scores.argmax(-1))
        margins.append(scores.amax(1) - scores.gather(1, second[:, None]).flatten())
        a = model.action_scores(model.actor_output(state, pad, g), inputs)
        b = model.action_scores(model.actor_output(state, pad, alt), inputs)
        tv.append(0.5 * (a.softmax(1) - b.softmax(1)).abs().sum(1))
        changed.append(a.argmax(1) != b.argmax(1))
    routes = torch.cat(routes)
    counts = routes.bincount(minlength=len(t.slots) + 1)
    freq = counts.float() / len(routes)
    mass = torch.cat(execution)
    usage = mass.mean(0)
    entropy = -torch.special.xlogy(usage, usage).sum()
    conditional = -torch.special.xlogy(mass, mass).sum(1).mean()
    return {
        # Legacy counts describe argmax, even for a stochastic policy.
        "execution": {
            "mean_probability": usage.tolist(),
            "effective_slots": float(entropy.exp()),
            "largest_share": float(usage.max()),
            "slot_state_mutual_information_nats": float(entropy - conditional),
        },
        "decisions": len(routes),
        "counts": counts.tolist(),
        "effective_slots": float((-torch.special.xlogy(freq, freq).sum()).exp()),
        "unused_regular": int((counts[1:] == 0).sum()),
        "largest_share": float(freq.max()),
        "mean_margin": float(torch.cat(margins).mean()),
        "runner_up_mean_tv": float(torch.cat(tv).mean()),
        "runner_up_top_action_changes": int(torch.cat(changed).sum()),
    }


@torch.inference_mode()
def all_slots(model, observations):
    """Force each regular strategy at the same state, leaving its cross-attention intact."""
    if not model.ste or not observations or model.towers.gate.ready:
        raise ValueError("need autonomous one-hot policy with teacher closed")
    t = model.towers
    changes, tv = [], []
    for i in range(0, len(observations), 64):
        x = model._inputs(observations[i : i + 64])
        tokens, pad = model.state_tokens(x)
        state = t.first(tokens, src_key_padding_mask=pad)
        _, _, scores, candidates = t.route(state, pad)
        probs = torch.stack(
            [
                model.action_scores(
                    model.actor_output(state, pad, g[:, None]), x
                ).softmax(-1)
                for g in candidates[:, 1:].unbind(1)
            ],
            dim=1,
        )
        best = scores[:, 1:].argmax(1)
        reference = probs[torch.arange(len(best), device=state.device), best]
        changes.append((probs.argmax(-1) != reference.argmax(-1)[:, None]).any(1))
        tv.append(0.5 * (probs - reference[:, None]).abs().sum(-1).amax(1))
    changed, distances = torch.cat(changes), torch.cat(tv)
    return {
        "decisions": len(changed),
        "any_top_action_changes": int(changed.sum()),
        "mean_max_tv_from_top_route": float(distances.mean()),
        "max_tv_from_top_route": float(distances.max()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--update", type=int, default=20)
    p.add_argument("--all-slots", action="store_true")
    p.add_argument("--policy", choices=("ste", "sample", "decoder"), default="ste")
    p.add_argument(
        "--archive", type=Path, default=Path("runs/dalmuti-hand-pool-scratch/growth")
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    groups = held_out(args.archive)
    diagnostic = all_slots if args.all_slots else probe
    prefix = "all-slots" if args.all_slots else "routes"
    results = {}
    for i in range(1, 4):
        ckpt = args.root / f"{args.policy}-{i}/update-{args.update:08d}.pt"
        model = load(ckpt)
        results[i] = {
            "config": model.config,
            **{phase: diagnostic(model, obs) for phase, obs in groups.items()},
        }
    (args.root / f"{prefix}-{args.update:08d}.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
