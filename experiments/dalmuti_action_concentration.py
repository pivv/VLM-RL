"""Audit H's action preferences, keeping the conditional legal-action head frozen."""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from experiments.dalmuti_goal_eval import load, load_league
from experiments.dalmuti_hand_dependency import held_out, variants
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from vlm_rl.envs.dalmuti import JESTER


def _mask_actor_strategy(module, args):
    # Only this MLP sees the masked strategy. The critic receives the original sum.
    action, context, strategy = args[0].chunk(3, dim=-1)
    return (torch.cat((action, context, torch.zeros_like(strategy)), dim=-1),)


def actor_gate_off(policy):
    """Equivalent to closing all gates on the actor side of the shared readout."""
    if policy.gated is None:
        raise ValueError("expected a gated policy")
    model = deepcopy(policy)
    model.gated.action.register_forward_pre_hook(_mask_actor_strategy)
    return model


@torch.no_grad()
def policies(h):
    arms = variants(h)
    no_hand = arms["no_hand_paths"]
    no_groups = arms["no_slots"]
    sum_only = deepcopy(no_groups)
    sum_only.gated.reread = None
    legal = deepcopy(no_hand)
    # Both the context and the strategy are exactly zero for every move.
    # Learned action embeddings, residual MLP, biases and the legal tree remain.
    legal.context[-1].weight.zero_()
    legal.context[-1].bias.zero_()
    return {
        "full": h,
        "actor_gate_off": actor_gate_off(h),
        "no_slots": no_groups,
        "sum_only": sum_only,
        "no_hand_paths": no_hand,
        "legal_only": legal,
    }


def record(summary, o, choice):
    if len(o.choices) < 2 or o.choices[0].kind not in ("play", "pass"):
        return
    phase = "response" if o.table else "lead"
    row = summary[phase]
    a = o.choices[choice]
    row["n"] += 1
    if a.kind == "pass":
        row["pass"] += 1
        return
    row["play"] += 1
    rank = a.cards[0]
    row[f"rank_{rank}"] += 1
    ranks = {c.cards[0] for c in o.choices if c.cards and c.cards[0] != JESTER}
    if len(ranks) > 1:
        row["rank_choice"] += 1
        row["weakest"] += int(rank == max(ranks))
        row["strongest"] += int(rank == min(ranks))
    if phase == "lead":
        sizes = {len(c.cards) for c in o.choices}
        if len(sizes) > 1:
            row["size_choice"] += 1
            row["most"] += int(len(a.cards) == max(sizes))
            row["multi"] += int(len(a.cards) > 1)
        same = {len(c.cards) for c in o.choices if c.cards[0] == rank}
        if len(same) > 1:
            row["same_rank_choice"] += 1
            row["same_rank_most"] += int(len(a.cards) == max(same))


@torch.inference_mode()
def games(root, models, league, seed, shard):
    ref = json.loads(
        (root / "hand-dependency" / f"games-{seed}-{shard}.json").read_text()
    )
    schedule = [(r["seed"], r["players"], r["start"] - 1) for r in ref]
    if len(schedule) != 300:
        raise ValueError("incomplete paired reference")
    pool = load_league(league)
    pool.models = {k: SharedOpponent(m) for k, m in pool.models.items()}
    sampled = {k: defaultdict(Counter) for k in models}

    def collect(k, obs, moves):
        for o, i in zip(obs, moves, strict=True):
            record(sampled[k], o, i)

    result = play_deals(models, pool, schedule, 50, on_moves=collect)
    for i, r in enumerate(ref):
        n = r["players"]
        for k, m in result.items():
            place = n - round(m["outcomes"][i][0] * (n - 1))
            reference = "no_slots" if k == "actor_gate_off" else k
            if reference in r["places"] and place != r["places"][reference]:
                raise ValueError(f"rank mismatch for {k}, deal {r['seed']}")
            r["places"][k] = place
        r["places"] = {k: r["places"][k] for k in models}
    return {"rows": ref, "sampled": sampled}


@torch.inference_mode()
def fixed_states(models, archive):
    """Separate concentration at states from frequency of visiting those states."""
    result = {k: defaultdict(Counter) for k in models}
    for phase, states in held_out(archive).items():
        for start in range(0, len(states), 48):
            batch = states[start : start + 48]
            x = models["full"]._inputs(batch)
            logits, value = models["full"](x)
            ref = logits.softmax(-1)
            for key, m in models.items():
                if key == "actor_gate_off":
                    masked, preserved = m(x)
                    torch.testing.assert_close(value, preserved, rtol=0, atol=0)
                    torch.testing.assert_close(
                        masked, models["no_slots"](x)[0], rtol=0, atol=0
                    )
                    p = masked.softmax(-1)
                else:
                    p = ref if key == "full" else m(x)[0].softmax(-1)
                top, idx = p.max(1)
                for o, i in zip(batch, idx.tolist(), strict=True):
                    record(result[key], o, i)
                c = result[key][phase]
                c["top_mass"] += top.double().sum().item()
                c["top_90"] += int((top >= 0.9).sum())
                c["top_changed"] += int((idx != ref.argmax(1)).sum())
                c["tv"] += (p - ref).abs().double().sum().item() / 2
                c["legal"] += sum(len(o.choices) for o in batch)
                counts = torch.tensor([len(o.choices) for o in batch])
                entropy = -(p * p.clamp_min(1e-30).log()).sum(1)
                c["relative_entropy"] += (entropy / counts.log()).double().sum().item()
                if phase == "response":
                    c["pass_mass"] += p[:, 0].double().sum().item()
                    c["multi_play"] += int((counts > 2).sum())
                    c["top_play_changed"] += int(
                        (p[:, 1:].argmax(1) != ref[:, 1:].argmax(1)).sum()
                    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-gated-scratch"))
    p.add_argument(
        "--league", type=Path, default=Path("runs/league-ZQlWHu/split-32x2-128-700.pt")
    )
    p.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    choices = p.add_mutually_exclusive_group(required=True)
    choices.add_argument("--shard", type=int, choices=(0, 1, 2))
    choices.add_argument("--probe", type=Path, metavar="ARCHIVE")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.root / "action-concentration"
    out.mkdir(exist_ok=True)
    models = policies(load(args.root / f"gated-{args.seed}" / "update-00000600.pt"))
    if args.probe:
        path = out / f"probe-{args.seed}.json"
        result = fixed_states(models, args.probe)
    else:
        path = out / f"games-{args.seed}-{args.shard}.json"
        result = games(args.root, models, args.league, args.seed, args.shard)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    main()
