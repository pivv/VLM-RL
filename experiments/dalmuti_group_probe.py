"""Does an unplayable set affect decisions to spend one of its cards now?"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_goal_eval import load
from vlm_rl.envs.dalmuti import JESTER, Action, Event, Observation


def candidates(o):
    """A response could break a larger all-natural set. Never remove a legal move."""
    if not o.table or o.choices[0].kind != "pass":
        return []
    playable = {a.cards[0] for a in o.choices if a.kind == "play"}
    return [
        (r, n)
        for r, n in sorted(Counter(o.hand).items())
        if r != JESTER and r in playable and n > len(o.table)
    ]


def hide_set(inputs, targets):
    tokens, lengths, groups = inputs
    rank, size, wild, legal = groups.features.unbind(-1)
    r, n = torch.tensor(targets, device=rank.device).T
    hidden = (rank == r[:, None]) & (size == n[:, None]) & (wild == 0) & (legal == 0)
    if not hidden.sum(1).eq(1).all():
        raise ValueError("expected exactly one blocked set per example")
    # An empty membership masks the key in GroupReadout. The hand, candidate
    # queries, other sets and action indices stay exactly the same.
    masked = groups.members.masked_fill(hidden[..., None], 0)
    return tokens, lengths, groups._replace(members=masked)


@torch.inference_mode()
def measure(model, rows):
    records = []
    for start in range(0, len(rows), 48):
        block = rows[start : start + 48]
        obs, targets, controls = zip(*block, strict=True)
        x = model._inputs(obs)
        orig, masked, other = [
            model(batch)[0].softmax(-1).double()
            for batch in (x, hide_set(x, targets), hide_set(x, controls))
        ]
        for i, (o, (r, n), control) in enumerate(block):
            take = [j for j, a in enumerate(o.choices) if a.cards and a.cards[0] == r]
            p, q, c = [a[i, take].sum().item() for a in (orig, masked, other)]
            records.append(
                {
                    "copies": n,
                    "reply": len(o.table),
                    "p": p,
                    "masked": q,
                    "other": c if control[0] != r else None,
                    "tv": (orig[i] - masked[i]).abs().sum().item() / 2,
                    "flip": int(orig[i].argmax() != masked[i].argmax()),
                }
            )
    return records


def summarize(rows):
    if not rows:
        return {"n": 0}
    changes = [r["p"] - r["masked"] for r in rows]
    control = [r["other"] - r["masked"] for r in rows if r["other"] is not None]
    return {
        "n": len(rows),
        "mean_take": fmean(r["p"] for r in rows),
        "mean_masked": fmean(r["masked"] for r in rows),
        "delta": fmean(changes),
        "abs_delta": fmean(map(abs, changes)),
        "mean_tv": fmean(r["tv"] for r in rows),
        "argmax_change": sum(r["flip"] for r in rows),
        "controls": len(control),
        "other_minus_masked": fmean(control) if control else None,
    }


@torch.inference_mode()
def ablate(model, states):
    tv = [[], []]
    flip = [0, 0]
    for j in range(0, len(states), 48):
        subset = states[j : j + 48]
        x = model._inputs(subset)
        tokens, lengths, g = x
        # Only mask keys for groups that cannot be played. Keep all legal moves intact.
        blocked = g._replace(
            members=g.members.masked_fill(g.features[..., 3:].eq(0), 0)
        )
        # Index 0 means no group readout in the actor, while preserving critic outputs.
        disabled = g._replace(indices=torch.zeros_like(g.indices))

        ref = model(x)[0].softmax(-1)
        for k, alt in enumerate((blocked, disabled)):
            policy = model((tokens, lengths, alt))[0].softmax(-1)
            tv[k].extend((ref - policy).abs().sum(1).div(2).tolist())
            flip[k] += int((policy.argmax(1) != ref.argmax(1)).sum())
    return [
        {"n": len(states), "tv": fmean(a) if a else None, "flip": f}
        for a, f in zip(tv, flip, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    states = []
    with torch.serialization.safe_globals([Observation, Action, Event]):
        for mode in ("both", "none"):
            for i in range(1, 4):
                _, obs = torch.load(
                    args.archive / f"probe-{mode}-{i}-test.pt", weights_only=True
                )
                for o in obs:
                    options = candidates(o)
                    if options:
                        states.append(o)
                    for j, target in enumerate(options):
                        # Compare removing a different blocked group in the same
                        # observation, when available. Counts may differ.
                        rows.append((o, target, options[(j + 1) % len(options)]))
    data = []
    report = {
        "states": len(states),
        "targets": len(rows),
        "seeds": [],
        "blocked_only": [],
        "all_actor_groups": [],
    }
    for i in range(1, 4):
        path = args.groups / f"groups-{i}/update-{args.update:08d}.pt"
        model = load(path)
        seed_rows = measure(model, rows)
        blocked, disabled = ablate(model, states)
        report["blocked_only"].append(blocked)
        report["all_actor_groups"].append(disabled)
        report["seeds"].append(summarize(seed_rows))
        print(i, report["seeds"][-1], flush=True)
        data.extend(seed_rows)
    report["all"] = summarize(data)
    report["triple_vs_single"] = summarize(
        [r for r in data if r["copies"] == 3 and r["reply"] == 1]
    )
    print(report["triple_vs_single"])
    out = args.groups / f"blocked-set-{args.update}.json"
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
