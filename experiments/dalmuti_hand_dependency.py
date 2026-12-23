"""Frozen H policy interventions. Keep public counts, legal moves and learned heads intact."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from vlm_rl.envs.dalmuti import Action, Event, Observation


def shared_read(output, valid):
    """Keep the same hand-dependent residual for every legal action in a state."""
    vectors, weights = output
    pooled = vectors.masked_fill(~valid[..., None], 0).sum(1, keepdim=True)
    return pooled / valid.sum(1)[:, None, None], weights


class SharedReread:
    """Inference only. Average over the valid queries, before the residual add."""

    def __init__(self, policy):
        self.policy = policy

    def _inputs(self, obs):
        return self.policy._inputs(obs)

    def __call__(self, inputs):
        x, lengths = inputs[:2]
        valid = x[:, -lengths[-1] :, 3].ne(0)
        with self.policy.gated.reread.register_forward_hook(
            lambda module, args, out: shared_read(out, valid)
        ):
            return self.policy(inputs)


@torch.no_grad()
def variants(policy):
    if getattr(policy.gated, "reread", None) is None:
        raise ValueError("expected H with a final hand read")
    models = {"full": policy}
    width = policy.config["width"]
    for key in ("no_sum", "no_slots", "no_reread", "no_hand_paths"):
        m = deepcopy(policy)
        if key in ("no_sum", "no_hand_paths"):
            # Input blocks are game, players, counts, hand sum, history.
            m.context[0].weight[:, 3 * width : 4 * width].zero_()
        if key in ("no_slots", "no_hand_paths"):
            # Remove the entire gated sum, including the attention's learned bias.
            m.gated.read.out_proj.weight.zero_()
            m.gated.read.out_proj.bias.zero_()
        if key in ("no_reread", "no_hand_paths"):
            m.gated.reread = None
        models[key] = m
    models["shared_reread"] = SharedReread(deepcopy(policy))
    return models


@torch.no_grad()
def slot_variants(policy):
    """Remove one path at a time on frozen K/L models, without changing the gates."""
    if not policy.slot_cross:
        raise ValueError("expected learned-slot residuals")
    no_skip = deepcopy(policy)
    layer = no_skip.gated
    original = layer.strategies
    # Keep the slot inside the context MLP and optional attention query.
    # Subtract only its direct contribution to the pre-gate representation.
    layer.strategies = lambda *args: original(*args) - layer.slots
    no_final = deepcopy(policy)
    no_final.gated.final_read.out_proj.weight.zero_()
    arms = {"full": policy, "no_skip": no_skip, "no_final_read": no_final}
    if policy.gated.slot_read is not None:
        no_first = deepcopy(policy)
        no_first.gated.slot_read = None
        arms["no_slot_read"] = no_first
    return arms


@torch.inference_mode()
def games(root, league, seed, shard):
    source = root / "paired-00000600" / f"eval-{seed}-{shard}.json"
    reference = json.loads(source.read_text())
    if len(reference) != 300:
        raise ValueError("missing paired reference deals")
    schedule = [(r["seed"], r["players"], r["start"] - 1) for r in reference]
    policy = load(root / f"gated-{seed}" / "update-00000600.pt")
    pool = load_league(league)
    pool.models = {k: SharedOpponent(v) for k, v in pool.models.items()}
    results = play_deals(variants(policy), pool, schedule, 50)
    rows = []
    for i, row in enumerate(reference):
        n = row["players"]
        places = {
            k: n - round(m["outcomes"][i][0] * (n - 1)) for k, m in results.items()
        }
        if places["full"] != row["arms"]["gated"]["place"]:
            raise ValueError(f"original H did not reproduce at deal {row['seed']}")
        rows.append(
            {"seed": row["seed"], "players": n, "start": row["start"], "places": places}
        )
    return rows


def held_out(archive):
    """Use the same six held-out files as the historical lead diagnostics."""
    examples = {"lead": [], "response": []}
    with torch.serialization.safe_globals([Observation, Action, Event]):
        for mode in ("both", "none"):
            for i in (1, 2, 3):
                _, obs = torch.load(
                    archive / f"probe-{mode}-{i}-test.pt", weights_only=True
                )
                for o in obs:
                    if len(o.choices) < 2:
                        continue
                    if not o.table and o.choices[0].kind == "play":
                        examples["lead"].append(o)
                    elif o.table and o.choices[0].kind == "pass":
                        examples["response"].append(o)
    return examples


@torch.inference_mode()
def probe(models, examples):
    """Measure policy and critic changes at exactly the same decisions."""
    result = {}
    for phase, states in examples.items():
        chunks = {k: [] for k in models}
        for j in range(0, len(states), 48):
            batch = states[j : j + 48]
            x = models["full"]._inputs(batch)
            z, v = models["full"](x)
            p = z.softmax(-1)
            target = torch.zeros_like(p, dtype=torch.bool)
            for i, o in enumerate(batch):
                for t, a in enumerate(o.choices):
                    target[i, t] = (
                        len(a.cards) >= 2 if phase == "lead" else a.kind == "pass"
                    )
            for k, m in models.items():
                y, w = (z, v) if k == "full" else m(x)
                q = y.softmax(-1)
                tv = (p - q).abs().sum(1) / 2
                changed = p.argmax(1) != q.argmax(1)
                stat = (q * target).sum(1).masked_fill(~target.any(1), torch.nan)
                metrics = [tv, changed, (v - w).abs(), stat]
                if phase == "response":
                    # These observations have pass at index 0, followed by plays.
                    switches = p.argmax(1).eq(0) != q.argmax(1).eq(0)
                    metrics.append(switches)
                chunks[k].append(torch.stack(metrics, 1))
        result[phase] = {}
        for k, pieces in chunks.items():
            tv, changed, dv, stat, *extra = torch.cat(pieces).double().T
            result[phase][k] = {
                "n": len(tv),
                "flip": int(changed.sum()),
                **({"pass_switches": int(extra[0].sum())} if extra else {}),
                "tv": float(tv.mean()),
                "value_mae": float(dv.mean()),
                "target_n": int(stat.isfinite().sum()),
                "multi" if phase == "lead" else "pass": float(stat.nanmean()),
            }
    return result


def summarize(out):
    by_seed = {
        s: [
            r
            for k in range(3)
            for r in json.loads((out / f"games-{s}-{k}.json").read_text())
        ]
        for s in (1, 2, 3)
    }
    rows = [r for sample in by_seed.values() for r in sample]
    if (
        any(len(g) != 900 for g in by_seed.values())
        or len({r["seed"] for r in rows}) != 2700
    ):
        raise ValueError("expected three sets of 900 different deals")
    probes = [json.loads((out / f"probe-{s}.json").read_text()) for s in by_seed]
    report = {"games": len(rows), "variants": {}}

    def outcomes(key):
        return {
            "outcomes": [
                (
                    (r["players"] - r["places"][key]) / (r["players"] - 1),
                    int(r["places"][key] == 1),
                    r["places"][key],
                    int(r["places"][key] == r["players"]),
                )
                for r in rows
            ]
        }

    baseline = outcomes("full")
    for key in rows[0]["places"]:
        places = [r["places"][key] for r in rows]
        record = {
            "wins": places.count(1),
            "first": places.count(1) / len(rows),
            "mean_place": fmean(places),
            "last": fmean(r["places"][key] == r["players"] for r in rows),
            "first_by_seed": [
                fmean(r["places"][key] == 1 for r in sample)
                for sample in by_seed.values()
            ],
        }
        if key != "full":
            record["minus_full"] = paired(
                outcomes(key),
                baseline,
                metrics=("score", "first", "mean_place", "last"),
            )
        for phase in ("lead", "response"):
            stats = [p[phase][key] for p in probes]
            totals = {
                k: sum(v[k] for v in stats)
                for k in ("n", "flip", "target_n", "pass_switches")
                if k in stats[0]
            }
            record[phase] = {
                **totals,
                "top_change": totals["flip"] / totals["n"],
                **{k: fmean(v[k] for v in stats) for k in stats[0] if k not in totals},
            }
        report["variants"][key] = record
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/dalmuti-gated-scratch"))
    p.add_argument(
        "--league", type=Path, default=Path("runs/league-ZQlWHu/split-32x2-128-700.pt")
    )
    p.add_argument("--seed", type=int, choices=(1, 2, 3))
    p.add_argument(
        "--slot-cross", type=int, metavar="UPDATE", help="probe K/L at this update"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=(0, 1, 2))
    mode.add_argument("--probe", type=Path, metavar="ARCHIVE")
    mode.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.seed is None and not args.summarize:
        p.error("supply --seed for games and probes")
    if args.slot_cross is not None and not args.probe:
        p.error("--slot-cross requires a fixed --probe archive")
    torch.set_num_threads(1)
    out = args.root / (
        "hand-dependency" if args.slot_cross is None else f"cross-{args.slot_cross:08d}"
    )
    out.mkdir(exist_ok=True)
    if args.summarize:
        path = out / "summary.json"
        rows = summarize(out)
    elif args.slot_cross is not None:
        path = out / f"probe-{args.seed}.json"
        fixed = held_out(args.probe)
        rows = {}
        for name in ("slot-once", "slot-twice"):
            model = load(
                args.root / f"{name}-{args.seed}" / f"update-{args.slot_cross:08d}.pt"
            )
            rows[name] = probe(slot_variants(model), fixed)
    elif args.probe:
        path = out / f"probe-{args.seed}.json"
        policy = load(args.root / f"gated-{args.seed}" / "update-00000600.pt")
        rows = probe(variants(policy), held_out(args.probe))
    else:
        path = out / f"games-{args.seed}-{args.shard}.json"
        rows = games(args.root, args.league, args.seed, args.shard)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(rows, indent=2 if args.summarize else None, allow_nan=False)
    )
    tmp.replace(path)


if __name__ == "__main__":
    main()
