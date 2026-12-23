"""Compare Dalmuti PPO variants using original ranks and shared lead probes."""

import argparse
import json
from itertools import groupby
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from experiments.dalmuti_attention import HAND_POOL_MODES
from experiments.dalmuti_goal_eval import Sampler, load, load_league
from experiments.dalmuti_match import matches
from experiments.dalmuti_rank_penalty import ARMS
from experiments.dalmuti_review_eval import SharedOpponent

POOL_ARMS = ("base", *HAND_POOL_MODES[1:])
ORDERS = ("rank", "size", "slots")
CONDITIONAL_ARMS = (*ORDERS, *(f"{k}-matched" for k in ORDERS))
F_ARMS = ("slots-rank", "slots-rank-matched")
GATED_ARMS = ("slots-rank", "gated-skip", "gated")
STRATEGY_ARMS = ("gated", "strategy-hand")
SLOT_ARMS = ("slot-once", "slot-twice")
DUAL_ARMS = ("concat", "split", "split-legal")
AB_ARMS = ("split", "ab")


def conditional_config(name):
    variant = name.removesuffix("-matched")
    return {
        **(
            {"learned_slots": 8}
            if variant.startswith("slots")
            else {"group_attention": True}
        ),
        "action_order": "rank-first"
        if variant in ("rank", "slots-rank")
        else "size-first",
        "factor_prior": "matched" if name.endswith("-matched") else "balanced",
    }


def opportunity(obs):
    return (
        not obs.table
        and obs.choices[0].kind == "play"
        and any(len(m.cards) >= 2 for m in obs.choices)
    )


def probe(obs, logits):
    """Compare both whole policies and conditional preferences within the same rank."""
    lengths = [len(a.cards) for a in obs.choices]
    p = logits[: len(lengths)].softmax(-1).tolist()
    groups = {}
    for i, a in enumerate(obs.choices):
        groups.setdefault(a.cards[0], []).append(i)
    conditional = []
    for ids in groups.values():
        if len(ids) > 1:
            weights = logits[ids].softmax(-1).tolist()
            conditional.append(
                sum(v for j, v in zip(ids, weights, strict=True) if lengths[j] >= 2)
            )
    if not conditional:
        raise ValueError("expected a choice of sizes")
    return [
        sum(v for i, v in enumerate(p) if lengths[i] >= 2),
        sum(v * lengths[i] for i, v in enumerate(p)),
        fmean(conditional),
    ]


def evaluation_paths(args):
    """Keep a separate result directory for each fresh-training checkpoint."""
    for option, prefix, arms in (
        ("compare_slot_cross", "cross", SLOT_ARMS),
        ("compare_strategy_hand", "strategy", STRATEGY_ARMS),
        ("compare_dual", "dual", DUAL_ARMS),
        ("compare_ab", "ab", AB_ARMS),
    ):
        if not getattr(args, option, False):
            continue
        name = f"update-{args.scratch_update:08d}.pt"
        return args.out / f"{prefix}-{args.scratch_update:08d}", {
            k: args.out / f"{k}-{args.seed}" / name for k in arms
        }
    if getattr(args, "compare_gated", None) is not None:
        name = f"update-{args.scratch_update:08d}.pt"
        return args.out / f"paired-{args.scratch_update:08d}", {
            k: (args.compare_gated if k == "slots-rank" else args.out)
            / f"{k}-{args.seed}"
            / name
            for k in GATED_ARMS
        }
    if getattr(args, "compare_orders", None) is not None:
        simple, groups = args.compare_orders
        name = f"update-{args.scratch_update:08d}.pt"
        extra = getattr(args, "add_f", False)
        prefix = "factorial" if extra else "paired"
        variants = CONDITIONAL_ARMS + (F_ARMS if extra else ())
        return args.out / f"{prefix}-{args.scratch_update:08d}", {
            "base": simple / f"both-{args.seed}" / name,
            "groups": groups / f"groups-{args.seed}" / name,
            **{k: args.out / f"{k}-{args.seed}" / name for k in variants},
        }
    if getattr(args, "compare_groups", None) is not None:
        if args.scratch_update is None or args.base_vs_both:
            raise ValueError("group evaluation requires a paired scratch update")
        name = f"update-{args.scratch_update:08d}.pt"
        return args.out / f"vs-sum-{args.scratch_update:08d}", {
            "base": args.compare_groups / f"both-{args.seed}" / name,
            "groups": args.out / f"groups-{args.seed}" / name,
        }
    arms = POOL_ARMS if args.hand_pool else ARMS
    directory = args.out
    if args.base_vs_both:
        if not args.hand_pool or args.scratch_update is None:
            raise ValueError(
                "base vs both requires hand pooling runs and a checkpoint update"
            )
        arms = ("base", "both")
        directory = args.out / "growth"
    if args.scratch_update is None:
        return args.out, {k: args.out / f"{k}-{args.seed}.pt" for k in arms}
    # Zero projections give identical initial outputs under matched initialization.
    if args.scratch_update == 0:
        arms = ("base",)
    number = f"{args.scratch_update:08d}"
    paths = {
        k: args.out
        / f"{'none' if k == 'base' else k}-{args.seed}"
        / f"update-{number}.pt"
        for k in arms
    }
    return directory / f"eval-{number}", paths


def evaluation_arms(args, paths):
    # The initial zero projections make B and matched variants identical to A,
    # and E identical to D, up to rounding. Only measure distinct policies here.
    if getattr(args, "compare_orders", None) is not None and args.scratch_update == 0:
        return ("base", "rank", "size")
    return tuple(paths)


def append_f(previous, current):
    """Reuse paired A–E reports only when replaying the anchor reproduces them."""
    for key in ("seed", "players", "start"):
        if previous[key] != current[key]:
            raise ValueError(f"mismatched evaluation {key}")
    old = previous["arms"]["base"]
    new = current["arms"]["base"]
    if (
        any(old[k] != new[k] for k in ("place", "large", "opportunities"))
        or len(old["common"]) != len(new["common"])
        or not np.allclose(old["common"], new["common"], atol=1e-6, rtol=1e-6)
        or not np.isclose(old["first_value"], new["first_value"], atol=1e-6, rtol=1e-6)
    ):
        raise ValueError(
            f"original A evaluation did not reproduce for deal {previous['seed']}"
        )
    additions = {k: current["arms"][k] for k in F_ARMS}
    return {**previous, "arms": {**previous["arms"], **additions}}


@torch.inference_mode()
def evaluate(args):
    out, paths = evaluation_paths(args)
    out.mkdir(exist_ok=True, parents=True)
    arms = evaluation_arms(args, paths)
    previous = None
    if getattr(args, "add_f", False):
        # A also supplies the common lead observations for the two new actors.
        source = (
            args.out
            / f"paired-{args.scratch_update:08d}"
            / f"eval-{args.seed}-{args.shard}.json"
        )
        previous = json.loads(source.read_text())
        if len(previous) != 300:
            raise ValueError("incomplete reference shard")
        arms = ("base", *F_ARMS)
    models = {key: load(paths[key]) for key in arms}
    if arms in (DUAL_ARMS, AB_ARMS):
        base = models[arms[0]].config
        for key, model in models.items():
            context = key.removesuffix("-legal")
            if model.config != {**base, "architecture": "dual", "context": context}:
                raise ValueError(f"unexpected context for {key}")
            saved = torch.load(paths[key], map_location="cpu", weights_only=True)
            if saved["seed"] != 200 + args.seed or saved["invalid_coef"] != (
                0.01 if key == "split-legal" else 0.0
            ):
                raise ValueError(f"unexpected seed or loss weight for {key}")
    if arms == SLOT_ARMS:
        base = models[arms[0]].config
        if base.get("slot_cross") != 1 or models[arms[1]].config != {
            **base,
            "slot_cross": 2,
        }:
            raise ValueError(
                "expected matching single-read and double-read slot models"
            )
    if arms == STRATEGY_ARMS:
        base = models["gated"].config
        if (
            not base.get("reread_hand")
            or base.get("strategy_hand")
            or models["strategy-hand"].config != {**base, "strategy_hand": True}
        ):
            raise ValueError(
                "expected H and strategy-hand with matching encoder and action order"
            )
    if arms == GATED_ARMS:
        base = models["slots-rank"].config.copy()
        if base.pop("hand_pool", None) != "both" or any(
            base.get(k) != v for k, v in conditional_config("slots-rank").items()
        ):
            raise ValueError("expected the rank-first learned-slot baseline F")
        for k in arms[1:]:
            expected = dict(
                base, architecture="gated", layers=1, reread_hand=k == "gated"
            )
            if models[k].config != expected:
                raise ValueError(f"unexpected config for {k}")
    if (
        getattr(args, "compare_groups", None) is not None
        or getattr(args, "compare_orders", None) is not None
    ):
        base = models["base"].config
        if (
            base.get("hand_pool") != "both"
            or base.get("group_attention")
            or (
                "groups" in models
                and models["groups"].config != {**base, "group_attention": True}
            )
        ):
            raise ValueError(
                "expected matched Sum and Sum + group attention checkpoints"
            )
        if getattr(args, "compare_orders", None) is not None:
            for name in models.keys() - {"base", "groups"}:
                if models[name].config != {**base, **conditional_config(name)}:
                    raise ValueError(f"unexpected config for {name}")
    opponents = load_league(args.league)
    opponents.models = {k: SharedOpponent(m) for k, m in opponents.models.items()}
    result = []
    # Separate seed ranges for each training replica. All arms share each table.
    start = 2**56 + int(args.hand_pool) * 2**32 + args.seed * 2**22 + args.shard * 300
    for offset in range(0, 300, 50):
        ids = range(args.shard * 300 + offset, args.shard * 300 + offset + 50)
        deals = [
            (start + j, 4 + i % 5, (i // 5) % (4 + i % 5))
            for j, i in enumerate(ids, offset)
        ]
        samplers = [
            Sampler(m, "policy", [s for s, _, _ in deals]) for m in models.values()
        ]
        rows = [
            {
                "seed": s,
                "players": n,
                "start": initial + 1,
                "arms": {
                    key: {"large": 0, "opportunities": 0, "common": []} for key in arms
                },
            }
            for s, n, initial in deals
        ]
        anchors = []
        initial = {}

        def decide(
            indices,
            observations,
            rows=rows,
            samplers=samplers,
            anchors=anchors,
            initial=initial,
        ):
            actions = []
            for k, g in groupby(
                zip(indices, observations, strict=True), lambda x: x[0] // 50
            ):
                indices_k, obs = zip(*g, strict=True)
                local = [i % 50 for i in indices_k]
                moves = samplers[k](local, obs)
                for i, o, m in zip(local, obs, moves, strict=True):
                    if args.hand_pool:
                        initial.setdefault((k, i), o)
                    if opportunity(o):
                        row = rows[i]["arms"][arms[k]]
                        row["opportunities"] += 1
                        row["large"] += int(len(o.choices[m].cards) >= 2)
                        if k == 0:
                            anchors.append((i, o))
                actions.extend(moves)
            return actions

        tables = matches(None, opponents, deals * len(models), 1, decide=decide)
        for k, (key, model) in enumerate(models.items()):
            for row, table in zip(rows, tables[k * 50 : (k + 1) * 50], strict=True):
                row["arms"][key]["place"] = table.places[1]
            if args.hand_pool:
                # No learner decisions have been made yet. Check pairing before
                # scoring each critic against its own autonomous terminal points.
                first = [initial[k, i] for i in range(len(rows))]
                if any(o != initial[0, i] for i, o in enumerate(first)):
                    raise ValueError("initial observations differ between policies")
                _, values = model(model._inputs(first))
                for row, v in zip(rows, values.tolist(), strict=True):
                    row["arms"][key]["first_value"] = v
            for j in range(0, len(anchors), 64):
                group = anchors[j : j + 64]
                scores, _ = model(model._inputs([o for _, o in group]))
                for (i, o), logits in zip(group, scores, strict=True):
                    rows[i]["arms"][key]["common"].append(probe(o, logits))
        if previous is not None:
            rows = [append_f(previous[offset + i], row) for i, row in enumerate(rows)]
        result.extend(rows)
        if getattr(args, "compare_orders", None) is not None or arms in (
            GATED_ARMS,
            STRATEGY_ARMS,
            SLOT_ARMS,
            DUAL_ARMS,
            AB_ARMS,
        ):
            # Each batch remains a paired unit across all arms. A partial report
            # is kept separate from the complete 300-deal shard.
            partial = out / f"partial-{args.seed}-{args.shard}.json"
            tmp = partial.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(partial)
        print(args.seed, args.shard, len(result), flush=True)
    shard = out / f"eval-{args.seed}-{args.shard}.json"
    tmp = shard.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(shard)


def metrics(rows, key):
    arms = [r["arms"][key] for r in rows]
    places = np.array([a["place"] for a in arms])
    n = np.array([r["players"] for r in rows])
    initial = np.array([r["start"] for r in rows])
    opportunities = sum(a["opportunities"] for a in arms)
    common = [v for a in arms for v in a["common"]]
    stats = {
        "mean_place": float(places.mean()),
        "first": float((places == 1).mean()),
        "last": float((places == n).mean()),
        "bottom_two": float((places >= n - 1).mean()),
        "drop": float((places > initial).mean()),
        "lost_places": float(np.maximum(places - initial, 0).mean()),
        "score": float(((n - places) / (n - 1)).mean()),
        "opportunities": opportunities,
        "actual_multi": sum(a["large"] for a in arms) / opportunities,
        "common_n": len(common),
        "common_multi": fmean(p[0] for p in common),
        "common_cards": fmean(p[1] for p in common),
        "same_rank_multi": fmean(p[2] for p in common),
    }
    if "first_value" in arms[0]:
        values = np.array([a["first_value"] for a in arms])
        stats["first_value_mse"] = float(np.mean((values - (n - places)) ** 2))
    return stats


def differences(rows, key, reference="base"):
    # Resample paired deals, keeping all decisions in a deal together.
    rng = np.random.default_rng(299)
    game_keys = [
        "mean_place",
        "first",
        "last",
        "score",
        "drop",
        "lost_places",
        "bottom_two",
    ]
    if "first_value" in rows[0]["arms"][key]:
        game_keys.append("first_value_mse")
    common_keys = ["common_multi", "common_cards", "same_rank_multi"]
    sample = []
    for r in rows:
        n = r["players"]
        a, b = [r["arms"][k] for k in (key, reference)]
        p, q = a["place"], b["place"]
        errors = []
        if "first_value" in a:
            errors.append(
                (a["first_value"] - (n - p)) ** 2 - (b["first_value"] - (n - q)) ** 2
            )
        sample.append(
            [
                p - q,
                (p == 1) - (q == 1),
                (p == n) - (q == n),
                (q - p) / (n - 1),
                (p > r["start"]) - (q > r["start"]),
                max(0, p - r["start"]) - max(0, q - r["start"]),
                (p >= n - 1) - (q >= n - 1),
                *errors,
                len(a["common"]),
                *[
                    sum(
                        x[j] - y[j]
                        for x, y in zip(a["common"], b["common"], strict=True)
                    )
                    for j in range(len(common_keys))
                ],
            ]
        )
    data = np.array(sample)

    def estimate(v):
        count = len(game_keys)
        return np.r_[v[:count] / len(rows), v[count + 1 :] / v[count]]

    sims = [
        estimate(data[rng.integers(len(rows), size=len(rows))].sum(0))
        for _ in range(2000)
    ]
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    return dict(
        zip(
            game_keys + common_keys,
            np.column_stack([estimate(data.sum(0)), lo, hi]).tolist(),
            strict=True,
        )
    )


def summarize(out, arms=ARMS):
    by_seed = {
        s: [
            r
            for i in range(3)
            for r in json.loads((out / f"eval-{s}-{i}.json").read_text())
        ]
        for s in range(1, 4)
    }
    rows = [row for group in by_seed.values() for row in group]
    if len(rows) != 2700 or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("incomplete or repeated evaluation deals")
    report = {
        "games": len(rows),
        "all": {k: metrics(rows, k) for k in arms},
        "by_seed": {s: {k: metrics(v, k) for k in arms} for s, v in by_seed.items()},
        f"delta_vs_{arms[0]}": {k: differences(rows, k, arms[0]) for k in arms[1:]},
    }
    if arms == GATED_ARMS:
        report["gated_vs_skip"] = differences(rows, "gated", "gated-skip")
    if arms == DUAL_ARMS:
        report["legal_vs_split"] = differences(rows, "split-legal", "split")
    if "rank-matched" in arms:
        report["conditional_deltas"] = {
            f"{k}_vs_{ref}": differences(rows, k, ref)
            for suffix in ("", "-matched")
            for k, ref in (
                ("rank" + suffix, "groups"),
                ("size" + suffix, "groups"),
                ("size" + suffix, "rank" + suffix),
                ("slots" + suffix, "size" + suffix),
            )
        }
    if "slots-rank-matched" in arms:
        for suffix in ("", "-matched"):
            k = "slots-rank" + suffix
            for ref in ("rank" + suffix, "slots" + suffix, "groups"):
                report["conditional_deltas"][f"{k}_vs_{ref}"] = differences(
                    rows, k, ref
                )
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--league", type=Path)
    p.add_argument(
        "--compare-gated",
        type=Path,
        metavar="F",
        help="Compare both gated variants with F from this directory",
    )
    p.add_argument(
        "--add-f",
        action="store_true",
        help="Replay A and add rank-first learned slots to existing paired A–E reports",
    )
    p.add_argument(
        "--compare-orders",
        nargs=2,
        type=Path,
        metavar=("SUM", "GROUPS"),
        help="Compare both flat baselines, both action orders and learned slots",
    )
    p.add_argument(
        "--compare-groups",
        type=Path,
        help="Compare groups-SEED runs with both-SEED Sum PPO runs from this directory",
    )
    p.add_argument(
        "--base-vs-both",
        action="store_true",
        help="Score just the baseline and both heads, keeping the original four-arm results",
    )
    p.add_argument(
        "--scratch-update",
        type=int,
        help="Read matched dalmuti_goals runs from MODE-SEED subdirectories",
    )
    p.add_argument(
        "--hand-pool",
        action="store_true",
        help="Compare hand pooling on a fresh deal set",
    )
    p.add_argument("--seed", type=int, choices=(1, 2, 3))
    p.add_argument("--shard", type=int, choices=(0, 1, 2))
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-strategy-hand",
        action="store_true",
        help="Compare gated H and the actor without context or action skips",
    )
    comparison.add_argument(
        "--compare-slot-cross",
        action="store_true",
        help="Compare learned slot residuals with one and two hand attention layers",
    )
    comparison.add_argument(
        "--compare-dual",
        action="store_true",
        help="Compare public concatenation, FiLM player tokens and legality training",
    )
    comparison.add_argument(
        "--compare-ab",
        action="store_true",
        help="Compare the split hand towers and the separate A/B Transformers",
    )
    args = p.parse_args()
    if (
        args.compare_strategy_hand
        or args.compare_slot_cross
        or args.compare_dual
        or args.compare_ab
    ):
        if (
            args.compare_gated
            or args.compare_groups
            or args.compare_orders
            or args.base_vs_both
            or args.scratch_update is None
        ):
            p.error("this comparison requires --scratch-update and no other comparison")
        args.hand_pool = True
    if args.compare_gated is not None:
        if (
            args.compare_groups
            or args.compare_orders
            or args.base_vs_both
            or args.scratch_update is None
        ):
            p.error("--compare-gated requires --scratch-update and no other comparison")
        args.hand_pool = True
    if args.add_f and (args.compare_orders is None or not args.scratch_update):
        p.error("--add-f needs --compare-orders and a positive --scratch-update")
    if args.compare_orders is not None:
        if args.compare_groups or args.base_vs_both or args.scratch_update is None:
            p.error(
                "--compare-orders requires --scratch-update and no other comparison"
            )
        args.hand_pool = True
    if args.compare_groups is not None:
        if args.base_vs_both or args.scratch_update is None:
            p.error("--compare-groups needs --scratch-update without --base-vs-both")
        args.hand_pool = True
    if args.base_vs_both and (not args.hand_pool or args.scratch_update is None):
        p.error("--base-vs-both requires --hand-pool and --scratch-update")
    if args.scratch_update is not None and (
        not args.hand_pool or args.scratch_update < 0
    ):
        p.error("--scratch-update needs --hand-pool and a nonnegative update")
    torch.set_num_threads(1)
    if args.league:
        if args.seed is None or args.shard is None:
            p.error("evaluation requires seed and shard")
        evaluate(args)
    else:
        out, paths = evaluation_paths(args)
        summarize(out, evaluation_arms(args, paths))
