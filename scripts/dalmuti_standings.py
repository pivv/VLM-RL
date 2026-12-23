"""Write a local, self-contained standings page for the paired Dalmuti runs."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

STEPS = (0, 20, 80, 160, 320, 480, 600)
TEMPLATE = Path(__file__).with_suffix(".html")


def paired_rows(folder, seeds=(1, 2, 3)):
    # Take the same length prefix of each replica, regardless of worker speed.
    blocks = []
    for seed in seeds:
        block = []
        for shard in range(3):
            p = folder / f"eval-{seed}-{shard}.json"
            if not p.exists():
                p = folder / f"partial-{seed}-{shard}.json"
            if not p.exists():
                break
            part = json.loads(p.read_text())
            for i, r in enumerate(part):
                if r["seed"] != 2**56 + 2**32 + seed * 2**22 + 300 * shard + i:
                    raise ValueError(f"unexpected deal order in {p}")
            block.extend(part)
            if len(part) < 300:
                break
        blocks.append(block)
    limit = min(map(len, blocks))
    return [r for block in blocks for r in block[:limit]]


def standings(rows):
    if not rows:
        return {}
    result = {}
    for key in rows[0]["arms"]:
        places = [r["arms"][key]["place"] for r in rows]
        opponents = [r["players"] - 1 for r in rows]
        result[key] = {
            "mean": fmean(places),
            "first": places.count(1) / len(rows),
            "wins": places.count(1),
            "last": fmean(p == n + 1 for p, n in zip(places, opponents, strict=True)),
            "score": fmean(
                1 - (p - 1) / n for p, n in zip(places, opponents, strict=True)
            ),
        }
    return {"games": len(rows), "arms": result}


def summarize(folder, seeds=(1, 2, 3)):
    rows = paired_rows(folder, seeds)
    if not rows:
        return {}
    return {
        n: standings([r for r in rows if n in (0, r["players"])])
        for n in (0, 4, 5, 6, 7, 8)
    }


def training_counts(base, groups, out, *, add_f=False):
    # Report saved checkpoints and any later update already in the training log.
    root = {"base": (base, "both"), "groups": (groups, "groups")}
    variants = ("rank", "size", "slots")
    if add_f:
        variants += ("slots-rank",)
    for name in variants:
        for suffix in ("", "-matched"):
            root[name + suffix] = (out, name + suffix)
    return run_counts(root)


def run_counts(root):
    result = {}
    for key, (folder, name) in root.items():
        result[key] = []
        for i in (1, 2, 3):
            run = folder / f"{name}-{i}"
            step = max(
                (int(c.stem.split("-")[1]) for c in run.glob("update-*.pt")), default=0
            )
            log = folder / (f"train-{i}.log" if key == "groups" else f"{name}-{i}.log")
            if log.exists():
                for line in reversed(log.read_text().splitlines()):
                    if line.startswith('{"update":') and line.endswith("}"):
                        step = max(step, json.loads(line)["update"])
                        break
            result[key].append(10 * step)
    return result


def decoder_steps(root):
    """Use recorded evaluations so a longer run needs no hardcoded step list."""
    return sorted(
        int(p.name[7:])
        for p in root.glob("paired-????????")
        if p.is_dir() and p.name[7:].isdigit()
    )


def decoder_probes(root):
    """Aggregate decisions, weighting phases by their sample sizes."""
    results = {}
    for step in decoder_steps(root):
        files = [root / f"memory-{i}-{step:08d}.json" for i in (1, 2, 3)]
        if not all(p.exists() for p in files):
            continue
        rows = [json.loads(p.read_text()) for p in files]
        summary = {}
        for name in ("decoder", "sample"):
            summary[name] = {}
            for metric in ("swap", "same_hand_choices", "slots"):
                parts = [phase[metric] for row in rows for phase in row[name].values()]
                n = sum(p["decisions"] for p in parts)
                field = "mean_max_tv" if metric == "slots" else "mean_tv"
                summary[name][metric] = {
                    "decisions": n,
                    "changed": sum(p["changed"] for p in parts),
                    "tv": sum(p[field] * p["decisions"] for p in parts) / n,
                }
        fixed = [root / f"fixed-{i}-{step:08d}.json" for i in (1, 2, 3)]
        if all(p.exists() for p in fixed):
            fits = [json.loads(p.read_text()) for p in fixed]
            phases = [fit[key] for fit in fits for key in ("lead", "response")]
            n = sum(p["n"] for p in phases)
            summary["decoder"]["fixed"] = {
                "decisions": n,
                "changed": sum(p["changed"] for p in phases),
                "tv": sum(p["mean_tv"] * p["n"] for p in phases) / n,
            }
        results[step * 10] = summary
    return results


def slot_ablations(root, sampling, film, probes):
    """Show only completed comparisons that match the primary league and baseline."""
    results = []
    displayed = set()
    for mode, folder, baseline in (
        ("fixed", sampling, "sample"),
        ("film", film, "decoder"),
        ("gate", root, "decoder"),
        ("table", root, "decoder"),
    ):
        if folder is None:
            continue
        for path in sorted(folder.glob(f"{mode}-eval-????????/summary.json")):
            report = json.loads(path.read_text())
            step = report["training_deals_per_seed"] // 10
            source = root / f"paired-{step:08d}" / "summary.json"
            if not source.exists():
                continue
            ref = json.loads(source.read_text())
            if (
                report["league"] != ref["league"]
                or report["all"]["games"] != 2700
                or report["all"]["arms"][baseline] != ref["all"]["arms"][baseline]
            ):
                raise ValueError(f"unmatched comparison at {path}")
            for name, stats in report["all"]["arms"].items():
                if (step, name) in displayed:
                    continue
                displayed.add((step, name))
                changes = (
                    probes.get(step * 10, {})
                    .get(name, {})
                    .get("slots", {})
                    .get("changed")
                )
                if name in ("film", "neutral"):
                    changes = sum(
                        phase["slots"]["changed"]
                        for seed in report["by_seed"].values()
                        for phase in seed["probes"][name].values()
                    )
                places = None
                if name != baseline:
                    comparison = (
                        "film_minus_neutral"
                        if name == "neutral"
                        else f"{name}_minus_{baseline}"
                    )
                    places = report[comparison]["changed_places"]
                results.append(
                    dict(
                        deals=10 * step,
                        name=name,
                        changes=changes,
                        places=places,
                        **stats,
                    )
                )
    return sorted(results, key=lambda r: (r["deals"], r["name"] in ("sample", "fixed")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("groups", type=Path, nargs="?")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument(
        "--live",
        type=Path,
        metavar="SUM",
        help="Show training counts and provisional equal samples from available seeds in live.html",
    )
    parser.add_argument(
        "--add-f",
        action="store_true",
        help="Also show paired A–F results in factorial.html",
    )
    parser.add_argument(
        "--gated",
        action="store_true",
        help="Compare H with its ablation. Use the F directory in place of groups",
    )
    parser.add_argument(
        "--slot-cross",
        action="store_true",
        help="Compare K and L learned-slot residuals",
    )
    parser.add_argument(
        "--gate-comparison",
        type=Path,
        metavar="SPLIT",
        help="Show sampled PPO, STE (groups directory), and the Split reference",
    )
    parser.add_argument(
        "--decoder-comparison",
        action="store_true",
        help="Compare submission queries to the Sampling directory supplied as groups",
    )
    parser.add_argument(
        "--film-dir",
        type=Path,
        help="Include matched Decoder strategy FiLM comparisons",
    )
    parser.add_argument(
        "--through",
        type=int,
        default=6000,
        metavar="DEALS",
        help="Stop watching after the completed evaluation at this many training deals",
    )
    args = parser.parse_args()
    if args.film_dir and not args.decoder_comparison:
        parser.error("--film-dir requires --decoder-comparison")
    if args.decoder_comparison and (
        args.slot_cross or args.gated or args.live or args.add_f or args.gate_comparison
    ):
        parser.error("--decoder-comparison is a separate report")
    if args.gate_comparison and (
        args.slot_cross or args.gated or args.live or args.add_f
    ):
        parser.error("--gate-comparison is a separate report")
    if args.slot_cross:
        if args.gated or args.add_f or args.live:
            parser.error("--slot-cross is a separate live report")
    elif args.groups is None:
        parser.error("provide the groups directory")
    if args.gated and (args.live or args.add_f):
        parser.error("--gated is a separate live report")
    live = bool(
        args.live
        or args.gated
        or args.slot_cross
        or args.gate_comparison
        or args.decoder_comparison
    )
    page = "live" if args.live else "standings"
    data = {"paired": {}, "groups": {}}
    sources = [("paired", args.out, "paired"), ("groups", args.groups, "vs-sum")]
    target = "paired"
    if args.gate_comparison:
        page = "gates"
        data["gates"] = True
        sources = sources[:1]
    if args.decoder_comparison:
        page = "decoder"
        data["decoder"] = data["gates"] = True
        sources = sources[:1]
    if args.slot_cross:
        page = "cross"
        data["cross"] = True
        sources = [("paired", args.out, "cross")]
    if args.gated:
        page = "gated"
        data["gated"] = True
        sources = sources[:1]
    if args.add_f:
        page = target = "factorial"
        sources.append((target, args.out, target))
        data[target] = {}
    mtimes = {}
    until = time.monotonic() + 10800
    while True:
        changed = False
        if live:
            if args.decoder_comparison:
                counts = run_counts(
                    {
                        "decoder": (args.out, "decoder"),
                        "sample": (args.groups, "sample"),
                    }
                )
            elif args.gate_comparison:
                counts = run_counts(
                    {
                        "sample": (args.out, "sample"),
                        "ste": (args.groups, "ste"),
                        "split": (args.gate_comparison, "split"),
                    }
                )
            elif args.slot_cross:
                counts = run_counts(
                    {name: (args.out, name) for name in ("slot-once", "slot-twice")}
                )
            elif args.gated:
                counts = run_counts(
                    {
                        "slots-rank": (args.groups, "slots-rank"),
                        "gated-skip": (args.out, "gated-skip"),
                        "gated": (args.out, "gated"),
                    }
                )
            else:
                counts = training_counts(
                    args.live, args.groups, args.out, add_f=args.add_f
                )
            changed = counts != data.get("training")
            data["training"] = counts
            data.setdefault("seeds", {})
            if args.decoder_comparison:
                probes = decoder_probes(args.out)
                changed |= probes != data.get("probes")
                data["probes"] = probes
                ablations = slot_ablations(args.out, args.groups, args.film_dir, probes)
                changed |= ablations != data.get("ablations")
                data["ablations"] = ablations
        for key, root, prefix in sources:
            for step in decoder_steps(root) if args.decoder_comparison else STEPS:
                folder = root / f"{prefix}-{step:08d}"
                if not folder.is_dir():
                    continue
                files = [*folder.glob("eval-*.json"), *folder.glob("partial-*.json")]
                stamp = max((f.stat().st_mtime_ns for f in files), default=0)
                if stamp == mtimes.get(folder):
                    continue
                mtimes[folder] = stamp
                seeds = (1, 2, 3)
                if live and key != "groups":
                    seeds = tuple(
                        i
                        for i in seeds
                        if any(
                            (folder / f"{tag}-{i}-0.json").exists()
                            for tag in ("eval", "partial")
                        )
                    )
                    if not seeds:
                        continue
                    seed_map = "seeds" if key == "paired" else "factorial_seeds"
                    data.setdefault(seed_map, {})[step * 10] = [200 + i for i in seeds]
                if stats := summarize(folder, seeds):
                    data[key][step * 10] = stats
                    changed = True
        if changed:
            data["utc"] = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
            body = TEMPLATE.read_text().replace("STANDINGS_DATA", json.dumps(data))
            temp = args.out / f"{page}.tmp"
            temp.write_text(body)
            temp.replace(args.out / f"{page}.html")
            print(
                data["utc"],
                {k: v[0]["games"] for k, v in data[target].items()},
                flush=True,
            )
            until = time.monotonic() + 10800
        if (
            not args.watch
            or time.monotonic() > until
            or (
                data[target].get(args.through, {}).get(0, {}).get("games") == 2700
                and (not args.decoder_comparison or args.through in data["probes"])
            )
        ):
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
