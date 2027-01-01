"""Keep intermediate WU policies and combine disjoint blocks of paired walls."""

import hashlib
from pathlib import Path

from experiments import mahjong_wu_evaluation as arena
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_wu_compare import arena_rates
from experiments.run_storage import atomic, digest

INTERVAL = scale.TRIO_INTERVAL


def capture(out, pointer, path, step, matches):
    """Copy only inference weights while the recovery checkpoint is still live."""
    import torch

    meta = review.read(pointer)
    if (
        meta.get("file") not in (f"recovery-{step:04}.pt", f"step-{step:04}.pt")
        or meta["step"] != step
    ):
        raise ValueError(f"저장 회차 불일치  {pointer}")
    checkpoint = out / meta["file"]
    if digest(checkpoint) != meta["sha256"]:
        raise ValueError(f"복구 파일 SHA-256 불일치  {checkpoint}")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = saved["config"]
    counts = scale.match_counts(
        cfg["wu_tables"], cfg.get("wu_drills", 1), **scale.plan_options(cfg)
    )
    if saved["iteration"] != step or counts[step - 1] != matches:
        raise ValueError(f"일반 누적 반장 수 불일치  {checkpoint}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as f:
        torch.save({"config": cfg, "policy": saved["policy"]}, f)
    print(f"대결 모델 확보  {out.name}  {step}회  {matches:,}반장  {path}")


def intermediate(out, cache, run, step, stages, warnings, *, plan=None):
    """Poll each run independently. Slow peers may reach the same count much later."""
    if not arena.long_arena(run.get("wu_matches"), run.get("wu_eval_through")):
        return
    fork = run.get("fork") or {}
    identity = (out.name, run.get("started"), fork.get("sha256"), fork.get("step"))
    cache = cache / hashlib.sha256(repr(identity).encode()).hexdigest()[:16]
    checkpoints = arena.trio_checkpoints(
        scale.schedule_tables(run),
        run.get("drill_multiplier") or 1,
        **scale.plan_options(run),
    )
    for index, stage in checkpoints.items():
        count = stage.matches
        if index <= fork.get("step", 0):
            continue
        if plan is not None:
            plan.setdefault(count, stage)
        if index > step or count in stages:
            continue
        if (out / "models" / stage.model).is_file():
            stages[count] = stage
            continue
        # Older learners only exported regular arenas. Preserve any policy
        # already pinned by trio, or recover it while the original still exists.
        path = cache / f"{index:04}-{count}.pt"
        if not path.is_file():
            # The trainer retains only two recent recovery files. Older league
            # checkpoints, if present, are also safe to read after publication.
            pointer = out / f"commit-{index:04}.json"
            if not pointer.is_file():
                continue
            try:
                capture(out, pointer, path, index, count)
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                warnings.append(f"중간 모델 확보 보류  {out.name} {index}회  {exc}")
                continue
        stages[count] = arena.Stage(index, count, path.resolve(), ())


def histogram(row, start):
    """Seven possible differences of the two focal ranks, one per paired seed."""
    data = review.read(Path(row["folder"]) / "paired.json")
    seeds = data["seeds"]
    keys = {s["seed"] for s in seeds}
    end = start + arena.requested_pairs(row)
    if (
        len(seeds) != row["pairs"]
        or len(keys) != len(seeds)
        or any(not start <= k < end for k in keys)
    ):
        raise ValueError(f"시드 쌍 범위 불일치  {row['folder']}")
    hist = [0] * 7
    for seed in seeds:
        a, b = seed["ranks"]
        hist[a - b + 3] += 1
    return hist


def gap_interval(hist):
    """Resample the pooled empirical seed distribution without a huge index array."""
    import numpy as np

    n = sum(hist)
    draws = np.random.default_rng(1222).multinomial(n, np.asarray(hist) / n, size=5000)
    return np.quantile(draws @ np.arange(-3, 4) / (2 * n), [0.025, 0.975]).tolist()


def combine(old, new, first, start):
    """Accumulate only after all three matchups finish the same seed block."""
    hist = old.get("gap_histogram") or histogram(old, first)
    hist = [x + y for x, y in zip(hist, histogram(new, start), strict=True)]
    n = old["pairs"] + new["pairs"]
    merged = dict(
        old,
        pairs=n,
        requested_pairs=arena.requested_pairs(old) + arena.requested_pairs(new),
        gap_histogram=hist,
        rank_gap_95=gap_interval(hist),
        rates=[],
    )
    merged["excluded_pairs"] = merged["requested_pairs"] - n
    for i, key in enumerate(("A", "B")):
        x, y = old[key], new[key]
        if x["sha256"] != y["sha256"]:
            raise ValueError("같은 대결에 서로 다른 모델이 포함됨")
        ranks = [a + b for a, b in zip(x["ranks"], y["ranks"], strict=True)]
        seats = sum(ranks)
        side = dict(x, ranks=ranks, seats=seats, rank_rates=[r / seats for r in ranks])
        side["avg_rank"] = sum(i * r for i, r in enumerate(ranks, 1)) / seats
        for metric in ("dan", "net_score"):
            if x.get(metric) is not None and y.get(metric) is not None:
                side[metric] = (x[metric] * old["pairs"] + y[metric] * new["pairs"]) / n
            else:
                side[metric] = None
        hands = side["hands"] = x["hands"] + y["hands"]
        for metric in ("agari", "deal_in"):
            side[metric] = x[metric] + y[metric]
            side[metric + "_rate"] = side[metric] / hands
        behavior = {"hands": hands}
        for k, metric in enumerate(("riichi_hands", "open_hands"), 7):
            a, b = old["rates"][i][k], new["rates"][i][k]
            if a is not None and b is not None:
                behavior[metric] = round(a * x["hands"]) + round(b * y["hands"])
        merged[key] = side
        merged["rates"].append(list(arena_rates(side, behavior)))
    merged["rank_gap"] = merged["A"]["avg_rank"] - merged["B"]["avg_rank"]
    return merged


def dan_points(side):
    from experiments.mahjong_wu_arena_report import DAN

    ranks = side.get("ranks")
    if not ranks or not sum(ranks):
        return side.get("dan")
    return sum(x * y for x, y in zip(DAN, ranks, strict=True)) / sum(ranks)


def dan_block(rows, start):
    """Joint payoff histogram. Each model gets four seats per seed per matchup."""
    from collections import Counter

    from experiments.mahjong_wu_arena_report import DAN

    scores = {}
    for j, row in enumerate(rows):
        items = review.read(Path(row["folder"]) / "paired.json")["seeds"]
        end = start + arena.requested_pairs(row)
        if len(items) != row["pairs"]:
            raise ValueError("7단 시드 쌍 수 불일치")
        for item in items:
            seed = item["seed"]
            a, b = item["ranks"]
            if not (start <= seed < end and 1 <= a <= 4 and 1 <= b <= 4):
                raise ValueError("7단 시드 또는 순위 범위 불일치")
            values = scores.setdefault(seed, [None] * 3)
            if values[j] is not None:
                raise ValueError("7단 시드 중복")
            # On the second table A owns every rank except B's solo rank.
            values[j] = DAN[a - 1] - DAN[b - 1]
    return Counter(map(tuple, scores.values()))


def dan_report(total, first, folder, previous=None, block=None, start=None):
    """Pool disjoint blocks. Bootstrap a wall jointly across the three duels."""
    from collections import Counter

    import numpy as np

    rows = total["rows"]
    if previous and previous.get("dan"):
        hist = Counter({tuple(v): n for v, n in previous["dan"]["hist"]})
        hist.update(dan_block(block, start))
    elif total["cycles"] == 1:
        hist = dan_block(rows, first)
    else:
        # Upgrade old totals from small per-seed files, without replaying games.
        hist = Counter()
        cursor = first
        for cycle in range(total["cycles"]):
            part = []
            for row in rows:
                path = (
                    Path(row["folder"])
                    if cycle == 0
                    else (folder / str(cursor) / f"{row['a']}-vs-{row['b']}")
                )
                part.append(
                    dict(review.read(path / "comparison.json"), folder=str(path))
                )
            hist.update(dan_block(part, cursor))
            cursor += max(map(arena.requested_pairs, part))
        if cursor != total["next_seed"]:
            raise ValueError("7단 누적 시드 범위 불일치")
    values = np.asarray(list(hist), float)
    n = np.asarray(list(hist.values()))
    valid = np.isfinite(values).astype(float)
    values = np.nan_to_num(values) / 4
    sizes = n @ valid
    if not np.array_equal(sizes, [row["pairs"] for row in rows]):
        raise ValueError("7단 누적 쌍 수 불일치")
    means = (n @ values) / sizes
    for row, score in zip(rows, means, strict=True):
        if any(
            not np.isclose(dan_points(row[k]), expected)
            for k, expected in (("A", score), ("B", -score))
        ):
            raise ValueError("7단 시드와 좌석 정산 불일치")
    rng = np.random.default_rng(1222)
    draws = rng.multinomial(n.sum(), n / n.sum(), size=5000)
    counts = draws @ valid
    samples = (draws @ values) / np.where(counts, counts, np.nan)

    def ci(x):
        if not np.isfinite(x).all():
            return None
        return np.quantile(x, [0.025, 0.975]).tolist()

    by_name = {}
    for j, row in enumerate(rows):
        row["dan_gap_95"] = ci(samples[:, j] * 2) if sizes[j] >= 2 else None
        for name, sign in ((row["a"], 1), (row["b"], -1)):
            by_name.setdefault(name, []).append(sign * samples[:, j])
    total["dan"] = {
        "hist": list(hist.items()),
        "ci": {
            name: ci(sum(x) / 2) if min(sizes) >= 2 else None
            for name, x in by_name.items()
        },
    }
