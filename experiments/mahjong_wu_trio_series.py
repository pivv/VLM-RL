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


def intermediate(out, cache, run, step, stages, warnings):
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
        if not fork.get("step", 0) < index <= step or count in stages:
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
