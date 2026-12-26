"""Offline timing report for committed WU updates. Requires only the stdlib."""

import json
from collections import Counter, defaultdict
from math import ceil
from statistics import median

from experiments import mahjong_wu_review as review


def read(out):
    pointer = review.latest(out)
    if pointer:
        step = review.read(pointer)["step"]
    elif (out / "summary.json").exists():
        step = review.read(out / "summary.json")["step"]
    else:
        return []
    path = out / "metrics.jsonl"
    rows = review.committed(path if path.exists() else out / "metrics.jsonl.gz", step)
    devices = out / "devices.jsonl"
    if devices.is_file():
        with devices.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                try:
                    sample = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                i = sample.get("step")
                if not isinstance(i, int) or not 0 <= i < len(rows):
                    continue
                r = rows[i]
                # Ignore prior attempts of the same uncommitted update.
                if (
                    r.get("start_unix", 1)
                    <= sample.get("unix", 0)
                    <= r.get("end_unix", 0)
                ):
                    r.setdefault("gpu_samples", []).append(
                        sample.get("util_percent", {})
                    )
    return rows


def distribution(samples):
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "median": median(ordered),
        "p95": ordered[ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
    }


def summarize(rows):
    # Critical-path wall times are per update. Never add times from concurrent
    # workers, the background practice pool, or overlapping PRISM branches.
    grouped = defaultdict(list)
    for r in rows:
        grouped[r.get("wu_phase"), r["start"]].append(r)
    result = []
    for (phase, start), group in grouped.items():
        timings = defaultdict(list)
        stages = defaultdict(Counter)
        waits = defaultdict(Counter)
        batches = Counter()
        rates = defaultdict(list)
        prep = Counter()
        active = 0
        usage = defaultdict(list)
        for r in group:
            for sample in r.get("gpu_samples", []):
                for device, v in sample.items():
                    usage[device].append(v)
            for k, v in r.items():
                if k.endswith("_seconds") and isinstance(v, (float, int)):
                    timings[k].append(v)
            if (duration := r.get("update_seconds", 0)) > 0:
                units = "matches" if r["start"] == "normal" else "practice_rounds"
                for name in (units, "env_steps", "branch_steps"):
                    if name in r:
                        rates[name].append(r[name] / duration)
            for w in r.get("workers_timing", []):
                prep[w["prefetch"]] += 1
                active += int("prism_first_seconds" in w)
                for k in (
                    "prism_first_seconds",
                    "live_seconds",
                    "ipc_seconds",
                    "unpack_seconds",
                    "pickup_seconds",
                    "build_seconds",
                    "load_seconds",
                    "finish_seconds",
                    "prefetch_slack_seconds",
                ):
                    if k in w:
                        timings[k].append(w[k])
            for worker in r.get("collector_latency", []):
                for label, profile in worker.items():
                    batches[label] += profile["batches"]
                    stages[label].update(profile["wall"])
                    waits[label].update(
                        {
                            k: v
                            for k, v in profile.get("native", {}).items()
                            if k.endswith("_wait_ns")
                        }
                    )
        paired = [r for r in group if "prism_tail_steps" in r]
        total = sum(r.get("branch_steps", 0) for r in paired)
        result.append(
            {
                "phase": phase,
                "start": start,
                "updates": len(group),
                "prep": dict(prep),
                "prism_started_during_play_workers": active,
                "prism_tail_step_fraction": sum(r["prism_tail_steps"] for r in paired)
                / total
                if total
                else None,
                "seconds": {k: distribution(v) for k, v in timings.items()},
                "per_second": {k: distribution(v) for k, v in rates.items()},
                "gpu_util_percent": {
                    k: dict(distribution(v), zero_samples=v.count(0))
                    for k, v in usage.items()
                },
                "host_ms_per_batch": {
                    phase: {
                        k: 1000 * v / batches[phase] for k, v in counts.most_common()
                    }
                    for phase, counts in stages.items()
                    if batches[phase]
                },
                "wait_ms_per_batch": {
                    phase: {
                        k.removesuffix("_ns"): v / (1e6 * batches[phase])
                        for k, v in counts.most_common()
                    }
                    for phase, counts in waits.items()
                    if batches[phase] and counts
                },
            }
        )
    return result


def show(out, last, as_json):
    if last < 0:
        raise ValueError("--last must be non-negative")
    rows = read(out)[-last:]
    report = summarize(rows)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        return
    if not report:
        print("저장 완료된 갱신이 없습니다.")
        return
    print("구간별 중앙값 / p95 (초)   병렬 작업과 하위 구간은 중복될 수 있습니다.")
    for section in report:
        print(
            f"단계 {section['phase'] or '-'}  {section['start']}  {section['updates']}회"
        )
        times = section["seconds"]
        if rates := section["per_second"]:
            print(
                "  갱신 전체 기준 초당 처리량 중앙값  "
                + "  ".join(
                    f"{label} {rates[k]['median']:.2f}"
                    for k, label in (
                        ("matches", "반장"),
                        ("practice_rounds", "연습국"),
                        ("env_steps", "본 대국 스텝"),
                        ("branch_steps", "분기 스텝"),
                    )
                    if k in rates
                )
            )
        if usage := section["gpu_util_percent"]:
            print(
                "  GPU 사용률 표본 중앙값과 0% 횟수  "
                + "  ".join(
                    f"GPU{k} {v['median']:.0f}% ({v['zero_samples']}/{v['n']})"
                    for k, v in usage.items()
                )
            )
        for fields in (
            [
                ("갱신", "update_seconds"),
                ("수집", "collect_seconds"),
                ("PPO", "ppo_update_seconds"),
                ("GRP 갱신", "grp_refresh_seconds"),
                ("저장", "checkpoint_seconds"),
            ],
            [
                ("사전 준비 최대", "prefetch_max_seconds"),
                ("준비 지연 최대", "prefetch_late_max_seconds"),
                ("탁 초기화 최대", "setup_max_seconds"),
                ("수집기 완료 시차", "collector_finish_spread_seconds"),
            ],
            [
                ("첫 PRISM 제출", "prism_first_seconds"),
                ("잔여 PRISM 최대", "prism_tail_max_seconds"),
                ("IPC 인수", "ipc_seconds"),
                ("복원", "unpack_seconds"),
                ("압축 최대", "shard_pack_max_seconds"),
            ],
        ):
            values = [
                f"{label} {times[k]['median']:.3f}/{times[k]['p95']:.3f}"
                for label, k in fields
                if k in times
            ]
            if values:
                print("  " + "  ".join(values))
        if (
            section["prep"].get("hit")
            or section["prep"].get("miss")
            or section["prep"].get("inline")
        ):
            print("  수집기 준비 횟수", section["prep"])
        if (ratio := section["prism_tail_step_fraction"]) is not None:
            print(f"  본 대국 후에 처리한 PRISM 스텝 비율 {ratio:.1%}")
        for name, parts in section["host_ms_per_batch"].items():
            print(
                f"  {name} 배치당 호스트 시간 상위 4개(ms)  "
                + "  ".join(f"{k} {v:.2f}" for k, v in list(parts.items())[:4])
            )
            if waits := section["wait_ms_per_batch"].get(name):
                print(
                    "    호스트 대기 세부(ms)  "
                    + "  ".join(f"{k} {v:.3f}" for k, v in waits.items())
                )
