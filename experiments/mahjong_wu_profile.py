"""Offline timing report for committed WU updates. Requires only the stdlib."""

import json
import re
from collections import Counter, defaultdict
from math import ceil
from statistics import median

from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_scale import MAHJAX_MATCHES


def tower_ms(samples):
    """Collector inference spans only, weighted by completed collector ticks."""
    batches = sum(s.get("batches", 0) for s in samples)
    if not batches:
        return {}
    return {
        k: seconds * 1000 / batches
        for k in (
            "observer",
            "actor",
            "critic",
            "visibility",
            "graph",
            "graph_setup",
            "joint_faces",
            "draw_encoder",
        )
        if (seconds := sum(s.get("towers", {}).get(k, 0) for s in samples))
    }


def tower_text(costs):
    return "  ".join(
        f"{label} {costs[k]:.1f}ms"
        for k, label in (
            ("observer", "예측기"),
            ("actor", "Actor"),
            ("critic", "Critic"),
            ("visibility", "공개 재평가"),
            ("graph", "그래프 추론"),
            ("graph_setup", "그래프 준비"),
            ("joint_faces", "예측기 중 34패·상대쌍"),
            ("draw_encoder", "Actor·Critic 중 쯔모 전망"),
        )
        if k in costs
    )


def acceleration(samples):
    totals = Counter()
    for sample in samples:
        totals.update(
            {
                k: v
                for k, v in sample.get("native", {}).items()
                if k.startswith(
                    (
                        "graph_",
                        "eager_",
                        "compiled_ticks_",
                        "compile_fallback",
                        "prism_block_",
                        "prism_queued_",
                    )
                )
                or k
                in (
                    "prism_ticks",
                    "prism_wave_steps",
                    "prism_sorted_roots",
                    "prism_joined_ticks",
                    "prism_joined_waves",
                    "prism_regroups",
                    "prism_device_steps",
                    "prism_report_bytes_saved",
                    "critic_rows",
                    "critic_rows_skipped",
                    "shape_packs",
                    "shape_history_saved",
                    "shape_draws_saved",
                )
            }
        )
    return dict(totals)


def acceleration_text(stats):
    calls = stats.get("graph_calls", 0)
    total = calls + stats.get("eager_calls", 0)
    rows, slots = stats.get("graph_rows", 0), stats.get("graph_slots", 0)
    compiled = sum(v for k, v in stats.items() if k.startswith("compiled_ticks_"))
    text = (
        f"그래프 {calls:,}/{total:,}회  실제 {rows:,}/{slots:,}행  "
        f"캡처 {stats.get('graph_captures', 0)}회  컴파일 경로 {compiled:,}회  "
        f"기본 경로 전환 {stats.get('graph_fallback', 0) + stats.get('compile_fallback', 0)}회"
    )
    if not any(k.startswith("graph_") for k in stats):
        text = f"컴파일 경로 {compiled:,}회" if compiled else ""
        if failed := stats.get("compile_fallback"):
            text += f"  기본 경로 전환 {failed:,}회"
    for key, label in (
        ("graph_reuses", "재사용"),
        ("graph_padding_rejections", "패딩 제외"),
        ("graph_cold", "반복 부족"),
        ("graph_exact_cold", "패딩 제외 후 원본 크기 대기"),
        ("graph_drift_rows", "행 수만 변경해도 불일치"),
        ("graph_drift_width", "폭 변경 시 불일치"),
        ("graph_replay_mismatch", "동일 크기 재생 불일치"),
        ("graph_eager_unstable", "기본 반복 불일치"),
        ("graph_replay_unstable", "그래프 반복 불일치"),
        ("graph_stable_difference", "각 반복 일치·경로 간 차이"),
        ("graph_disabled_calls", "그래프 해제 후 기본 추론"),
        ("graph_check_oom", "대조 메모리 부족"),
        ("graph_full", "슬롯 부족"),
        ("graph_oversize", "크기 초과"),
        ("graph_released", "본 대국 슬롯 해제"),
        ("graph_admission_skips", "여유 메모리 부족"),
    ):
        if stats.get(key):
            text += f"  {label} {stats[key]:,}회"
    errors = [
        f"{k.removeprefix('graph_error_')} {v:,}"
        for k, v in stats.items()
        if k.startswith("graph_error_") and v
    ]
    if errors:
        text += "  첫 불일치 " + ", ".join(errors)
    reasons = [
        f"{label} {stats[key]:,}"
        for axis, label in (
            ("rows", "행"),
            ("history", "이력"),
            ("actions", "행동"),
            ("outcomes", "점수 후보"),
            ("special", "특수 행동"),
            ("plans", "쯔모 전망"),
            ("mask", "행동×점수"),
        )
        if stats.get(key := "graph_oversize_" + axis)
    ]
    if reasons:
        text += "  초과 원인 " + ", ".join(reasons)
    if ticks := stats.get("prism_joined_ticks"):
        text += f"  PRISM {stats.get('prism_joined_waves', 0):,}묶음 → {ticks:,}회 배정"
        if saved := stats.get("prism_report_bytes_saved"):
            text += f"  전이 보고 절감 {saved / 2**20:,.1f} MiB"
    elif ticks := stats.get("prism_ticks"):
        waves = stats.get("prism_wave_steps", 0)
        text += f"  분기 묶음 처리 {waves:,}회 (배정당 {waves / ticks:.1f}개)"
    if skipped := stats.get("critic_rows_skipped"):
        text += f"  Critic {stats.get('critic_rows', 0):,}행 처리 · {skipped:,}행 생략"
    if packs := stats.get("shape_packs"):
        text += (
            f"  묶음 재배치 {packs:,}회  이력 {stats.get('shape_history_saved', 0):,}칸"
            f"  쯔모 전망 {stats.get('shape_draws_saved', 0):,}칸 절감"
        )
    if roots := stats.get("prism_sorted_roots"):
        text += f"  잔여 패산별 정렬 {roots:,}지점"
    if budget := stats.get("prism_queued_budget"):
        text += f"  PRISM 대기 중 가동 {stats.get('prism_queued_live', 0) / budget:.1%}  보충 대기 사유(회)"
        for key, label in (
            ("live", "가동 상한"),
            ("resident", "정산 대기 포함 상한"),
            ("waves", "묶음 상한"),
            ("roots", "후보 부족"),
        ):
            text += f"  {label} {stats.get('prism_block_' + key, 0):,}"
    if not text and total:
        text = f"기본 추론 {total:,}회"
    return text.strip()


def learner_detail(stats):
    costs = stats.get("detail_ms_per_step", {})
    if not costs:
        return ""
    spans = [tower_text(costs)]
    if "prediction_loss" in costs:
        spans.append(f"예측 손실·진단 {costs['prediction_loss']:.1f}ms")
    return "  ".join(filter(None, spans))


def device_samples(sample):
    """Pair whole-device samples with recent local reports only."""
    from experiments.mahjong_wu_display import phase_name
    from experiments.mahjong_wu_progress import STALE_SECONDS

    phases = {}
    learner = None
    for p in sample.get("progress", []):
        if "phase" not in p or sample["unix"] - p.get("time", 0) >= STALE_SECONDS:
            continue
        if "shard" in p:
            phases[p.get("gpu_index", p["shard"])] = phase_name(p["phase"])
        else:
            learner = phase_name(p["phase"])
    ids = sample.get("gpu_indices")
    for i, used in re.findall(r"GPU(\d+) \d+% (\d+)/\d+ MiB", sample.get("gpu", "")):
        if ids is not None and int(i) not in ids:
            continue
        logical = ids.index(int(i)) if ids else int(i)
        phase = phases.get(logical, learner)
        if phase:
            yield phase, logical, int(used)


def read(out, *, samples=True):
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
    if samples and devices.is_file():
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
                    r.setdefault("device_samples", []).extend(device_samples(sample))
    return rows


def distribution(samples):
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "median": median(ordered),
        "p95": ordered[ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
    }


def host_tail(profiles):
    """Pool per-worker slow batches. GC overlaps the interrupted stage."""
    stages = Counter()
    n = total = 0
    gc = slow_gc = 0.0
    for row in profiles:
        tail = row.get("slowest_5pct")
        if not tail:
            continue
        total += row["batches"]
        gc += row["gc_seconds"]
        n += tail["batches"]
        slow_gc += tail["gc_seconds"]
        stages.update(tail["wall"])
    if not n:
        return {}
    return {
        "batches": n,
        "ms_per_batch": {k: 1000 * v / n for k, v in stages.most_common()},
        "gc_ms_per_batch": 1000 * gc / total,
        "slow_gc_ms_per_batch": 1000 * slow_gc / n,
    }


def tail_text(tail, names=None):
    names = names or {}
    parts = "  ".join(
        f"{names.get(k, k)} {v:.1f}ms"
        for k, v in list(tail["ms_per_batch"].items())[:4]
    )
    return (
        f"느린 5% ({tail['batches']:,}배치)  {parts}"
        f"  GC 포함 시간 전체 {tail['gc_ms_per_batch']:.2f}ms"
        f" / 느린 구간 {tail['slow_gc_ms_per_batch']:.2f}ms"
    )


def preview_summary(profiles):
    """Weight per-call means by completed calls, and time shares by worker time."""
    totals = Counter()
    p95 = []
    for row in profiles:
        native = row.get("native", {})
        if not native.get("device_input_batches"):
            continue
        if "preview" not in row:
            # Older builds only recorded a subset of the forward pass.
            if "preview_forward" in row.get("towers", {}):
                totals["legacy_seconds"] += row["towers"]["preview_forward"]
                totals["legacy_batches"] += native["device_input_batches"]
            continue
        sample = row["preview"]
        totals.update(
            batches=native["device_input_batches"],
            calls=native["preview_batches"] - native.get("joint_preview_saved", 0),
            main_saved=native.get("joint_main_saved", 0),
            preview_saved=native.get("joint_preview_saved", 0),
            shared_rows=native.get("joint_live_prism_rows", 0),
            rows=native.get("preview_rows", 0),
            rolling_rows=native.get("rolling_preview_rows", 0),
            rolling_calls=native.get("rolling_preview_calls", 0),
            mixed_calls=native.get("rolling_mixed_calls", 0),
            ready_rows=native.get("rolling_ready_rows", 0),
            elapsed=row["seconds"],
        )
        for key in ("prepare", "infer", "main_join", "measured", "pending"):
            totals[key] += sample.get(key, 0)
        if sample.get("p95_ms") is not None:
            p95.append(sample["p95_ms"])
    result = {}
    if totals["legacy_batches"]:
        result["legacy_forward_ms_per_batch"] = (
            1000 * totals["legacy_seconds"] / totals["legacy_batches"]
        )
    if totals["batches"]:
        extra = totals["prepare"] + totals["infer"]
        result.update(
            batches=totals["batches"],
            calls=totals["calls"],
            rows=totals["rows"],
            measured=totals["measured"],
            pending=totals["pending"],
            ms_per_batch=1000 * extra / totals["batches"],
            fraction=extra / totals["elapsed"] if totals["elapsed"] else 0,
        )
        if totals["rolling_calls"]:
            result["rolling"] = {
                k: totals[k]
                for k in ("rolling_rows", "rolling_calls", "mixed_calls", "ready_rows")
            }
        if totals["main_saved"] or totals["preview_saved"]:
            result["joint"] = {
                k: totals[k] for k in ("main_saved", "preview_saved", "shared_rows")
            }
        if totals["measured"]:
            scale = 1000 / totals["measured"]
            result.update(
                ms_per_call=extra * scale,
                prepare_ms=totals["prepare"] * scale,
                infer_ms=totals["infer"] * scale,
                main_join_ms=totals["main_join"] * scale,
            )
        if p95:
            result["max_worker_p95_ms"] = max(p95)
    return result


def preview_text(stats):
    parts = []
    if rolling := stats.get("rolling"):
        parts.append(
            f"후속 타패 {rolling['rolling_rows']:,}행  결정과 동시 추론 {rolling['mixed_calls']:,}/{rolling['rolling_calls']:,}회"
            f"  함께 진행한 결정 {rolling['ready_rows']:,}행 (본 추론 시간에 포함)"
        )
    if "batches" in stats and (stats["calls"] or not rolling):
        parts.append(
            f"후속 타패 {stats['calls']:,}/{stats['batches']:,}배치  전체 배치당 {stats['ms_per_batch']:.2f}ms  수집 시간 대비 {stats['fraction']:.1%}"
        )
        if stats["measured"]:
            parts.append(
                f"호출당 {stats['ms_per_call']:.2f}ms (입력 {stats['prepare_ms']:.2f} + 추론·선택 {stats['infer_ms']:.2f})"
            )
        if "max_worker_p95_ms" in stats:
            parts.append(f"수집기별 p95 최대 {stats['max_worker_p95_ms']:.2f}ms")
        if stats["pending"]:
            parts.append(f"측정 대기 {stats['pending']:,}건")
        if stats["measured"]:
            parts.append(
                f"별도 본 입력 조립·결과 연결 {stats['main_join_ms']:.2f}ms/호출"
            )
    if joint := stats.get("joint"):
        parts.append(
            f"합산으로 절약한 호출  본 추론 {joint['main_saved']:,}회  후속 {joint['preview_saved']:,}회  본 대국과 함께 추론한 PRISM {joint['shared_rows']:,}행"
        )
    if "legacy_forward_ms_per_batch" in stats:
        parts.append(
            f"이전 로그 후속 추론만 {stats['legacy_forward_ms_per_batch']:.2f}ms/배치"
        )
    return "  ".join(parts)


ROLLIN_REASONS = {
    "rollin_limit_rows": "⅓ 한도 초과",
    "rollin_split_rows": "배치 분할",
    "rollin_disabled_rows": "합산 끔",
    "rollin_unsupported_rows": "경로 미지원",
}


def trim_text(stats):
    parts = []
    for group, source in (("", "원본"), ("rollin_", "롤인")):
        savings = []
        for name, label in (
            ("history", "이력"),
            ("quotes", "화료 전망"),
            ("options", "특수 행동"),
            ("draws", "34패 전망"),
        ):
            capacity = stats.get(f"{group}trim_{name}_capacity")
            if capacity:
                used = stats[f"{group}trim_{name}_slots"]
                savings.append(f"{label} {1 - used / capacity:.1%}")
        if savings:
            parts.append(f"{source} 슬롯 절감  " + "  ".join(savings))
    if slots := stats.get("fused_draw_faces"):
        parts.append(f"쯔모 전망 커널 {slots:,}패")
    if rows := stats.get("fused_gather_rows"):
        parts.append(f"입력 수집 커널 {rows:,}행")
    return "PPO 입력  " + " / ".join(parts) if parts else ""


def separate_rollin_text(stats, *, separate=None):
    """Report only observed routing decisions. Old metrics had no reason codes."""
    fields = [
        f"{label} {stats[key]:,}행"
        for key, label in ROLLIN_REASONS.items()
        if stats.get(key)
    ]
    if separate is not None:
        missing = separate - sum(stats.get(key, 0) for key in ROLLIN_REASONS)
        if missing > 0:
            fields.append(f"사유 미기록 {missing:,}행")
    if count := stats.get("rollin_no_reader_grad_rows"):
        fields.append(f"예측기 역전파용 저장 절감 {count:,}행")
    return "롤인 별도 처리  " + "  ".join(fields) if fields else ""


def ppo_text(stats):
    def span(bounds):
        low, high = bounds
        return f"{low:,}~{high:,}" if low != high else f"{low:,}"

    peaks = stats.get("peak_mib", [])
    parts = [f"PPO 초당 {stats['rows_per_second']:,.0f}행"]
    if size := stats.get("optimizer_minibatch"):
        parts.append(f"optimizer 배치 상한 {size:,}행")
    if bounds := stats.get("batch_range"):
        parts.append(f"순전파 전체 {span(bounds)}행")
    parts.append(f"순전파 상한 {stats['microbatch']:,}행")
    if counts := stats.get("rank_rows"):
        parts.append(f"DDP 장치별 결정 {counts}")
    if local := stats.get("rank_batch_range"):
        parts.append(f"DDP 장치당 순전파 {span(local)}행")
    elif bounds and (counts or peaks):
        parts.append(f"GPU당 평균 최대 {bounds[1] / len(counts or peaks):,.1f}행")
    if stats.get("ddp_skipped") == "sparse_practice":
        parts.append("장치별 연습 행 부족으로 기본 학습기 사용")
    if peaks:
        parts.append(
            "학습기 최대 할당 "
            + "  ".join(f"GPU{i} {m:,} MiB" for i, m in enumerate(peaks))
        )
    if stats.get("token_capacity"):
        parts.append(
            f"토큰 슬롯 절감 {1 - stats['token_slots'] / stats['token_capacity']:.1%}"
        )
    if trimmed := trim_text(stats):
        parts.append(trimmed)
    if stats.get("observer_rows"):
        parts.append(
            f"상대 예측 {stats['observer_rows']:,}행  공개 정보 재평가 +{stats.get('public_extra_rows', 0):,}행"
        )
    if joined := stats.get("rollin_joint_rows"):
        parts.append(f"본 대국과 함께 학습한 롤인 {joined:,}행")
    if separate := separate_rollin_text(stats):
        parts.append(separate)
    if skipped := stats.get("rollin_ties_skipped"):
        parts.append(f"동률 롤인 {skipped:,}행 연산 생략")
    if stats.get("flash_calls"):
        parts.append(
            f"BF16 Flash {stats['flash_calls']:,}회  컴파일 FFN {stats.get('compiled_ffn_calls', 0):,}회"
        )
    if "reused_ranks" in stats:
        parts.append("DDP 재사용" if stats["reused_ranks"] else "DDP 시작")
    if stats["measured_steps"]:
        labels = {
            "inputs": "입력",
            "rollin": "롤인 순전파·역전파",
            "forward": "순전파"
            if stats.get("backend") == "ddp"
            else "복제·순전파·출력 수집",
            "loss": "손실",
            "backward": "역전파·DDP 통합"
            if stats.get("backend") == "ddp"
            else "역전파",
            "reduce": "기울기 통합",
            "step": "클리핑·갱신",
        }
        parts.append(
            "\n    optimizer 1회당 "
            + "  ".join(
                f"{label} {stats['ms_per_step'][k]:.1f}ms"
                for k, label in labels.items()
                if k in stats["ms_per_step"]
            )
        )
        if detail := learner_detail(stats):
            parts.append(f"\n    optimizer 표본 {stats['detail_samples']}회  {detail}")
    return "  ".join(parts)


def summarize(rows):
    from experiments.mahjong_wu_display import peak_memory

    # Critical-path wall times are per update. Never add times from concurrent
    # workers, the background practice pool, or overlapping PRISM branches.
    grouped = defaultdict(list)
    for r in rows:
        # Keep drill experiments separate across resumes, including older
        # local-only updates whose timings predate optimizer_minibatch.
        rounds = batch = backend = None
        if r["start"] != "normal":
            rounds = r.get("practice_rounds")
            timing = r.get("ppo_timing") or {}
            batch = r.get("ppo_minibatch", timing.get("optimizer_minibatch"))
            backend = timing.get("backend", "local") if timing else None
        grouped[r.get("wu_phase"), r["start"], rounds, batch, backend].append(r)
    result = []
    for (phase, start, rounds, batch, backend), group in grouped.items():
        timings = defaultdict(list)
        stages = defaultdict(Counter)
        previews = defaultdict(list)
        waits = defaultdict(Counter)
        batches = Counter()
        rates = defaultdict(list)
        matches = normal_seconds = normal_updates = 0
        prep = Counter()
        transfers = defaultdict(list)
        active = 0
        usage = defaultdict(list)
        device_memory = defaultdict(list)
        allocator = defaultdict(list)
        for r in group:
            for phase_name, index, mib in r.get("device_samples", []):
                device_memory[phase_name, index].append(mib)
            for phase_name, peaks in peak_memory(r).items():
                for index, mib in peaks.items():
                    allocator[phase_name, index].append(mib)
            for key in ("prefetch_gpu_wait_ms", "prefetch_gpu_copy_ms"):
                if key in r:
                    transfers[key].append(r[key])
            for sample in r.get("gpu_samples", []):
                for device, v in sample.items():
                    usage[device].append(v)
            for k, v in r.items():
                if k.endswith("_seconds") and isinstance(v, (float, int)):
                    timings[k].append(v)
            if (duration := r.get("update_seconds", 0)) > 0:
                units = "matches" if r["start"] == "normal" else "practice_rounds"
                if (
                    units == "matches"
                    and r.get("matches", 0) > 0
                    and not r.get("metrics_incomplete")
                ):
                    normal_updates += 1
                    matches += r["matches"]
                    normal_seconds += duration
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
                    previews[label].append(profile)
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
        measured = [
            r
            for r in group
            if r.get("update_seconds", 0) > 0 and "prism_after_play_seconds" in r
        ]
        duration = sum(r["update_seconds"] for r in measured)
        tail_seconds = sum(r["prism_after_play_seconds"] for r in measured)
        overlap = [r for r in group if r.get("prism_overlap_workers")]
        slots = sum(r.get("prism_queue_budget", 0) for r in overlap)
        idle = sum(r.get("prism_queue_idle", 0) for r in overlap)
        result.append(
            {
                "phase": phase,
                "start": start,
                "updates": len(group),
                "latest_update": group[-1].get("iteration"),
                "practice_rounds": rounds,
                "practice_minibatch": batch,
                "practice_backend": backend,
                "prism": review.prism_metrics(group)
                if any("prism_rollin_share" in r for r in group)
                else None,
                "latest_ppo": next(
                    (r["ppo_timing"] for r in reversed(group) if r.get("ppo_timing")),
                    None,
                ),
                "normal_projection": {
                    "updates": normal_updates,
                    "matches": matches,
                    "seconds": normal_seconds,
                    "matches_per_second": matches / normal_seconds,
                    "days_per_18m_matches": MAHJAX_MATCHES
                    * normal_seconds
                    / matches
                    / 86400,
                    # Retain the previous field for saved profile readers.
                    "days_per_10m_matches": 10_000_000
                    * normal_seconds
                    / matches
                    / 86400,
                }
                if matches
                else None,
                "prep": dict(prep),
                "prefetch_ms": {k: distribution(v) for k, v in transfers.items()},
                "slowest_5pct": {
                    k: tail for k, v in previews.items() if (tail := host_tail(v))
                },
                "preview": {
                    k: cost for k, v in previews.items() if (cost := preview_summary(v))
                },
                "collector_acceleration": {
                    k: stats for k, v in previews.items() if (stats := acceleration(v))
                },
                "prism_started_during_play_workers": active,
                "inference_ms_per_batch": {
                    k: costs for k, v in previews.items() if (costs := tower_ms(v))
                },
                "prism_overlap": {
                    "updates": len(overlap),
                    "queued_utilization": 1 - idle / slots if slots else None,
                    **{
                        key: sum(r.get("prism_" + key, 0) for r in overlap)
                        for key in (
                            "early_roots",
                            "refill_waves",
                            "unstarted_pairs",
                            "queue_below_half",
                            "prep_ready",
                            "prep_workers",
                        )
                    },
                }
                if overlap
                else None,
                "prism_after_play": {
                    "updates": len(measured),
                    "seconds": tail_seconds,
                    "update_seconds": duration,
                    "share": tail_seconds / duration,
                }
                if duration
                else None,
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
                "device_memory_mib": {
                    f"{name} GPU{i}": distribution(values)
                    for (name, i), values in device_memory.items()
                },
                "allocator_peak_mib": {
                    f"{name} GPU{i}": distribution(values)
                    for (name, i), values in allocator.items()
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


def show(out, last, as_json, *, brief=False, rows=None):
    if last < 0:
        raise ValueError("--last must be non-negative")
    if rows is None:
        rows = read(out, samples=False) if brief else read(out)
    if brief:
        from experiments.mahjong_wu_display import show_brief

        return show_brief(out, rows, last)
    rows = rows[-last:]
    report = summarize(rows)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        return
    if not report:
        print("저장 완료된 갱신이 없습니다.")
        return
    saved = [
        r
        for r in rows
        if r.get("update_seconds", 0) > 0 and r.get("checkpoint_seconds") is not None
    ]
    if saved:
        duration = sum(r["update_seconds"] for r in saved)
        seconds = sum(r["checkpoint_seconds"] for r in saved)
        print(
            f"모델 저장  {len(saved):,}/{len(rows):,}회 측정  "
            f"{seconds:.2f}초 / 갱신 {duration:.1f}초 ({seconds / duration:.2%})  "
            f"회당 평균 {seconds / len(saved):.3f}초  최대 {max(r['checkpoint_seconds'] for r in saved):.3f}초"
        )
    measured = [s["prism_after_play"] for s in report if s["prism_after_play"]]
    if measured:
        seconds = sum(m["seconds"] for m in measured)
        total = sum(m["update_seconds"] for m in measured)
        n = sum(m["updates"] for m in measured)
        print(
            f"갱신 {n}/{len(rows)}회 측정  모두 대국을 마친 뒤 남은 PRISM {seconds:.1f}초 / {total:.1f}초 ({seconds / total:.1%})"
        )
    print("구간별 중앙값 / p95 (초)   병렬 작업과 하위 구간은 중복될 수 있습니다.")
    for section in report:
        title = f"단계 {section['phase'] or '-'}  {section['start']}  {section['updates']}회"
        if step := section["latest_update"]:
            title += f"  최근 {step:,}회차"
        if rounds := section["practice_rounds"]:
            title += f"  {rounds:,}국/회"
        if batch := section["practice_minibatch"]:
            title += f"  연습 PPO 최대 {batch:,}행"
        if backend := section["practice_backend"]:
            title += "  DDP" if backend == "ddp" else "  기본 학습기"
        print(title)
        if section["prism"]:
            print("  " + review.prism_text(section["prism"]))
        times = section["seconds"]
        if latest := section["latest_ppo"]:
            print("  최근 " + ppo_text(latest))
        if proj := section["normal_projection"]:
            print(
                f"  일반 갱신 {proj['updates']:,}회 합계 {proj['matches']:,}반장  초당 {proj['matches_per_second']:.2f}반장"
                f"  이 구간 속도에서 1,800만 반장 {proj['days_per_18m_matches']:.1f}일 (연습 제외)"
            )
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
        for title, key in (
            ("장치 사용량 표본", "device_memory_mib"),
            ("프로세스 최대 할당", "allocator_peak_mib"),
        ):
            for name, data in sorted(section[key].items()):
                print(
                    f"  {title}  {name}  중앙 {data['median'] / 1024:.1f} · 최대 {data['max'] / 1024:.1f} GiB  {data['n']}건"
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
                ("PRISM 사전 평가", "prism_before_seconds"),
                ("PRISM 사후 평가", "prism_after_seconds"),
            ],
            [
                ("사전 준비 최대", "prefetch_max_seconds"),
                ("준비 지연 최대", "prefetch_late_max_seconds"),
                ("준비 여유", "prefetch_slack_seconds"),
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
        for key, label in (
            ("prefetch_gpu_copy_ms", "사전 GPU 전송"),
            ("prefetch_gpu_wait_ms", "주 스트림 대기"),
        ):
            if v := section["prefetch_ms"].get(key):
                print(
                    f"  {label} 최대  중앙값 {v['median']:.3f}ms  p95 {v['p95']:.3f}ms"
                )
        if tail_time := section["prism_after_play"]:
            print(
                f"  전체 수집기 대국 종료 후 PRISM {tail_time['seconds']:.1f}초 / "
                f"갱신 {tail_time['update_seconds']:.1f}초 ({tail_time['share']:.1%}, {tail_time['updates']}회 합산)"
            )
        if (ratio := section["prism_tail_step_fraction"]) is not None:
            print(f"  수집기별 대국 후에 처리한 PRISM 스텝 비율 {ratio:.1%}")
        if info := section["prism_overlap"]:
            util = info["queued_utilization"]
            print(
                f"  PRISM 보충 적용 {info['updates']}회  조기 투입 {info['early_roots']:,}지점"
                f"  종료 시 미투입 {info['unstarted_pairs']:,}지점"
                + (f"  대기열 있을 때 가동 {util:.1%}" if util is not None else "")
            )
            if info["prep_workers"]:
                print(
                    f"  분기 종료 시 GPU 학습 자료 준비 완료 {info['prep_ready']}/{info['prep_workers']}건"
                )
        for name, stats in section["collector_acceleration"].items():
            print(f"  {name}  {acceleration_text(stats)}")
        for name, costs in section["inference_ms_per_batch"].items():
            print(f"  {name} 수집 추론/배치  {tower_text(costs)}")
        for name, parts in section["host_ms_per_batch"].items():
            if tail := section["slowest_5pct"].get(name):
                print(f"  {name} {tail_text(tail)}")
            if preview := section["preview"].get(name):
                print(f"  {name} {preview_text(preview)}")
            print(
                f"  {name} 배치당 호스트 시간 상위 4개(ms)  "
                + "  ".join(f"{k} {v:.2f}" for k, v in list(parts.items())[:4])
            )
            if waits := section["wait_ms_per_batch"].get(name):
                print(
                    "    호스트 대기 세부(ms)  "
                    + "  ".join(f"{k} {v:.3f}" for k, v in waits.items())
                )
