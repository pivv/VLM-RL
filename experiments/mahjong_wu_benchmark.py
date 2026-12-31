"""Compare committed WU full matches with a local run of upstream MahJax PPO."""

import argparse
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiments import mahjong_wu_bench_jax as reference
from experiments import mahjong_wu_jax_runtime as runtime
from experiments import mahjong_wu_profile as profile
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_args import EVENT_RATES, LEGACY_EVIDENCE
from experiments.mahjong_wu_scale import MAHJAX_MATCHES
from experiments.run_storage import atomic, digest


def reserve_report(requested):
    """Claim a new report, even when two nodes start the same command."""
    requested.parent.mkdir(parents=True, exist_ok=True)
    for n in count(1):
        candidate = (
            requested
            if n == 1
            else requested.with_name(f"{requested.stem}-{n}{requested.suffix}")
        )
        try:
            candidate.touch(exist_ok=False)
        except FileExistsError:
            if candidate.is_dir():
                raise IsADirectoryError(candidate)
            continue
        if candidate != requested:
            print(f"기존 보고서 보존  {requested}  새 보고서  {candidate}", flush=True)
        return candidate


def _evidence(manifest):
    defaults = LEGACY_EVIDENCE | dict.fromkeys(EVENT_RATES, 0.0)
    return {key: manifest.get(key, default) for key, default in defaults.items()}


def saved_probe(path, arch, gpus, evidence=None):
    """A partial comparison can contain valid WU timings but no CUDA probe."""
    previous = json.loads(path.read_text())
    if not isinstance(previous, dict):
        raise TypeError(f"{path}  WU 측정 보고서 형식을 확인하세요.")
    meta = previous.get("probe_info")
    rows = previous.get("graph_probe")
    if not isinstance(meta, dict) or not isinstance(rows, list):
        reason = previous.get("graph_probe_error") or "그래프 측정 기록 없음"
        raise TypeError(f"{path}  재사용할 수 있는 그래프 결과 없음  ({reason})")
    # Older probes predate the opt-in river and passage features.
    recorded = meta.get("evidence", {})
    if evidence is not None and (
        not isinstance(recorded, dict) or (_evidence({}) | recorded) != evidence
    ):
        raise ValueError(f"{path}  그래프 측정 예측기 설정이 다릅니다.")
    if meta.get("arch") != arch or meta.get("gpus") != gpus:
        raise ValueError(f"{path}  그래프 측정 모델 구조 또는 GPU 수가 다릅니다.")
    if len(rows) != gpus or not all(isinstance(row, dict) and row for row in rows):
        raise ValueError(f"{path}  GPU별 그래프 결과가 불완전합니다.")
    return meta, rows


def retry_probe(args, reference_path):
    cmd = [
        "bash",
        "scripts/mahjong_wu.sh",
        "compare-speed",
        "--out",
        str(args.out),
        "--gpus",
        str(args.gpus),
        "--last",
        str(args.last),
        "--probe-rows",
        str(args.probe_rows),
    ]
    if args.through is not None:
        cmd.extend(["--through", str(args.through)])
    if reference_path:
        cmd.extend(["--jax-result", str(reference_path)])
    else:
        cmd.append("--wu-only")
    # Omit --report to avoid another collision with a partial measurement.
    return shlex.join([*cmd, "--probe-latest" if args.probe_latest else "--probe"])


def runtime_env(gpus):
    env = dict(os.environ)
    visible = env.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpus)))).split(
        ","
    )
    if len(visible) < gpus or any(not v.strip() for v in visible[:gpus]):
        raise ValueError("CUDA_VISIBLE_DEVICES has too few devices")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:gpus])
    return env


def upstream(args, folder):
    reference.source(reference.SOURCE)
    path = folder / "reference.json"
    py, env = runtime.resolve(runtime_env(args.gpus))
    subprocess.run(
        [
            py,
            "-S",
            "-u",
            "-m",
            "experiments.mahjong_wu_bench_jax",
            "--devices",
            str(args.gpus),
            "--tables",
            str(args.tables),
            "--steps",
            str(args.steps),
            "--minibatch",
            str(args.minibatch),
            "--repeats",
            str(args.repeats),
            "--seed",
            str(args.seed),
            "--result",
            str(path),
        ],
        env=env,
        check=True,
    )
    return json.loads(path.read_text())


def snapshot_for_probe(out, folder):
    pointer = review.latest(out)
    if pointer is None:
        raise ValueError("비교할 WU 저장 기록 없음")
    commit = review.read(pointer)
    name = commit["file"]
    if Path(name).name != name:
        raise ValueError("잘못된 WU 저장 파일명")
    path = folder / "probe.pt"
    shutil.copyfile(out / name, path)
    if digest(path) != commit["sha256"]:
        raise ValueError("WU 저장 파일 무결성 대조 실패")
    return commit["step"]


def probe(args, folder, manifest):
    env = runtime_env(args.gpus)
    env.update(WU_FAST="1", WU_COMPILE="0")
    py = Path(".venv-cuda/bin/python")
    subprocess.run(
        [
            str(py) if py.exists() else sys.executable,
            "-u",
            "-m",
            "experiments.mahjong_wu_graph_probe",
            "--result",
            str(folder),
            "--rows",
            str(args.probe_rows),
            "--gpus",
            str(args.gpus),
            "--arch",
            json.dumps(manifest.get("arch") or {}),
            "--evidence",
            json.dumps(_evidence(manifest)),
            *(["--weights", str(folder / "probe.pt")] if args.probe_latest else []),
        ],
        env=env,
        check=True,
    )
    return [json.loads((folder / f"{i}.json").read_text()) for i in range(args.gpus)]


def rejected_launches(log, sessions):
    """Legacy run.json recorded launches even when another learner held the lock."""
    rejected = set()
    if not log or not log.is_file() or not sessions:
        return rejected
    launch = None
    lock_line = None
    header = re.compile(rb"^\[(.{19} UTC)\] ([0-9a-f]{7,64})$")
    with log.open("rb") as stream:
        for i, line in enumerate(stream):
            if match := header.match(line):
                lock_line = None
                try:
                    stamp = (
                        datetime.strptime(
                            match[1].decode("ascii"), "%Y-%m-%d %H:%M:%S UTC"
                        )
                        .replace(tzinfo=UTC)
                        .timestamp()
                    )
                except ValueError:
                    launch = None
                    continue
                # The header is written just after the manifest, to whole seconds.
                launch = next(
                    (
                        s["start_unix"]
                        for s in reversed(sessions)
                        if s.get("revision") == match[2].decode()
                        and "start_unix" in s
                        and -1 < stamp - s["start_unix"] < 30
                    ),
                    None,
                )
            elif launch is not None:
                if b'with lock(out / "learner.lock", wait=False)' in line:
                    lock_line = i
                elif (
                    lock_line is not None
                    and i - lock_line <= 10
                    and (
                        line.startswith(b"BlockingIOError: [Errno 11]")
                        or b"LockBusy:" in line
                        and b"learner.lock" in line
                    )
                ):
                    rejected.add(launch)
                    launch = None
    return rejected


def wu_summary(rows, last, manifest, *, log=None):
    rows = [
        r
        for r in rows
        if r["start"] == "normal"
        and r.get("update_seconds", 0) > 0
        and r.get("matches", 0) > 0
        and not r.get("metrics_incomplete")
    ][-last:]
    if not rows:
        raise ValueError("No complete WU normal update")

    def total(k):
        return sum(r.get(k, 0) for r in rows)

    steps = total("env_steps")
    branches = total("branch_steps")
    duration = total("update_seconds")
    collection = sum(
        r.get("collect_seconds", r.get("rollout_seconds", 0)) for r in rows
    )
    ppo = sum(r.get("ppo_update_seconds", r.get("ppo_seconds", 0)) for r in rows)
    trained = sum(
        (r.get("ppo_steps", 0) + r.get("prism_rollin_rows", 0)) * r.get("ppo_epochs", 1)
        for r in rows
    )
    if min(steps, collection, ppo, trained) <= 0:
        raise ValueError("Missing WU step counts or timing fields")
    tail = (
        total("prism_after_play_seconds")
        if all("prism_after_play_seconds" in r for r in rows)
        else None
    )

    sessions = manifest.get("sessions", [])
    rejected = set()
    if any(not r.get("learner_session") for r in rows):
        rejected = rejected_launches(log, sessions)
    updates = []
    for r in rows:
        info = r.get("learner_session")
        source = "learner"
        if not info:
            info = next(
                (
                    s
                    for s in reversed(sessions)
                    if s.get("start_unix") not in rejected
                    and s.get("start_unix", float("inf")) <= r.get("start_unix", 0)
                ),
                {},
            )
            source = "estimated" if info.get("revision") else "unknown"
        acceleration = profile.acceleration(
            sample
            for worker in r.get("collector_latency", [])
            for sample in worker.values()
        )
        counts = review.totals([r])
        updates.append(
            {
                "iteration": r["iteration"],
                "seconds": r["update_seconds"],
                "matches": r["matches"],
                "revision": info.get("revision"),
                "revision_source": source,
                "session_start_unix": info.get("start_unix"),
                "collection": info.get("collection"),
                "collector_acceleration": acceleration,
                "rounds": counts["rounds"],
                "win_rate": counts["win_rate"],
                "deal_in_rate": counts["deal_in_rate"],
                "draw_tenpai_rate": counts["draw_tenpai_rate"],
                "devices": info.get("gpus", manifest.get("gpus", [])),
                "microbatch": r.get("ppo_timing", {}).get(
                    "microbatch", info.get("ppo_microbatch")
                ),
                "branch_steps": r.get("branch_steps", 0),
                "main_steps": r["env_steps"],
                "prism_after_play_seconds": r.get("prism_after_play_seconds"),
                "prism_review_batch": r.get("prism_review_batch"),
                "prism_review_rows": r.get("prism_review_rows"),
                "prism_review_reused": r.get("prism_review_reused"),
            }
        )
    return {
        "updates": updates,
        "rejected_launches": [
            {k: s.get(k) for k in ("start", "start_unix", "revision")}
            for s in sessions
            if s.get("start_unix") in rejected
        ],
        "matches": total("matches"),
        "main_steps": steps,
        "branch_steps": branches,
        "trained_rows": trained,
        "rollin_detail": {
            key: sum(r.get("ppo_timing", {}).get(key, 0) for r in rows)
            for key in (*profile.ROLLIN_REASONS, "rollin_no_reader_grad_rows")
        },
        "rollin_joint_rows": sum(
            r.get("ppo_timing", {}).get("rollin_joint_rows", 0) for r in rows
        ),
        "rollin_ties_skipped": sum(
            r.get("ppo_timing", {}).get("rollin_ties_skipped", 0) for r in rows
        ),
        "matches_per_second": total("matches") / duration,
        "wall_seconds": {
            "total": duration,
            "collection": collection,
            "ppo": ppo,
            "other": duration - collection - ppo,
            "prism_tail_within_collection": tail,
            **{
                key: total(key + "_seconds")
                for key in ("prism_before", "prism_after", "checkpoint")
                if all(r.get(key + "_seconds") is not None for r in rows)
            },
        },
        "seconds_per_million": {
            "end_to_end": 1e6 * duration / steps,
            "collection_per_main_step": 1e6 * collection / steps,
            "collection_per_all_steps": 1e6 * collection / (steps + branches),
            "learning_per_main_step": 1e6 * ppo / steps,
            "learning_per_training_row": 1e6 * ppo / trained,
        },
        "profile": profile.summarize(rows),
    }


def compare_update(wu, baseline):
    """Compare equal match counts and expose any changes in work per match."""
    old = baseline["updates"][-1]
    n = old["matches"]
    ratio = n / wu["matches"]
    stages = ("total", "collection", "ppo", "other")
    before = {
        k: baseline["wall_seconds"][k] * (n / baseline["matches"]) for k in stages
    }
    after = {k: wu["wall_seconds"][k] * ratio for k in stages}
    # Tied roll-ins count towards the learner's nominal budget but do not
    # execute a forward or backward pass on the compacted path.
    processed_rates = [
        (s["trained_rows"] - s["rollin_ties_skipped"]) / s["wall_seconds"]["ppo"]
        for s in (baseline, wu)
    ]
    return {
        "iteration": old["iteration"],
        "iterations": [u["iteration"] for u in baseline["updates"]],
        "revision": old["revision"],
        "matches": n,
        "baseline_seconds": before,
        "current_seconds": after,
        "speedup": before["total"] / after["total"],
        "goal_seconds": before["total"] / 2,
        "collection_speedup_per_step": baseline["seconds_per_million"][
            "collection_per_all_steps"
        ]
        / wu["seconds_per_million"]["collection_per_all_steps"],
        "ppo_speedup_per_row": baseline["seconds_per_million"][
            "learning_per_training_row"
        ]
        / wu["seconds_per_million"]["learning_per_training_row"],
        "ppo_processed_rows_per_second": processed_rates,
        "ppo_speedup_per_processed_row": processed_rates[1] / processed_rates[0],
        "mixed_sizes": any(r["matches"] != n for r in wu["updates"]),
    }


def compare(wu, ref):
    if (
        not isinstance(ref, dict)
        or ref.get("revision") != reference.REV
        or not ref.get("devices")
    ):
        raise ValueError("Expected output of the pinned MahJax PPO example")
    for u in wu["updates"]:
        if u["devices"] and len(u["devices"]) != len(ref["devices"]):
            raise ValueError("Different device counts in the two measurements")
    times = ref["median_seconds"]
    scale = 1e6 / ref["rows"]
    pairs = {
        "end_to_end": "train_step",
        "collection_per_main_step": "rollout",
        "collection_per_all_steps": "rollout",
        "learning_per_main_step": "update",
        "learning_per_training_row": "update",
    }
    result = {}
    for k, name in pairs.items():
        ours = wu["seconds_per_million"][k]
        theirs = times[name] * scale
        result[k] = {
            "wu_seconds": ours,
            "mahjax_seconds": theirs,
            "ratio": ours / theirs,
            "extra_seconds": ours - theirs,
        }
    return result


def display_rates(wu):
    print(
        "WU 일반 갱신",
        [u["iteration"] for u in wu["updates"]],
        f"{wu['matches']:,}반장  {wu['matches_per_second']:.2f}반장/s",
    )
    if comparison := wu.get("baseline"):
        old, new = comparison["baseline_seconds"], comparison["current_seconds"]
        ids = comparison.get("iterations", [comparison["iteration"]])
        label = str(ids[0]) if len(ids) == 1 else str(ids)
        print(
            f"{label}회 기준  {comparison['matches']:,}반장 환산  "
            f"{old['total']:.1f} → {new['total']:.1f}초  {comparison['speedup']:.2f}배  "
            f"2배 목표 {comparison['goal_seconds']:.1f}초"
        )
        print(
            f"수집 {old['collection']:.1f} → {new['collection']:.1f}초  "
            f"PPO {old['ppo']:.1f} → {new['ppo']:.1f}초  "
            f"기타 {old['other']:.1f} → {new['other']:.1f}초"
        )
        print(
            f"분기 포함 스텝당 수집 속도 {comparison['collection_speedup_per_step']:.2f}배  "
            f"원본·롤인 행당 PPO 속도 {comparison['ppo_speedup_per_row']:.2f}배"
        )
        if rates := comparison.get("ppo_processed_rows_per_second"):
            print(
                f"PPO 동률 생략 제외  {rates[0]:,.0f} → {rates[1]:,.0f}행/s  "
                f"{comparison['ppo_speedup_per_processed_row']:.2f}배"
            )
        if comparison["mixed_sizes"]:
            print("갱신별 반장 수가 다릅니다. 병렬도와 고정 비용이 달라질 수 있습니다.")


def project_matches(wu, info, committed):
    """Extrapolate only the elapsed time of actual self-play updates."""
    seconds = wu["wall_seconds"]["total"] / wu["matches"]
    target = info.get("goals", {}).get("matches") or info.get("wu_matches")
    projection = {"matches": MAHJAX_MATCHES, "seconds": MAHJAX_MATCHES * seconds}
    if baseline := wu.get("baseline"):
        previous = baseline["baseline_seconds"]["total"] / baseline["matches"]
        projection["baseline_seconds"] = MAHJAX_MATCHES * previous
    if target:
        projection["target_matches"] = target
        # All committed normal games contribute to progress, including short
        # batches and earlier sessions. Never infer it from the update number.
        normal = [r for r in committed if r.get("start") == "normal"]
        if normal and all((r.get("matches") or 0) > 0 for r in normal):
            left = max(0, target - sum(r["matches"] for r in normal))
            projection.update(remaining_matches=left, remaining_seconds=left * seconds)
    return projection


def show_projection(projection):
    def elapsed(seconds):
        days, rem = divmod(round(seconds / 60), 1440)
        hours, minutes = divmod(rem, 60)
        return f"{days}일 {hours}시간 {minutes}분"

    new = projection["seconds"]
    line = f"일반 자기대국 {projection['matches'] // 10_000:,}만 반장 예상  "
    if previous := projection.get("baseline_seconds"):
        change = previous - new
        line += f"{elapsed(previous)} → {elapsed(new)}"
        if round(change / 60):
            line += f"  {elapsed(abs(change))} {'단축' if change > 0 else '증가'}"
    else:
        line += elapsed(new)
    print(line)
    if "remaining_matches" in projection:
        print(
            f"저장 기준 일반 {projection['remaining_matches']:,}/{projection['target_matches']:,}반장 남음  약 {elapsed(projection['remaining_seconds'])}"
        )
    print(
        "일반 갱신 속도 유지 가정  PRISM·PPO·저장 포함  연습·별도 대결·중단 시간 제외"
    )


def restart_summary(rows, info, args, *, brief=False):
    """Restrict both sides to full, committed updates on matching hardware."""
    sessions = info.get("sessions", [])
    if not sessions or not (start := sessions[-1].get("start_unix")):
        raise ValueError("run.json에 실행 시각이 없습니다. --wu-only로 확인하세요.")
    session = sessions[-1]
    devices = session.get("gpus") or info.get("gpus", [])
    size = args.matches_per_update or (info.get("tables_per_gpu") or 0) * len(devices)
    if not devices or size <= 0:
        raise ValueError(
            "GPU와 갱신당 반장 수가 필요합니다. --matches-per-update를 확인하세요."
        )
    eligible = [
        row
        for row in rows
        if row["start"] == "normal"
        and row.get("matches") == size
        and row.get("update_seconds", 0) > 0
        and not row.get("metrics_incomplete")
        and (row.get("learner_session") or {}).get("gpus") == devices
    ]
    # A launcher entry alone does not establish which learner wrote an update.
    # In particular, do not fall back to rows from the previous launch.
    current = [r for r in eligible if r["learner_session"].get("start_unix") == start][
        -args.last :
    ]
    if not current:
        revision = (session.get("revision") or "-")[:8]
        print(
            f"이번 실행 {revision}  저장 완료된 일반 {size:,}반장 갱신 없음  이전 실행 제외"
        )
        return None
    prior = [
        r
        for r in eligible
        if (r["learner_session"].get("start_unix") or start) < start
        and (args.baseline_update is None or r["iteration"] == args.baseline_update)
    ]
    if args.baseline_update is not None and not prior:
        raise ValueError(
            f"기준 갱신은 이전 실행의 같은 GPU 구성, 일반 {size:,}반장이어야 합니다."
        )
    wu = wu_summary(current, args.last, info)
    if prior:
        anchor = prior[-1]
        run_start = anchor["learner_session"]["start_unix"]
        previous_rows = [
            r
            for r in eligible
            if r["iteration"] <= anchor["iteration"]
            and r["learner_session"].get("start_unix") == run_start
        ]
        count = getattr(args, "baseline_last", 1)
        if len(previous_rows) < count:
            raise ValueError(
                f"기준 실행의 일반 {size:,}반장 갱신은 {len(previous_rows)}회입니다. --baseline-last를 줄여 주세요."
            )
        baseline = wu_summary(previous_rows, count, info)
        wu["baseline"] = compare_update(wu, baseline)
    wu["projection"] = project_matches(wu, info, rows)
    show_projection(wu["projection"])
    display_rates(wu)
    update = wu["updates"][-1]
    version = (update["revision"] or "-")[:8]
    print(
        f"이번 실행 {version}  GPU {len(devices)}장  일반 {size:,}반장당 {wu['wall_seconds']['total'] / len(current):.1f}초"
    )
    if brief:
        return wu
    if memory := current[-1].get("learner_before_collect_mib"):
        print(
            f"최근 수집 시작 시 학습기 PID {current[-1]['learner_pid']}  GPU별 할당(MiB) "
            + "  ".join(f"G{i} {m:,}" for i, m in enumerate(memory))
        )
    seconds = wu["wall_seconds"]
    if "prism_before" in seconds and "prism_after" in seconds:
        times = (seconds["prism_before"] + seconds["prism_after"]) / len(current)
        batch = update["prism_review_batch"]
        previous = baseline["wall_seconds"] if prior else {}
        change = ""
        if "prism_before" in previous and "prism_after" in previous:
            mean = (previous["prism_before"] + previous["prism_after"]) / len(
                baseline["updates"]
            )
            change = f"  기준 대비 {times - mean:+.1f}초"
        print(
            f"PRISM 사전·사후 평가 평균 {times:.1f}초"
            + change
            + (f"  최근 최대 {batch:,}행" if batch else "")
        )
        if all(r.get("prism_review_reused") is not None for r in current):
            reused = sum(r["prism_review_reused"] for r in current)
            count = sum(r.get("prism_review_rows") or 0 for r in current)
            if count:
                print(
                    f"PRISM 사전 평가  수집값 재사용 {reused:,}/{count:,}행 ({reused / count:.1%})"
                    f"  재추론 {count - reused:,}행  사전 {seconds['prism_before'] / len(current):.1f}초"
                    f"  사후 {seconds['prism_after'] / len(current):.1f}초/갱신"
                )
    suffix = sum(
        r.get("prism_rollin_rows", 0) * r.get("ppo_epochs", 1) for r in current
    )
    processed = suffix - wu["rollin_ties_skipped"]
    if processed > 0:
        joined = wu["rollin_joint_rows"]
        share = joined / processed
        percent = f"{share:.3%}" if 0 < share < 0.001 else f"{share:.1%}"
        live = wu["trained_rows"] - suffix
        ratio_text = (
            f"  본 대국 100행당 롤인 {100 * processed / live:.1f}행" if live else ""
        )
        print(
            f"PPO 롤인 합산 기록 {joined:,}/{processed:,}행 ({percent})  동률 생략 제외"
            + ratio_text
        )
        if detail := profile.separate_rollin_text(
            wu["rollin_detail"], separate=processed - joined
        ):
            print(detail)
    for phase in ("normal", "prism"):
        samples = [
            w[phase]
            for r in current
            for w in r.get("collector_latency", [])
            if phase in w
        ]
        if costs := profile.tower_ms(samples):
            print(f"{phase} 추론/배치  {profile.tower_text(costs)}")
    latest = current[-1]
    timing = latest.get("ppo_timing", {})
    if costs := timing.get("ms_per_step"):
        stages = ("rollin", "inputs", "forward", "loss", "backward", "reduce", "step")
        copy = ""
        if "batched_grad_copy" in timing:
            copy = "  DDP 기울기 복사 " + (
                "묶음" if timing["batched_grad_copy"] else "개별"
            )
        print(
            f"PPO {latest['iteration']}회 optimizer 1회당  "
            + "  ".join(f"{k} {costs[k]:.1f}ms" for k in stages if k in costs)
            + copy
        )
        if detail := profile.learner_detail(timing):
            print(f"PPO 학습 표본  {detail}")
        if trimmed := profile.trim_text(timing):
            print(trimmed)
    usage = [
        v
        for r in current
        for sample in r.get("gpu_samples", [])
        for v in sample.values()
    ]
    peaks = [mib for r in current for _, _, mib in r.get("device_samples", [])]
    if usage:
        print(
            f"GPU 사용률 중앙값 {median(usage):.0f}%  표본 {len(usage):,}건"
            + (f"  장치 메모리 표본 최대 {max(peaks) / 1024:.1f} GiB" if peaks else "")
        )
    return wu


def display(wu, ref, diff):
    display_rates(wu)
    for s in wu["rejected_launches"]:
        print(f"학습기 잠금 실패로 제외  {s['start']}  {s['revision'][:8]}")
    versions = set()
    for update in wu["updates"]:
        version = update["revision"]
        source = {
            "learner": "학습기 기록",
            "estimated": "실행 시각 추정",
            "unknown": "미확인",
        }[update["revision_source"]]
        versions.add((version, update["session_start_unix"]))
        stats = update["collector_acceleration"]
        calls = stats.get("graph_calls", 0)
        total = calls + stats.get("eager_calls", 0)
        options = update.get("collection") or {}
        if options.get("graph") is False and not calls:
            graph = "그래프 끔"
        else:
            graph = (
                f"그래프 {calls:,}/{total:,}회" if total else "그래프 사용 기록 없음"
            )
        if options.get("join_prism") or stats.get("prism_joined_ticks"):
            graph += "  PRISM 통합 배정 " + (
                "사용" if stats.get("prism_joined_ticks") else "실행 기록 없음"
            )
        print(
            f"  {update['iteration']}회  {update['matches']:,}반장 / {update['seconds']:.1f}초"
            f"  {update['matches'] / update['seconds']:.2f}반장/s  {(version or '-')[:8]} ({source})  {graph}"
        )
        if update["win_rate"] is not None:
            ready = update["draw_tenpai_rate"]
            print(
                f"    {update['rounds']:,}국  화료 {update['win_rate']:.2%}  방총 {update['deal_in_rate']:.2%}"
                + (f"  유국 텐파이 {ready:.2%}" if ready is not None else "")
            )
    if len(versions) > 1:
        print(
            "여러 실행이 섞인 구간입니다. --last 1로 마지막 일반 갱신만 비교할 수 있습니다."
        )
    times = wu["wall_seconds"]
    print(
        f"전체 {times['total']:.1f}초  "
        f"수집 {times['collection']:.1f}초 ({times['collection'] / times['total']:.1%})  "
        f"PPO {times['ppo']:.1f}초 ({times['ppo'] / times['total']:.1%})  기타 {times['other']:.1f}초"
    )
    if "prism_before" in times and "prism_after" in times:
        before, after = times["prism_before"], times["prism_after"]
        fields = [
            f"기타 중 PRISM 사전 평가 {before:.1f}초",
            f"사후 평가 {after:.1f}초",
            f"합계 {before + after:.1f}초 ({(before + after) / times['total']:.1%})",
        ]
        sizes = {u.get("prism_review_batch") for u in wu["updates"]}
        if len(sizes) == 1 and None not in sizes:
            fields.append(f"최대 {sizes.pop():,}행")
        if "checkpoint" in times:
            fields.append(f"저장 {times['checkpoint']:.2f}초")
        print("  ".join(fields))
    if (tail := times["prism_tail_within_collection"]) is not None:
        print(
            f"수집 중 대국 종료 후 PRISM {tail:.1f}초  전체의 {tail / times['total']:.1%}"
        )
    print(
        f"본 대국 {wu['main_steps']:,}스텝  분기 {wu['branch_steps']:,}스텝  훈련 {wu['trained_rows']:,}행"
    )
    print(
        f"분기 포함 스텝 수는 본 대국의 {1 + wu['branch_steps'] / wu['main_steps']:.2f}배  "
        f"수집 {(wu['main_steps'] + wu['branch_steps']) / times['collection']:,.0f}스텝/s  "
        f"PPO {wu['trained_rows'] / times['ppo']:,.0f}행/s"
    )
    if joined := wu.get("rollin_joint_rows"):
        print(f"PPO 본 대국과 함께 학습한 롤인 {joined:,}행  순전파·역전파에 포함")
    if detail := profile.separate_rollin_text(wu.get("rollin_detail", {})):
        print(detail)
    if skipped := wu.get("rollin_ties_skipped"):
        print(
            f"동률 롤인 {skipped:,}행 연산 생략  원본·롤인 중 실제 처리 {wu['trained_rows'] - skipped:,}행"
        )
    for section in wu["profile"]:
        if (q := section["prism_overlap"]) and q["queued_utilization"] is not None:
            print(
                f"분기 대기열 있을 때 가동 {q['queued_utilization']:.1%}  본 대국 종료 시 미투입 {q['unstarted_pairs']:,}지점"
            )
        for name, costs in section["inference_ms_per_batch"].items():
            print(f"{name} 수집 추론/배치  {profile.tower_text(costs)}")
        for name, costs in section["host_ms_per_batch"].items():
            print(
                f"{name} 배치 상위  "
                + "  ".join(f"{k} {v:.1f}ms" for k, v in list(costs.items())[:4])
            )
            if stats := section["collector_acceleration"].get(name):
                print(profile.acceleration_text(stats))
            else:
                print(f"{name} 수집 그래프 사용 기록 없음")
        if (ppo := section["latest_ppo"]) and ppo.get("ms_per_step"):
            print(
                "PPO optimizer 1회당  "
                + "  ".join(f"{k} {v:.1f}ms" for k, v in ppo["ms_per_step"].items())
            )
    if not ref:
        return
    print(
        "MahJax",
        ref["devices"],
        f"장치당 {ref['per_device']}탁 × {ref['horizon']}스텝  배치 {ref['minibatch']}행",
    )
    print(
        "예열 제외 중앙값  "
        + "  ".join(f"{k} {v:.3f}초" for k, v in ref["median_seconds"].items())
    )
    if ref.get("probe_action_agreement"):
        print(
            f"분리 추론 시 원래 행동과 일치율 최소 {min(ref['probe_action_agreement']):.3%}  환경 재실행 보상·종료 일치"
        )
    print("100만 건당 시간                       WU       MahJax     WU/MahJax")
    labels = [
        "전체 / 본 대국 스텝",
        "수집 / 본 대국 스텝",
        "수집 / 분기 포함 스텝",
        "PPO  / 본 대국 스텝",
        "PPO  / 학습 행",
    ]
    for label, r in zip(labels, diff.values(), strict=True):
        print(
            f"{label}"
            + " " * (30 - len(label) - sum(ord(c) > 127 for c in label))
            + f"{r['wu_seconds']:10.2f}초  {r['mahjax_seconds']:9.2f}초  {r['ratio']:7.2f}배"
        )
    print(
        "WU는 반장 완주와 분기 포함, MahJax는 고정 길이 수집. 학습 행은 마스킹 전 처리량 기준."
    )
    print("분리 측정은 전이 저장 비용이 달라 전체 시간과 합계가 다를 수 있음.")
    gap = max(
        ("collection_per_main_step", "learning_per_main_step"),
        key=lambda k: diff[k]["extra_seconds"],
    )
    if diff[gap]["extra_seconds"] > 0:
        print(
            "본 대국 스텝당 시간 차이가 가장 큰 단계",
            "수집" if gap.startswith("collection") else "학습",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--since-restart",
        action="store_true",
        help="Show only full WU updates from the latest launch, against a prior launch. No GPU work.",
    )
    parser.add_argument(
        "--baseline-update",
        type=int,
        help="Compare only subsequent normal updates against this saved normal update",
    )
    parser.add_argument(
        "--baseline-last",
        type=int,
        default=1,
        help="With --since-restart, average N full updates from one previous launch ending at the baseline",
    )
    parser.add_argument(
        "--matches-per-update",
        type=int,
        help="Filter completed normal updates by hanchan count before applying --last",
    )
    parser.add_argument(
        "--through",
        type=int,
        help="End the WU timing window at this committed update (inclusive)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Output path. Existing reports are preserved using numbered filenames.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Also validate and time WU CUDA graphs on repeated fixture inputs",
    )
    parser.add_argument(
        "--probe-latest",
        action="store_true",
        help="Probe the most recently committed VRPO policy and compare collector precision modes",
    )
    parser.add_argument(
        "--probe-result",
        type=Path,
        help="Attach an existing WU graph probe from another node",
    )
    parser.add_argument(
        "--python-version",
        help="Target CPython minor on the GPU node for --prepare (e.g. 3.12)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check-only",
        action="store_true",
        help="Verify the offline JAX installation and visible GPUs without timing",
    )
    group.add_argument("--prepare", action="store_true")
    group.add_argument(
        "--jax-result", type=Path, help="Reuse a previous report without running JAX"
    )
    group.add_argument(
        "--wu-only", action="store_true", help="Read committed WU metrics only"
    )
    for name, default in {
        "last": 2,
        "gpus": 2,
        "tables": 1024,
        "steps": 256,
        "minibatch": 2048,
        "repeats": 4,
        "seed": 1222,
        "probe_rows": 512,
    }.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    args = parser.parse_args()
    if args.baseline_last < 1 or (not args.since_restart and args.baseline_last != 1):
        parser.error("--baseline-last requires --since-restart and a positive count")
    if args.since_restart and (
        args.prepare
        or args.check_only
        or args.jax_result
        or args.probe
        or args.probe_result
        or args.probe_latest
        or args.through is not None
    ):
        parser.error("--since-restart reads the latest WU session only")
    if args.python_version and not args.prepare:
        parser.error("--python-version is only used with --prepare")
    if args.probe_latest:
        args.probe = True
    if args.probe_result and args.probe:
        parser.error("select --probe or --probe-result")
    if args.prepare or args.check_only:
        if args.gpus < 1:
            parser.error("--gpus must be positive")
        try:
            reference.source(reference.SOURCE, fetch=args.prepare)
            if args.prepare:
                runtime.prepare(args.python_version)
                print("MahJax PPO 소스와 패키지 준비 완료")
            else:
                runtime.resolve(runtime_env(args.gpus), devices=args.gpus)
                print("MahJax CUDA 검사 통과")
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            raise SystemExit(str(exc)) from None
        return
    if (
        not args.out
        or min(
            args.last, args.gpus, args.tables, args.steps, args.minibatch, args.repeats
        )
        < 1
    ):
        parser.error("--out and positive sizes are required")
    manifest = args.out / "run.json"
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    rows = profile.read(args.out)
    if args.matches_per_update is not None and args.matches_per_update <= 0:
        parser.error("--matches-per-update must be positive")
    if args.since_restart:
        try:
            wu = restart_summary(rows, info, args)
        except ValueError as exc:
            parser.error(str(exc))
        if wu and args.report:
            try:
                path = reserve_report(args.report)
            except OSError as exc:
                parser.error(f"보고서 저장 경로 확인  {args.report}  {exc}")
            with atomic(path) as output:
                output.write(
                    json.dumps(
                        {"wu": wu}, ensure_ascii=False, allow_nan=False, indent=2
                    ).encode()
                )
            print("측정 결과 저장", path)
        return
    window = rows
    if args.through is not None:
        if not 1 <= args.through <= len(rows):
            parser.error(f"--through must be a committed update (1..{len(rows)})")
        window = rows[: args.through]
    try:
        baseline = None
        if (step := args.baseline_update) is not None:
            if not 1 <= step < len(window) or window[step - 1]["iteration"] != step:
                parser.error(
                    "--baseline-update requires a saved normal update before the comparison window ends"
                )
            baseline = wu_summary(
                window[step - 1 : step], 1, info, log=args.out / "train.log"
            )
            window = window[step:]
        if args.matches_per_update is not None:
            window = [r for r in window if r.get("matches") == args.matches_per_update]
        wu = wu_summary(window, args.last, info, log=args.out / "train.log")
        if baseline:
            wu["baseline"] = compare_update(wu, baseline)
    except ValueError as exc:
        parser.error(str(exc))
    from experiments.mahjong_wu_evaluation import arena_lines, arena_status

    wu["arena"] = arena_status(args.out, info, rows[-1]["iteration"])
    for line in arena_lines(wu["arena"], 4):
        print("아레나", line)
    if not wu["arena"]["results"]:
        print("아레나 결과 기록 없음")
    path = args.report or Path("runs") / (
        "wu-speed-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f") + ".json"
    )
    try:
        path = reserve_report(path)
    except OSError as exc:
        parser.error(f"보고서 저장 경로 확인  {path}  {exc}")
    result = {"wu": wu}
    errors = []

    def save():
        with atomic(path) as output:
            output.write(
                json.dumps(
                    result, ensure_ascii=False, allow_nan=False, indent=2
                ).encode()
            )

    def failure(name, exc):
        reason = (
            f"exit {exc.returncode}"
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        result[name + "_error"] = reason
        errors.append(name)
        print(f"{name} 실패  {reason}", file=sys.stderr, flush=True)

    save()
    print("WU 통계 저장", path, flush=True)
    ref = None
    with TemporaryDirectory() as tmp:
        try:
            if args.jax_result:
                prior = json.loads(args.jax_result.read_text())
                # Raw benchmark JSON stores the package version in "mahjax".
                # A combined report stores the entire measurement under this key.
                if not isinstance(prior, dict):
                    raise ValueError("Expected a MahJax benchmark report")
                ref = (
                    prior["mahjax"] if isinstance(prior.get("mahjax"), dict) else prior
                )
            elif not args.wu_only:
                print(f"MahJax 실행 환경 확인  GPU {args.gpus}장", flush=True)
                ref = upstream(args, Path(tmp))
                ref["node"] = socket.gethostname()
            if ref is not None:
                result["comparison"] = compare(wu, ref)
                result["mahjax"] = ref
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            ref = None
            failure("mahjax", exc)
        save()
        display(wu, ref, result.get("comparison"))
        if args.probe or args.probe_result:
            try:
                if args.probe_result:
                    meta, rows = saved_probe(
                        args.probe_result,
                        info.get("arch", {}),
                        args.gpus,
                        _evidence(info),
                    )
                else:
                    meta = {
                        "node": socket.gethostname(),
                        "arch": info.get("arch", {}),
                        "evidence": _evidence(info),
                        "rows": args.probe_rows,
                        "gpus": args.gpus,
                    }
                    print(
                        f"WU 그래프 대조  GPU {args.gpus}장  장치당 {args.probe_rows}행",
                        flush=True,
                    )
                    if args.probe_latest:
                        meta["checkpoint_step"] = snapshot_for_probe(
                            args.out, Path(tmp)
                        )
                        print(
                            f"WU 검사용 가중치  저장 {meta['checkpoint_step']}회",
                            flush=True,
                        )
                    result["probe_info"] = meta
                    try:
                        rows = probe(args, Path(tmp), info)
                    except (OSError, ValueError, subprocess.CalledProcessError):
                        partial = {}
                        for i in range(args.gpus):
                            entry = Path(tmp) / f"{i}.json"
                            if entry.exists():
                                partial[str(i)] = json.loads(entry.read_text())
                        if partial:
                            result["graph_probe_partial"] = partial
                            print(
                                "GPU별 중간 결과 저장  graph_probe_partial", flush=True
                            )
                        raise
                if len(rows) != args.gpus:
                    raise ValueError("WU graph probe missing worker output")
                result.update(probe_info=meta, graph_probe=rows)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                subprocess.CalledProcessError,
            ) as exc:
                failure("graph_probe", exc)
            save()
            if "graph_probe_error" in result:
                reuse = (args.jax_result or path) if ref is not None else None
                print(
                    "빈 GPU 노드에서 WU 그래프만 다시 측정하려면 아래 명령을 실행하세요.",
                    retry_probe(args, reuse),
                    sep="\n",
                    file=sys.stderr,
                    flush=True,
                )
    if errors:
        raise SystemExit(
            f"미완료 {', '.join(errors)}  성공한 항목은 {path}에 저장했습니다."
        )
    print("측정 결과 저장", path, flush=True)


if __name__ == "__main__":
    main()
