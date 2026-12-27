"""Read-only sampling for an already-running WU job, including older workers."""

import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.mahjong_wu_progress import current_report, session_start
from experiments.mahjong_wu_review import read


def probe_folder(out):
    """Locate the disposable fleet. Older E2E markers did not name the folder."""
    if out.name.startswith(".wu-e2e-") and (out / "probe.log").is_file():
        return out
    try:
        marker = read(out / "preflight.json")
    except FileNotFoundError:
        return None
    if not marker.get("phase", "").startswith("WU E2E"):
        return None
    if name := marker.get("scratch"):
        if Path(name).name == name and name.startswith(".wu-e2e-"):
            return out / name
        return None
    # Don't guess between a crashed worker's directory and a live probe.
    candidates = list(out.glob(".wu-e2e-*/probe.log"))
    if len(candidates) == 1:
        return candidates[0].parent
    return None


def _started(out):
    try:
        return session_start(read(out / "run.json"))
    except FileNotFoundError:
        return None  # E2E scratch folder


def learner(out):
    try:
        return current_report(out / "learner-progress.json", _started(out)) or {}
    except FileNotFoundError:
        return {}


def probe_snapshot(out):
    """A heartbeat is not progress. Compare actual work, ignoring timestamps."""
    stage = learner(out)
    live = collectors(out)
    update = stage.get("update", 0)
    phase = stage.get("phase", "수집기 준비")
    key = [update, phase, stage.get("current")]
    if live:
        lines = []
        for i, (token, row) in live.items():
            steps = row.get("steps", 0)
            key.append((i, token, row["phase"], steps, row.get("current")))
            age = max(0, time.time() - row["time"])
            lines.append(
                f"수집 {i + 1} {row['phase']} {row.get('rounds', 0)}국 {steps:,}스텝  최근 보고 {age:.0f}초 전"
            )
        phase = "  ".join(lines)
    elif "time" in stage:
        if "total" in stage:
            phase += f" {stage['current']:,}/{stage['total']:,}"
        phase += f"  최근 보고 {max(0, time.time() - stage['time']):.0f}초 전"
    return key, f"{update}/2  {phase}"


def collectors(out):
    root = out / "rollouts"
    rows = {}
    try:
        meta = read(root / "active.json")
    except FileNotFoundError:
        return rows
    job = root / meta["job"]
    since = _started(out)
    for i in range(meta["count"]):
        try:
            token = read(job / f"{i}.lease")["token"]
            if not (job / f"{i}.ok").exists() and (
                row := current_report(job / f"{token}.progress", since)
            ):
                rows[i] = token, row
        except FileNotFoundError:
            continue
    return rows


def cpu_times(out):
    """Local Linux collectors only. A process can own any active shard."""
    times = {}
    if not Path("/proc/self/stat").exists():
        return times
    ticks = os.sysconf("SC_CLK_TCK")
    out = out.resolve()
    for task in Path("/proc").glob("[0-9]*"):
        try:
            cmd = os.fsdecode((task / "cmdline").read_bytes()).split("\0")
            if "experiments.mahjong_fleet" not in cmd or "collect" not in cmd:
                continue
            folder = Path(cmd[cmd.index("--out") + 1])
            if ((task / "cwd").resolve() / folder).resolve() != out:
                continue
            stat = (task / "stat").read_text().rsplit(")", 1)[1].split()
            times[task.name, stat[19]] = (int(stat[11]) + int(stat[12])) / ticks
        except (OSError, IndexError, ValueError):
            continue
    return times


def gpu_sample():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=3,
            check=True,
        )
        return [tuple(map(int, line.split(","))) for line in result.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def compare(first, last):
    rates = []
    for i, (token, row) in last.items():
        if i not in first or first[i][0] != token:
            continue
        prev = first[i][1]
        dt = row["time"] - prev["time"]
        if row["phase"] != prev["phase"] or "steps" not in row or dt <= 0:
            continue
        steps = row["steps"] - prev["steps"]
        if steps <= 0:
            continue
        rates.append(steps / dt)
        text = f"수집 {i + 1}  {row['phase']}  {steps:,}스텝 / {dt:.1f}초  {steps / dt:,.1f}스텝/s"
        # A full tick advances each active table once. PRISM has separate
        # branches, and completions change the number of active tables.
        if row["phase"] in ("자기대국", "연습") and row["done"] == prev["done"]:
            lanes = row["tables"] - row["done"]
            if lanes > 0 and steps % lanes == 0:
                text += f"  {lanes:,}탁  배치당 {dt * 1000 * lanes / steps:,.1f}ms"
        print(text)
    if rates:
        print(f"측정한 수집기 {len(rates)}개 합계 약 {sum(rates):,.1f}스텝/s")
    else:
        print(
            "동일한 수집 단계의 스텝 증가를 확인하지 못했습니다. 현재 단계와 최근 보고 시각을 확인하세요."
        )


def sample(out, seconds):
    probe = probe_folder(out)
    if probe:
        out = probe
        before, message = probe_snapshot(out)
        print(f"WU E2E 측정 시작  {message}  {out}")
    print(
        f"{seconds}초 동안 작업 진행과 이 노드의 CPU·GPU 사용률을 측정합니다.",
        flush=True,
    )
    first = collectors(out)
    start_stage = learner(out)
    cpu = cpu_times(out)
    started = time.monotonic()
    gpus = defaultdict(list)
    while time.monotonic() - started < seconds:
        for index, util, mib in gpu_sample():
            gpus[index].append((util, mib))
        time.sleep(min(1, max(0, started + seconds - time.monotonic())))
    end = cpu_times(out)
    elapsed = time.monotonic() - started
    last = collectors(out)
    if probe:
        after, message = probe_snapshot(out)
        if not out.exists():
            print("측정 중 E2E 임시 폴더가 정리되었습니다. 본 학습 상태를 확인하세요.")
        else:
            print(f"WU E2E 측정 종료  {message}")
            if before == after:
                print(
                    f"측정한 {seconds}초 동안 단계와 처리 건수 변화 없음  {out / 'probe.log'}"
                )
            elif first and last:
                compare(first, last)
    elif not first and not last and (stage := learner(out)):
        if (stage.get("update"), stage["phase"]) != (
            start_stage.get("update"),
            start_stage.get("phase"),
        ):
            print(f"학습 단계 변경  {stage['phase']}")
        elif (rows := stage.get("current", 0) - start_stage.get("current", 0)) > 0:
            print(f"학습기  {stage['phase']}  +{rows:,}행")
        else:
            age = max(0, time.time() - stage["time"])
            print(
                f"학습기  {stage['phase']}  측정 중 처리량 변화 미확인  최근 보고 {age:.0f}초 전"
            )
    else:
        compare(first, last)
    for key, t in end.items():
        if key in cpu:
            print(
                f"수집 PID {key[0]}  CPU {(t - cpu[key]) / elapsed:.0%} (논리 코어 1개 기준)"
            )
    for index, values in gpus.items():
        util, mem = zip(*values)
        print(
            f"GPU{index}  사용률 평균 {mean(util):.1f}%  최대 {max(util)}%  "
            f"메모리 {mem[0]:,} → {mem[-1]:,} MiB  표본 {len(util)}개"
        )
    if last and not any("latency" in row for _, row in last.values()):
        print(
            "현재 수집기에 단계별 시간 기록이 없습니다. 세부 계측은 업데이트된 수집기로 시작할 때 적용됩니다."
        )
