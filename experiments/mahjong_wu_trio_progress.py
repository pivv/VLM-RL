"""Read live trio arena output without waiting for a scheduler poll or a GPU."""

import os
import re
import time
from pathlib import Path

from experiments.mahjong_wu_display import duration
from experiments.mahjong_wu_progress import STALE_SECONDS

INTERVAL = 5
ATTEMPT = "trio 대결 시작"
TICK = re.compile(r"완료 (\d+)/(\d+)반장 +(진행 \d+탁 +정산 [\d,]+국.*)")
VERIFIED = re.compile(r"^\[.*?\] .*? (\d+)/(\d+)반장$")


def tail(path):
    """Read complete lines only. A retry appends to the same file."""
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        offset = max(0, stat.st_size - 32768)
        stream.seek(offset)
        lines = stream.read(32768).decode(errors="replace").split("\n")[:-1]
        if offset:
            lines = lines[1:]
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith((ATTEMPT, "대결 ")):
            lines = lines[i:]
            break
    return lines, max(0, time.time() - stat.st_mtime)


def progress(lines, total):
    """Full-game lines include replayed tables. Batch ticks only cover new games."""
    done = 0
    status = "시작 준비"
    for line in lines:
        if match := TICK.search(line):
            count, pending = map(int, match.group(1, 2))
            total = total or pending
            if 0 <= count <= pending <= total:
                done = total - pending + count
                status = match[3]
        elif match := VERIFIED.search(line):
            count, games = map(int, match.groups())
            total = total or games
            if 0 <= count <= games == total:
                done = count
                if "탁" not in status:
                    status = "패보 검증"
        elif match := re.search(r"총 ([\d,]+)반장", line):
            total = total or int(match[1].replace(",", ""))
            status = "모델·대국 준비"
        elif "CUDA 커널 컴파일" in line:
            status = (
                "CUDA 준비" if "완료" in line or "재사용" in line else "CUDA 컴파일 중"
            )
        elif "OutOfMemoryError" in line or "CUDA out of memory" in line:
            status = "CUDA 메모리 부족"
        elif re.match(r"^[\w.]+Error:", line) and status != "CUDA 메모리 부족":
            status = line[:100]
    if done == total and total:
        status = "정산 검증 완료"
    return done, total, status


def jobs(summary):
    if "live_duels" in summary:
        return summary["live_duels"]
    # Existing schedulers already record the active log paths, including the
    # different initial and supplemental directory layouts.
    workers = summary.get("workers", [])
    match = re.search(r"(\d+)쌍", workers[0]) if workers else None
    total = int(match[1]) * 2 if match else 0
    result = {}
    for log in summary.get("logs", []):
        path = Path(log)
        if path.name != "duel.log":
            continue
        name = (
            path.parent.name if "-vs-" in path.parent.name else path.parent.parent.name
        )
        result[name] = {"log": log, "total": total, "state": "진행"}
    return result


def counts(done, total):
    if not total:
        return "완료 대기"
    return f"완료 {done:,}/{total:,}반장 ({done / total:.1%})"


def show(summary, *, stamp=False):
    duels = jobs(summary)
    if not duels:
        return
    rows = []
    finished = games = 0
    for name, job in duels.items():
        path = Path(job["log"])
        total = job["total"]
        state = job["state"]
        done = 0
        if state == "완료":
            done = total
        elif state != "대기":
            try:
                lines, age = tail(path)
                done, total, status = progress(lines, total)
                if state == "재시도 대기":
                    status = f"{state}  {status}  {path}"
                elif age >= STALE_SECONDS:
                    status += f"  로그 갱신 없음 {duration(age)}  {path}"
                else:
                    status += f"  로그 {duration(age)} 전"
                state = status
            except FileNotFoundError:
                state = "로그 대기"
            except OSError as exc:
                state = f"로그 확인 실패  {exc}"
        rows.append(f"  {name:<16} {counts(done, total)}  {state}")
        finished += done
        games += total
    label = "이번 바퀴" if len(duels) == 3 else "진행 조합"
    prefix = time.strftime("%H:%M:%S  ") if stamp else ""
    print(f"{prefix}{label}  {counts(finished, games)}", *rows, sep="\n", flush=True)
