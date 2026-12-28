"""Live WU diagnostics. These files never participate in training or recovery."""

import faulthandler
import os
import re
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from queue import Empty, Full, Queue
from threading import Event, Thread

from experiments.mahjong_wu_profile import (
    host_tail,
    ppo_text,
    preview_summary,
    preview_text,
    tail_text,
)
from experiments.mahjong_wu_review import read
from experiments.run_storage import write_json

STALE_SECONDS = 60


def last_error(out, offset=0):
    """Read a bounded tail, ignoring previous attempts and long JSON metrics."""
    try:
        with (out / "train.log").open("rb") as src:
            end = src.seek(0, os.SEEK_END)
            src.seek(max(offset, end - 131072))
            lines = src.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if re.match(r"^\[\d{4}-\d\d-\d\d .+ UTC\] [0-9a-f]{7,64}$", line):
            break
        if re.match(
            r"^(?:[\w.]+(?:Error|Exception|Exit)|KeyboardInterrupt)(?::|$)|"
            r"^(?:Fatal Python error|CUDA error|terminate called|Killed\b)",
            line,
        ):
            reason = " ".join(line.split())[:240]
            if line.startswith("BlockingIOError:"):
                # Include the actual syscall location for EAGAIN. It can come
                # from process limits, a pipe or an advisory file lock.
                for frame in reversed(lines[max(i - 8, 0) : i]):
                    if frame.startswith(("Traceback ", "[")):
                        break
                    match = re.match(r'\s*File "([^"]+)", line (\d+), in (.+)', frame)
                    if match:
                        name, number, func = match.groups()
                        return f"{reason}  ({os.path.basename(name)}:{number} {func})"
            return reason
    return None


def session_start(info):
    """A resumed attempt can have exactly the same update number as a failed one."""
    if not (sessions := info.get("sessions")):
        return None
    latest = sessions[-1]
    if "start_unix" in latest:
        return latest["start_unix"]
    try:
        start = datetime.strptime(latest["start"], "%Y-%m-%d %H:%M:%S UTC")
        return start.replace(tzinfo=UTC).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def current_report(path, since):
    row = read(path)
    if since is not None and row.get("time", 0) < since:
        return None
    return row


@contextmanager
def monitor_watchdog(log, interval):
    """Diagnose a stuck status loop independently of the learner's reports."""
    stop = Event()
    phase = ("시작", time.monotonic())
    limit = max(STALE_SECONDS, interval * 2)

    def mark(label):
        nonlocal phase
        phase = (label, time.monotonic())

    def check():
        last_warning = None
        while not stop.wait(10):
            label, started = phase
            elapsed = time.monotonic() - started
            if elapsed >= limit and last_warning != started:
                last_warning = started
                stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
                line = f"[{stamp}] 화면 갱신 지연  {label}  {elapsed:.0f}초"
                log.write((line + "\n").encode())
                log.flush()
                faulthandler.dump_traceback(file=log)
                print(line, flush=True)

    thread = Thread(target=check, name="wu-monitor-watchdog", daemon=True)
    thread.start()
    try:
        yield mark
    finally:
        stop.set()
        thread.join(timeout=1)


@contextmanager
def preflight(out, interval, *, verbose=True):
    """Print long-running native operations even before run.json exists."""
    path = out / "preflight.json"
    stop = Event()
    started = time.monotonic()
    stage = ("초기화", started)
    with (out / "preflight.log").open("a") as log:
        print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), file=log)

        def show(*, heartbeat=False):
            name, since = stage
            now = time.monotonic()
            line = f"[학습 전 검사 +{now - started:.0f}s] {name}  단계 경과 {now - since:.0f}s"
            if verbose or heartbeat:
                print(line, flush=True)
            elif "검사 완료" in name or "생략" in name or name == "환경과 장치 확인":
                print(
                    f"[검사 +{now - started:.0f}s] {name.split('  GPU 전체')[0]}",
                    flush=True,
                )
            print(line, file=log, flush=True)

        def mark(name):
            nonlocal stage
            stage = name, time.monotonic()
            show()
            write_json(path, {"phase": name, "time": time.time()})
            # Native calls can hold the GIL. Record the blocked Python frame
            # even if the normal reporting thread cannot run.
            faulthandler.dump_traceback_later(120, file=log)

        def beat():
            while not stop.wait(min(interval, 10)):
                if time.monotonic() - stage[1] >= min(interval, 10) * 0.9:
                    show(heartbeat=True)

        worker = Thread(target=beat, daemon=True)
        worker.start()
        try:
            mark("환경과 장치 확인")
            yield mark
        except BaseException:
            print(f"입력 검사 중단  {stage[0]}  {out / 'preflight.log'}", flush=True)
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()
            stop.set()
            worker.join()
            path.unlink(missing_ok=True)


def probe_status(out, message, *, scratch=None):
    """Keep E2E progress visible before the production run.json/train.log exist."""
    try:
        with (out / "preflight.log").open("a") as log:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), message, file=log
            )
        row = {"phase": message, "time": time.time()}
        if scratch:
            row["scratch"] = scratch.name
        write_json(out / "preflight.json", row)
    except OSError as exc:
        print(f"WU E2E progress write failed for {out}  {exc}", flush=True)


def _publish(path, record):
    try:
        write_json(path, record)
    except FileNotFoundError:
        # A superseded generation can disappear under a late worker.
        pass


@contextmanager
def background_reports():
    """One single-producer mailbox per process. Never retain device tensors.

    A progress file is a latest-value display. Slow storage may coalesce
    updates. The durable recovery manifest and metrics never use this queue.
    """
    mailbox = Queue(maxsize=1)

    def write():
        while (item := mailbox.get()) is not None:
            try:
                _publish(*item)
            except (OSError, TypeError, ValueError) as error:
                print(f"WU progress write failed for {item[0]} ({error})", flush=True)

    def send(path, record):
        try:
            mailbox.put_nowait((path, record))
        except Full:
            try:
                mailbox.get_nowait()
            except Empty:
                pass  # consumed by the writer between operations
            mailbox.put_nowait((path, record))

    writer = Thread(target=write, name="wu-progress", daemon=True)
    writer.start()
    try:
        yield send
    finally:
        mailbox.put(None)
        writer.join()


class Progress:
    """Publish phase transitions immediately, counters at most every five seconds."""

    def __init__(self, path, diagnostics=None, *, publish=None):
        self.publish = publish or _publish
        self.diagnostics = diagnostics
        self.path = path
        self.last = None
        self.since = time.monotonic()

    def __call__(self, phase, **counts):
        now = time.monotonic()
        if phase == self.last and now - self.since < 5:
            return
        self.last = phase
        self.since = now
        if self.diagnostics:
            counts.update(self.diagnostics())
        self.publish(self.path, {"phase": phase, "time": time.time(), **counts})


STAGES = {
    "requests": "계산 요청",
    "kernel": "피처 커널·전송",
    "restore": "복원",
    "encode": "토큰화",
    "preview": "후속 타패 추론",
    "inputs": "텐서 준비",
    "inference": "본 추론·샘플링",
    "labels": "라벨·후보",
    "environment": "환경",
    "wall": "패산·배패",
    "schedule": "탁 배정",
    "credit": "보상·GRP",
    "fork": "PRISM 복제",
    "events": "관측·결과 구성",
    "report_unpack": "전이 보고 해제",
    "front": "관측 선행 준비",
    "read_schedule": "탁 배정 결과 처리",
    "prepare_groups": "추론 요청 준비",
    "submit": "본 대국 행동 제출",
    "prism_wave": "분기 묶음 관리",
    "joint": "공통 추론 요청",
    "prism_pool": "분기 통합",
    "prism_step": "분기 행동·롤인",
    "review_mirror": "검토 상태 복사",
    "public_move": "공개 행동 기록",
    "legal_choices": "행동 목록 구성",
    "round_summary": "정산 내역 구성",
    "turn": "탁 전이·전송",
    "other": "정산·기타",
}


def timing(row):
    n = row["batches"]
    elapsed = row["seconds"]
    if not n or elapsed <= 0:
        return ""
    parts = sorted(row["wall"].items(), key=lambda x: -x[1])
    wall = "  ".join(
        f"{STAGES.get(key, key)} {seconds * 1000 / n:.1f}ms({seconds / elapsed:.0%})"
        for key, seconds in parts
    )
    text = (
        f"{row['steps'] / elapsed:,.1f}스텝/s  {n:,}배치  배치 평균 {elapsed * 1000 / n:,.1f}ms  "
        f"p50 {row['p50_ms']:,.1f}ms  p95 {row['p95_ms']:,.1f}ms"
        f"\n    배치당  {wall}"
    )
    if tail := host_tail([row]):
        text += "\n    " + tail_text(tail, STAGES)
    native = row.get("native", {})
    if "schedule_wait_ns" in native:
        text += (
            f"\n    탁 배정 보고 대기 {native['schedule_wait_ns'] / n / 1e6:.3f}ms/배치"
        )
    if native.get("auto_deals"):
        text += (
            f"  자동 배패 {native['auto_deals']:,}국"
            f"  보고 대기 {native.get('deal_report_wait_ns', 0) / n / 1e6:.3f}ms/배치"
        )
    if native.get("prism_schedule_wait_ns"):
        text += f"  PRISM 배정 보고 대기 합계 {native['prism_schedule_wait_ns'] / 1e6:.2f}ms"
    if native.get("prism_live_steps"):
        text += f"\n    대국 진행 중 PRISM {native['prism_live_steps']:,}스텝"
    if native.get("prism_report_wait_ns"):
        text += (
            f"  PRISM 전이 보고 대기 합계 {native['prism_report_wait_ns'] / 1e6:.1f}ms"
        )
    if views := native.get("views"):
        text += (
            f"\n    자체 커널  타패 입력·응답 {native.get('assembled', 0):,}/{views:,}건(후속 포함)"
            f"  응답 {native.get('replies', 0):,}건  정밀 계산 {native.get('priced', 0):,}건"
            f"  패산 {native.get('deals', 0):,}건  분기 패산 {native.get('paired_walls', 0):,}건  반복 분기 복제 {native.get('fork_rows', 0):,}건"
            f"  상주 탁 {native.get('table_steps', 0):,}건"
            f"  GPU 직접 입력 {native.get('direct', 0):,}건  타패 전이 {native.get('turns', 0):,}건"
        )
        if native.get("resident_views"):
            text += (
                f"\n    탁에서 직접 생성  관측 {native['resident_views']:,}건  손패 계산 {native['resident_forms']:,}건"
                f"  정답 검사 대상 {native.get('label_rows', 0):,}건  PRISM 검사 {native.get('prism_rows', 0):,}건"
                f"  GPU 행동 직접 전달 {native.get('sampled_steps', 0):,}건  기존 경로 재시도 {native.get('resident_retry', 0):,}건"
                f"  인덱스 ↑{native.get('layout_upload', 0) / n / 1024:.1f} KiB/배치"
                f"  정답 ↓{native.get('label_download', 0) / n / 1024:.1f} KiB/배치"
            )
        if native.get("reservoir_rows"):
            text += f"  일반 PRISM 선별 {native['reservoir_rows']:,}건"
        if native.get("special_rows"):
            text += f"  특수 PRISM {native['special_rows']:,}행  최종 선별 {native.get('special_matches', 0):,}반장"
        if native.get("planned_lanes"):
            text += (
                f"\n    관측 작업 {native['planned_lanes']:,}탁  후속 {native.get('planned_previews', 0):,}건"
                f"  배정 시 크기 계산 {native.get('scheduled_layouts', 0):,}탁  선행 입력 {native.get('ahead_inputs', 0):,}탁"
                f"  장치 내 후속 연결 {native.get('linked_previews', 0):,}건(정밀 {native.get('linked_priced', 0):,})"
                f"  채점 {native.get('planned_prices', 0):,}건"
                f"  크기 확인 대기 {native.get('layout_size_wait_ns', 0) / 1e6 / n:.2f}ms/배치"
                f"  연결 정보 ↓{native.get('layout_handle_download', 0) / 1024 / n:.1f} KiB/배치"
            )
        if native.get("async_review_tasks"):
            text += (
                f"\n    비동기 정답·PRISM  {native['async_review_tasks']:,}묶음"
                f"  배치당 처리 {native['async_review_ns'] / n / 1e6:.2f}ms"
                f"  수집기 대기 {native['async_wait_ns'] / n / 1e6:.2f}ms"
                f"({native['async_wait_ns'] / 1e9 / elapsed:.1%})"
            )
        if "report_wait_ns" in native:
            text += f"  탁 결과 대기 {native['report_wait_ns'] / n / 1e6:.2f}ms/배치"
        if native.get("table_download"):
            text += (
                f"  탁 전송/배치 ↑{native['table_upload'] / n / 1024:.1f} KiB"
                f" ↓{native['table_download'] / n / 1024:.1f} KiB"
            )
        text += (
            f"  쯔모 {native.get('draws', 0):,}건  부로·깡 {native.get('melds', 0):,}건"
            f"  화료 지급 {native.get('payments', 0):,}건  유국 계산 {native.get('draw_prices', 0):,}건"
            f"\n    정밀 채점 등 추가 처리 {native.get('partial', 0):,}건"
            f"  기존 입력 조립 {views - native.get('assembled', 0) - native.get('partial', 0):,}건"
        )
        if "archive_bytes" in native:
            text += (
                f"  배치당 GPU→CPU 보관 {native['archive_bytes'] / n / 2**20:.2f} MiB"
                f"  피처 복원 {native.get('reduction_bytes', 0) / n / 2**20:.2f} MiB"
            )
    if total := native.get("device_inputs"):
        text += (
            f"\n    장치 입력 조립 {total:,}건"
            f"  배정표 동시 처리 {native.get('scheduled_input_rows', 0):,}건"
            f"  선행 추론 {native.get('ahead_forward_rows', 0):,}건"
            f"  크기 별도 대기 {native.get('input_shape_wait_ns', 0) / 1e6 / n:.2f}ms/배치"
            f"  크기 재계산 {native.get('capacity_reissues', 0):,}탁"
            f"  기존 입력 복원 {native.get('archive_bytes', 0) / 2**20:.2f} MiB"
        )
        if batches := native.get("device_input_batches"):
            rows = native.get("preview_rows", 0)
            label = (
                "후속 Actor"
                if not native.get("rolling_preview_rows")
                else "별도 후속 Actor"
            )
            text += (
                f"\n    {label} {native['preview_batches']:,}/{batches:,}배치"
                f"  추가 {rows:,}행 (본 추론 대비 {rows / total:.1%})"
                f"  치·퐁 {native.get('preview_meld_rows', 0):,}행  리치·다마 {native.get('preview_declarations', 0):,}행"
            )
            if "preview" in row:
                text += "\n    " + preview_text(preview_summary([row]))
    gaps = [
        f"{k[4:]} {v * 1000 / n:.3f}ms"
        for k, v in row["towers"].items()
        if k.startswith("gap_")
    ]
    if gaps:
        text += "\n    주 스트림 대기/배치  " + "  ".join(gaps)
    if "feature_upload" in row["towers"]:
        parts = "  ".join(
            f"{label} {elapsed * 1000 / n:.1f}ms"
            for key, label in (
                ("resident_jobs", "관측 작업 구성"),
                ("resident_projection", "탁→관측·손패"),
                ("resident_labels", "학습 정답"),
                ("resident_step", "샘플→탁 전이"),
                ("resident_review", "PRISM 후보"),
                ("feature_upload", "입력 전송"),
                ("shape_kernel", "샨텐·쯔모"),
                ("token_kernel", "토큰 집계"),
                ("wu_assembly", "WU 입력 조립"),
                ("feature_download", "결과 전송"),
            )
            if (elapsed := row["towers"].get(key)) is not None
        )
        text += f"\n    CUDA 피처 내역(배치당)  {parts}"
    if row["towers"]:
        towers = "  ".join(
            f"{name} {row['towers'][key] * 1000 / n:.1f}ms"
            for key, name in (
                ("observer", "예측"),
                ("actor", "Actor"),
                ("critic", "Critic"),
            )
            if key in row["towers"]
        )
        if towers:
            text += f"\n    추론 내역(배치당)  {towers}"
        if "preview_forward" in row["towers"]:
            preview = row["towers"]["preview_forward"]
            total = sum(
                row["towers"].get(k, 0) for k in ("observer", "actor", "critic")
            )
            text += f"  (위 추론 중 후속 {preview * 1000 / n:.1f}ms, 본 추론 {max(0, total - preview) * 1000 / n:.1f}ms)"
    return text


def describe(row):
    elapsed = max(0, time.time() - row["time"])
    detail = row["phase"]
    if "tables" in row:
        detail += f"  완료 {row['done']:,}/{row['tables']:,}{row['unit']}  정산 {row['rounds']:,}국  {row['steps']:,}스텝"
    if "total" in row:
        label = (
            "비교 지점 " if row["phase"] in ("PRISM 정산", "PRISM 후보 평가") else ""
        )
        detail += f"  {label}{row['current']:,}/{row['total']:,} ({100 * row['current'] / max(1, row['total']):.1f}%)"
    if mix := row.get("prism_data"):
        n, roots, extra = mix["original"], mix["roots"], mix["rollin"]
        total = max(1, n + extra)
        detail += (
            f"  이번 갱신 원본 {n:,}행 중 비교 {roots:,}행"
            f"  롤인 +{extra:,}행 ({extra / total:.2%})  비교 포함 {(roots + extra) / total:.2%}"
        )
    if "prism_rollouts" in row:
        walls = "미래 패산 재배열" if row["prism_shuffle"] else "원 패산 유지"
        arms = row.get("prism_actions", 0)
        description = (
            f"총 {arms:,}행동" if arms and arms != 2 * row.get("total", 0) else "2행동"
        )
        detail += f"  실행 {row['prism_rollouts']:,}분기 ({description} × {row['prism_repeats']}회, {walls})"
    detail += f"  최근 보고 {elapsed:.0f}초 전"
    if "cuda_mib" in row:
        used, reserved = row["cuda_mib"]
        detail += f"  PyTorch 할당 {used:,} / 예약 {reserved:,} MiB"
    if elapsed >= STALE_SECONDS:
        detail += "  보고 지연"
    if stats := row.get("ppo"):
        if elapsed < STALE_SECONDS and (speed := stats["rows_per_second"]) > 0:
            detail += (
                f"  PPO 잔여 약 {(row['total'] - row['current']) / speed / 60:.1f}분"
            )
        detail += "\n    " + ppo_text(stats)
    if "latency" in row and (line := timing(row["latency"])):
        detail += "\n    " + line
    return detail


def records(out, step, *, samples=None, since=None):
    root = out / "rollouts"
    try:
        active = read(root / "active.json")
    except FileNotFoundError:
        try:
            row = current_report(out / "learner-progress.json", since)
        except FileNotFoundError:
            return []
        if not row or row["update"] != step + 1:
            return []
        if samples is not None:
            samples.append(row)
        return [(None, row)]
    job = root / active["job"]
    rows = []
    for i in range(active["count"]):
        try:
            if (job / f"{i}.ok").exists():
                continue
            token = read(job / f"{i}.lease")["token"]
            row = current_report(job / f"{token}.progress", since)
            if not row:
                continue
            if samples is not None:
                # Keep progress for interrupted jobs. Full latency counters for
                # finished jobs are retained in metrics.jsonl.
                point = {k: v for k, v in row.items() if k != "latency"}
                point["shard"] = i
                if stats := row.get("latency"):
                    point["timing"] = {
                        k: stats[k]
                        for k in (
                            "batches",
                            "p50_ms",
                            "p95_ms",
                            "seconds",
                            "steps",
                            "wall",
                            "peak_mib",
                            "reserved_mib",
                        )
                        if k in stats
                    }
                    native = stats.get("native", {})
                    point["timing"]["routing"] = {
                        k: native[k]
                        for k in (
                            "live_slots",
                            "slot_budget",
                            "schedule_wait_ns",
                            "prism_schedule_wait_ns",
                        )
                        if k in native
                    }
                    point["timing"]["schedule_gap_seconds"] = sum(
                        stats.get("towers", {}).get(key, 0)
                        for key in ("gap_schedule", "gap_prism_schedule")
                    )
                    if preview := preview_summary([stats]):
                        point["timing"]["preview"] = preview
                samples.append(point)
            rows.append((i, row))
        except FileNotFoundError:
            continue
    return rows


def details(out, step, *, samples=None):
    return [
        (f"수집 {i + 1}  " if i is not None else "") + describe(row)
        for i, row in records(out, step, samples=samples)
    ]
