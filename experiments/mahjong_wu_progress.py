"""Live WU diagnostics. These files never participate in training or recovery."""

import faulthandler
import time
from contextlib import contextmanager
from threading import Event, Thread

from experiments.mahjong_wu_review import read
from experiments.run_storage import write_json


@contextmanager
def preflight(out, interval):
    """Print long-running native operations even before run.json exists."""
    path = out / "preflight.json"
    stop = Event()
    started = time.monotonic()
    stage = ("초기화", started)
    with (out / "preflight.log").open("a") as log:
        print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), file=log)

        def show():
            name, since = stage
            now = time.monotonic()
            line = f"[학습 전 검사 +{now - started:.0f}s] {name}  단계 경과 {now - since:.0f}s"
            print(line, flush=True)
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
                    show()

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


class Progress:
    """Publish phase transitions immediately, counters at most every five seconds."""

    def __init__(self, path):
        self.path = path
        self.last = None
        self.since = time.monotonic()

    def __call__(self, phase, **counts):
        now = time.monotonic()
        if phase == self.last and now - self.since < 5:
            return
        self.last = phase
        self.since = now
        try:
            write_json(self.path, {"phase": phase, "time": time.time(), **counts})
        except FileNotFoundError:
            # A superseded generation can disappear under a late worker.
            pass


def describe(row):
    elapsed = max(0, time.time() - row["time"])
    detail = row["phase"]
    if "tables" in row:
        detail += f"  완료 {row['done']:,}/{row['tables']:,}{row['unit']}  정산 {row['rounds']:,}국  {row['steps']:,}스텝"
    if "total" in row:
        detail += f"  {row['current']:,}/{row['total']:,} ({100 * row['current'] / max(1, row['total']):.1f}%)"
    return f"{detail}  최근 보고 {elapsed:.0f}초 전"


def details(out, step):
    root = out / "rollouts"
    try:
        active = read(root / "active.json")
    except FileNotFoundError:
        try:
            row = read(out / "learner-progress.json")
        except FileNotFoundError:
            return []
        return [describe(row)] if row["update"] == step + 1 else []
    job = root / active["job"]
    lines = []
    for i in range(active["count"]):
        try:
            if (job / f"{i}.ok").exists():
                continue
            token = read(job / f"{i}.lease")["token"]
            row = read(job / f"{token}.progress")
            lines.append(f"수집 {i + 1}  {describe(row)}")
        except FileNotFoundError:
            continue
    return lines
