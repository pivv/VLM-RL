"""Synchronous rollout batches over a private, shared POSIX directory.

All hosts must support coherent advisory locks, atomic rename and fsync.
Only the learner publishes a batch. An expired worker cannot overwrite the
replacement's result, including when a suspended process wakes up later.
"""

import fcntl
import json
import os
import shutil
import socket
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from experiments.run_storage import atomic, digest, write_json


class LockBusy(BlockingIOError):
    """A conflicting flock, distinct from EAGAIN on a pipe or fork."""


RUN_LOCKS = (
    "train-arena.lock",
    "wu.lock",
    "learner.lock",
    "arena-progress.lock",
    "compare.lock",
    "retry.lock",
)


def lock_owner(path):
    """Best effort for shared volumes and older processes with empty files."""
    with suppress(OSError, ValueError, KeyError, TypeError):
        info = json.loads(path.read_bytes())
        return f"{info['host']} PID {int(info['pid'])}  {info['since']}"
    with suppress(OSError, ValueError):
        st = path.stat()
        key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        for line in Path("/proc/locks").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 6 and fields[1] == "FLOCK" and fields[5] == key:
                return f"{socket.gethostname()} PID {int(fields[4])}"
    return "소유자 미확인 · 다른 노드에서도 실행 여부 확인"


def lock_state(path):
    """Probe a lock without creating a file or modifying the owner record."""
    try:
        with path.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return "사용 중  " + lock_owner(path)
    except FileNotFoundError:
        return "없음"
    return "비어 있음"


@contextmanager
def lock(path, *, wait=True):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            owner = lock_owner(path) if path.name in RUN_LOCKS else ""
            raise LockBusy(exc.errno, f"잠금 사용 중  {owner}", str(path)) from None
        # Only the long-lived run locks carry diagnostics. Never add writes
        # to the per-shard lock or use the metadata to decide exclusivity.
        if path.name not in RUN_LOCKS:
            yield
            return
        with suppress(OSError):
            f.truncate(0)
            json.dump(
                {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "since": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                },
                f,
            )
            f.flush()
        try:
            yield
        finally:
            with suppress(OSError):
                f.truncate(0)


class Pool:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.active = self.root / "active.json"

    def current(self):
        try:
            return json.loads(self.active.read_bytes())
        except FileNotFoundError:
            return None

    def publish(self, write_plan, count, ttl):
        if count <= 0 or ttl <= 0:
            raise ValueError("positive shard count and lease duration required")
        job = self.root / uuid4().hex
        job.mkdir(mode=0o700)
        with atomic(job / "plan") as f:
            write_plan(f)
        meta = {
            "job": job.name,
            "count": count,
            "ttl": ttl,
            "sha256": digest(job / "plan"),
        }
        meta["published_ns"] = time.monotonic_ns()
        write_json(self.active, meta)
        return meta

    def close(self, meta):
        if self.current() == meta:
            self.active.unlink()
        # A late worker only writes to its own generation. Never delete a
        # directory named by an arbitrary message from a remote process.
        if len(meta["job"]) == 32 and all(c in "0123456789abcdef" for c in meta["job"]):
            shutil.rmtree(self.root / meta["job"], ignore_errors=True)

    def claim(self, meta, *, now=None, assigned=None):
        folder = self.root / meta["job"]
        with lock(folder / "lock"):
            if self.current() != meta:
                return None
            now = time.time() if now is None else now
            for i in range(meta["count"]) if assigned is None else (assigned,):
                if (folder / f"{i}.ok").is_file():
                    continue
                lease = folder / f"{i}.lease"
                if lease.exists() and now < json.loads(lease.read_bytes())["until"]:
                    continue
                token = uuid4().hex
                write_json(lease, {"token": token, "until": now + meta["ttl"]})
                return Ticket(self, meta, i, token)
        return None

    def wait(self, meta, timeout, poll=None, *, ready=None, signals=None):
        job = self.root / meta["job"]
        start = time.monotonic()
        seen = set()
        while True:
            if poll:
                poll()
            if self.current() != meta:
                raise RuntimeError("rollout generation changed")
            if (job / "failed").exists():
                raise RuntimeError((job / "failed").read_text())
            results = [job / f"{i}.ok" for i in range(meta["count"])]
            for index, path in enumerate(results):
                if index not in seen and path.exists():
                    if ready:
                        ready(index, path)
                    seen.add(index)
            if len(seen) == len(results):
                return results
            if time.monotonic() - start > timeout:
                missing = [p.stem for p in results if not p.exists()]
                raise TimeoutError(f"rollout timed out for shards {missing}")
            if signals:
                # Local banks are sent after their shard is published. Wake
                # on IPC without consuming the bank or losing lease checks.
                from multiprocessing.connection import wait

                wait([signals[i] for i in range(meta["count"]) if i not in seen], 0.2)
            else:
                time.sleep(0.2)


class Ticket:
    def __init__(self, pool, meta, index, token):
        self.pool, self.meta, self.index, self.token = pool, meta, index, token
        self.folder = pool.root / meta["job"]
        self.lease = self.folder / f"{index}.lease"

    def owns(self):
        return (
            self.pool.current() == self.meta
            and self.lease.exists()
            and json.loads(self.lease.read_bytes())["token"] == self.token
        )

    def renew(self):
        with lock(self.folder / "lock"):
            if not self.owns():
                return False
            write_json(
                self.lease,
                {"token": self.token, "until": time.time() + self.meta["ttl"]},
            )
            return True

    @contextmanager
    def heartbeat(self):
        stop = Event()

        def beat():
            while not stop.wait(self.meta["ttl"] / 3):
                try:
                    if not self.renew():
                        return
                except FileNotFoundError:
                    return

        thread = Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def finish(self, write_result):
        path = self.folder / self.token
        with atomic(path) as f:
            write_result(f)
        with lock(self.folder / "lock"):
            if not self.owns():
                path.unlink(missing_ok=True)
                return False
            os.replace(path, self.folder / f"{self.index}.ok")
            self.lease.unlink()
            return True

    def error(self, message):
        with lock(self.folder / "lock"):
            if self.owns():
                # A deterministic rule/feature mismatch should stop the update.
                with atomic(self.folder / "failed") as f:
                    f.write(message.encode())
