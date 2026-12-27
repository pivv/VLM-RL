"""Bounded ordered consumer for WU training labels and PRISM selection.

The collector owns CUDA and the live table banks. The worker sees immutable
views, host metadata and opaque handles to states from before each action.
It never samples an action or runs a model.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import numpy as np

from . import latency


def stage_report(result):
    """Overlap a D2H report with work on disjoint resident lanes."""
    import torch

    from .wu_discard import _copy_stream

    stream = _copy_stream(result.device)
    stream.wait_stream(torch.cuda.current_stream(result.device))
    with torch.cuda.stream(stream):
        host = torch.empty_like(result, device="cpu", pin_memory=True)
        host.copy_(result, non_blocking=True)
        result.record_stream(stream)
        return stream.record_event(), host


def wait_report(ready, key):
    start = perf_counter_ns()
    with latency.stream_gap(key.removesuffix("_wait_ns")):
        ready.synchronize()
    timer = latency.current()
    if timer and timer.phase:
        timer.native[key] += perf_counter_ns() - start


class Snapshot:
    """Shared by all forks of this decision. Return a slot on last release."""

    __slots__ = ("free", "index", "page")

    def __init__(self, page, index, free):
        self.page, self.index, self.free = page, index, free

    def __del__(self):
        # deque.append/popleft are thread safe. Only the collector consumes.
        self.free.append(self.index)

    def read(self):
        return self.page[self.index]


class Snapshots:
    """Device pages for the live reservoirs, independent of match duration."""

    def __init__(self, pool, lanes):
        self.pool = pool
        self.size = max(32, 4 * lanes)
        self.pages = []

    def capture(self, tables, specs=None):
        """Copy *before* the source bank can be reused. One gather per page."""
        pool = self.pool
        if any(t.pool is not pool for t in tables):
            raise ValueError("PRISM snapshot uses a different table pool")
        n = len(tables)
        if pool.cuda:
            import torch
        if specs is not None:
            source = specs[:, 0]
        else:
            source = np.fromiter((t.slot for t in tables), np.int64, n)
            if pool.cuda:
                source = torch.from_numpy(source).to(
                    pool.states.device, non_blocking=True
                )
        # Prefer one dense transfer over launching kernels for every
        # partially occupied page of old, rarely replaced candidates.
        self.pages.sort(key=lambda item: -len(item[1]))
        held = []
        i = 0
        while len(held) < n:
            if i == len(self.pages):
                shape = (self.size, pool.states.shape[1])
                page = (
                    pool.states.new_empty(shape)
                    if pool.cuda
                    else np.empty(shape, pool.states.dtype)
                )
                self.pages.append((page, deque(range(self.size))))
            page, free = self.pages[i]
            i += 1
            start = len(held)
            take = min(len(free), n - start)
            if not take:
                continue
            dest = np.fromiter((free.popleft() for _ in range(take)), np.int64, take)
            idx = source[start : start + take]
            if pool.cuda:
                slots = torch.from_numpy(dest).to(page.device, non_blocking=True)
                page.index_copy_(0, slots, pool.states.index_select(0, idx.long()))
            else:
                page[dest] = pool.states[idx]
            held.extend(Snapshot(page, j, free) for j in dest.tolist())
        return held


class Sidecar:
    """Move private training columns off the action/report synchronization."""

    def __init__(self, review, targets):
        import torch

        from .wu_discard import _copy_stream

        self.targets = targets
        labels = targets.device if targets is not None else None
        device = (review if review is not None else labels).device
        stream = _copy_stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))

        def stage(tensor):
            if tensor is None:
                return None
            host = torch.empty_like(tensor, device="cpu", pin_memory=True)
            host.copy_(tensor, non_blocking=True)
            tensor.record_stream(stream)
            return host

        with torch.cuda.stream(stream):
            self.review = stage(review)
            self.labels = stage(labels)
            self.ready = stream.record_event()
        if targets is not None:
            targets.device = None

    def receive(self):
        # This is the only wait for these columns. The next inference can run.
        self.ready.synchronize()
        if self.labels is not None:
            self.targets.host = self.labels.numpy()
        return self.review.numpy() if self.review is not None else None


def _timed(fn, args):
    start = perf_counter_ns()
    fn(*args)
    return perf_counter_ns() - start


class Reviews:
    """One FIFO per collector. A full queue applies backpressure without drops."""

    def __init__(self, enabled, timer=None):
        self.enabled = enabled
        self.timer = timer
        self.pending = deque()
        self.worker = None

    def __enter__(self):
        if self.enabled:
            self.worker = ThreadPoolExecutor(1, thread_name_prefix="wu-review")
        return self

    def _join(self):
        start = perf_counter_ns()
        elapsed = self.pending.popleft().result()
        if self.timer and self.timer.phase:
            stats = self.timer.native
            stats["async_review_tasks"] += 1
            stats["async_review_ns"] += elapsed
            stats["async_wait_ns"] += perf_counter_ns() - start

    def submit(self, fn, *args):
        if not self.enabled:
            fn(*args)
            return
        while self.pending and (len(self.pending) >= 2 or self.pending[0].done()):
            self._join()
        self.pending.append(self.worker.submit(_timed, fn, args))

    def __exit__(self, exc_type, exc, tb):
        if self.worker is None:
            return
        try:
            while self.pending and exc_type is None:
                self._join()
        finally:
            self.worker.shutdown(wait=True, cancel_futures=True)
