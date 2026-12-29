"""Optional collector timings. No synchronization, model inputs or RNG changes."""

import gc
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import ceil
from time import perf_counter, perf_counter_ns

_active = ContextVar("mahjong_latency", default=None)
current = _active.get
_forward = ContextVar("mahjong_forward_detail", default=None)


def forward_timer():
    return _forward.get() or current()


def component(name):
    """Measure part of a tower without advancing the enclosing timer."""

    def decorate(fn):
        @wraps(fn)
        def call(self, *args, **kwargs):
            detail = _forward.get()
            timer = current()
            if not args or (
                detail is None and not (timer and timer.phase and args[0].is_cuda)
            ):
                return fn(self, *args, **kwargs)
            tensor = args[0]
            begin = Timer.stamp(tensor)
            value = fn(self, *args, **kwargs)
            end = Timer.stamp(tensor)
            if detail is not None:
                detail.events.append(("detail." + name, begin, end))
            else:
                timer.spans.append((name, begin, end))
            return value

        return call

    return decorate


@contextmanager
def unmeasured():
    """Do not capture reusable CUDA graphs with single-use timing events."""
    token = _active.set(None)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def collect():
    timer = Timer()
    token = _active.set(timer)
    gc.callbacks.append(timer.gc_event)
    try:
        yield timer
    finally:
        gc.callbacks.remove(timer.gc_event)
        _active.reset(token)


def timed(name):
    """Charge nested work only to its innermost stage."""

    def decorate(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            timer = current()
            if timer is None or timer.phase is None:
                return fn(*args, **kwargs)
            parent = timer.switch(name)
            try:
                return fn(*args, **kwargs)
            finally:
                timer.switch(parent)

        return call

    return decorate


@contextmanager
def stream_gap(reason):
    """Enclose a host wait without adding another synchronize.

    Busy GPU work already enqueued on the compute stream hides part or all
    of a host wait. This measures only the interval between the two events
    on that stream, not device-wide utilization or a sum across streams.
    """
    timer = current()
    if timer is None or timer.phase is None:
        yield
        return
    import torch

    stream = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    yield
    end.record(stream)
    timer.spans.append(("gap_" + reason, start, end))


class Timer:
    def __init__(self):
        self.phase = None
        self.completed = {}
        self.details = {}
        self.cuda_device = None

    def start(self, phase):
        if self.cuda_device is not None:
            import torch

            torch.cuda.reset_peak_memory_stats(self.cuda_device)
        self.phase = phase
        self.stage = "other"
        self.start_time = self.since = self.last = perf_counter()
        self.seconds = Counter()
        self.batches = []
        self.batch_parts = []
        self.last_parts = Counter()
        self.gc_since = None
        self.gc_ns = self.last_gc_ns = 0
        self.gc_count = Counter()
        self.steps = 0
        self.spans = []
        self.preview_spans = []
        self.preview_totals = Counter()
        self.preview_times = []
        self.towers = Counter()
        self.native = Counter()

    def gc_event(self, phase, info):
        # GC can pause this process while another thread owns the GIL.
        # Its wall time is already included in the interrupted stage.
        if self.phase is None:
            return
        if phase == "start":
            self.gc_since = perf_counter_ns()
        elif self.gc_since is not None:
            self.gc_ns += perf_counter_ns() - self.gc_since
            self.gc_count[info["generation"]] += 1
            self.gc_since = None

    def switch(self, stage):
        now = perf_counter()
        self.seconds[self.stage] += now - self.since
        old, self.stage, self.since = self.stage, stage, now
        return old

    def batch(self, size):
        now = perf_counter()
        self.batches.append(now - self.last)
        current = self.seconds.copy()
        current[self.stage] += now - self.since
        self.batch_parts.append(
            (current - self.last_parts, self.gc_ns - self.last_gc_ns)
        )
        self.last_parts = current
        self.last_gc_ns = self.gc_ns
        self.last = now
        self.steps += size

    def tail(self):
        """Attribute the slowest 5% of completed batches, including ties by index."""
        n = ceil(len(self.batches) * 0.05)
        if not n:
            return {}
        slow = sorted(
            range(len(self.batches)), key=self.batches.__getitem__, reverse=True
        )[:n]
        total = Counter()
        gc_ns = 0
        for i in slow:
            parts, paused = self.batch_parts[i]
            total.update(parts)
            gc_ns += paused
        return {
            "batches": n,
            "wall": dict(total),
            "gc_seconds": gc_ns / 1e9,
        }

    @staticmethod
    def stamp(tensor):
        if not tensor.is_cuda:
            return perf_counter()
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(tensor.device))
        return event

    def mark(self, tensor, name=None):
        preview = (
            self.phase and self.stage == "preview" and name in ("actor", "observer")
        )
        end = self.stamp(tensor)
        if tensor.is_cuda:
            if name:
                self.spans.append((name, self.previous, end))
                if preview:
                    # Reuse the same events. The preview is a subset of the
                    # reported actor and observer times, not a new GPU span.
                    self.spans.append(("preview_forward", self.previous, end))
        else:
            if name:
                self.towers[name] += end - self.previous
                if preview:
                    self.towers["preview_forward"] += end - self.previous
        self.previous = end

    def _previews(self):
        # Nested observer/actor events use self.previous. Measure the full
        # preview independently, and only count complete calls in averages.
        pending = []
        for span in self.preview_spans:
            start, prepared, chosen, joined = span
            if isinstance(start, (float, int)):
                prep, infer, join = prepared - start, chosen - prepared, joined - chosen
            elif joined.query():
                prep = start.elapsed_time(prepared) / 1000
                infer = prepared.elapsed_time(chosen) / 1000
                join = chosen.elapsed_time(joined) / 1000
            else:
                pending.append(span)
                continue
            self.preview_totals.update(prepare=prep, infer=infer, main_join=join)
            self.preview_times.append(prep + infer)
        self.preview_spans = pending
        times = sorted(self.preview_times)
        return dict(
            self.preview_totals,
            measured=len(times),
            pending=len(pending),
            p95_ms=times[ceil(0.95 * len(times)) - 1] * 1000 if times else None,
        )

    def snapshot(self):
        if not self.phase:
            return {}
        self.switch(self.stage)
        ordered = sorted(self.batches)
        total = self.since - self.start_time
        pending = []
        for name, start, end in self.spans:
            if end.query():
                self.towers[name] += start.elapsed_time(end) / 1000
            else:
                pending.append((name, start, end))
        self.spans = pending
        memory = {}
        if self.cuda_device is not None:
            import torch

            memory = {
                "device": self.cuda_device,
                "peak_mib": round(
                    torch.cuda.max_memory_allocated(self.cuda_device) / 2**20
                ),
                "reserved_mib": round(
                    torch.cuda.max_memory_reserved(self.cuda_device) / 2**20
                ),
            }
        return {
            **memory,
            "phase": self.phase,
            "seconds": total,
            "steps": self.steps,
            "batches": len(ordered),
            "p50_ms": ordered[ceil(len(ordered) * 0.50) - 1] * 1000 if ordered else 0,
            "p95_ms": ordered[ceil(len(ordered) * 0.95) - 1] * 1000 if ordered else 0,
            "wall": dict(self.seconds),
            "slowest_5pct": self.tail(),
            "gc_seconds": self.gc_ns / 1e9,
            "gc_collections": dict(self.gc_count),
            "towers": dict(self.towers),
            "native": dict(self.native),
            **(
                {"preview": self._previews()}
                if self.native["device_input_batches"]
                else {}
            ),
        }

    def finish(self):
        self.completed[self.phase] = self.snapshot()
        self.phase = None


class _ForwardDetail:
    """Nested spans on the same stream as the learner's enclosing step."""

    def __init__(self, events):
        self.events = events

    def mark(self, tensor, name=None):
        now = Timer.stamp(tensor)
        if name:
            self.events.append(("detail." + name, self.previous, now))
        self.previous = now


class LearnerTimer:
    """Time learner-device intervals without a host wait per microbatch.

    The output device gathers all replica results and receives reduced
    gradients. Its intervals include dependencies and host launch gaps.
    """

    def __init__(self, tensor, microbatch, devices=()):
        self.devices = devices if tensor.is_cuda else ()
        if self.devices:
            import torch

            for device in self.devices:
                torch.cuda.reset_peak_memory_stats(device)
        self.tensor = tensor
        self.microbatch = microbatch
        self.start = perf_counter()
        self.events = deque()
        self.active = []
        self.totals = Counter()
        self.completed = 0
        self.submitted = self.samples = 0
        self.detail = _ForwardDetail(self.active)

    @contextmanager
    def forward_detail(self):
        token = _forward.set(self.detail)
        try:
            yield
        finally:
            _forward.reset(token)

    def mark(self, stage=None):
        now = Timer.stamp(self.tensor)
        if stage:
            self.active.append((stage, self.before, now))
            if stage == "step":
                self.events.append(self.active)
                self.active = []
                self.submitted += 1
                self.detail = (
                    _ForwardDetail(self.active) if self.submitted % 16 == 0 else None
                )
        self.before = now

    def report(self, rows):
        while self.events:
            if self.tensor.is_cuda and not self.events[0][-1][2].query():
                break
            sampled = False
            for stage, begin, end in self.events.popleft():
                sampled |= stage.startswith("detail.")
                self.totals[stage] += (
                    begin.elapsed_time(end)
                    if self.tensor.is_cuda
                    else (end - begin) * 1000
                )
            self.completed += 1
            self.samples += sampled
        peaks = []
        if self.devices:
            import torch

            peaks = [
                round(torch.cuda.max_memory_allocated(i) / 2**20) for i in self.devices
            ]
        return {
            "peak_mib": peaks,
            "microbatch": self.microbatch,
            "rows_per_second": rows / max(1e-9, perf_counter() - self.start),
            "measured_steps": self.completed,
            "detail_samples": self.samples,
            "detail_ms_per_step": {
                k.removeprefix("detail."): v / self.samples
                for k, v in self.totals.items()
                if k.startswith("detail.")
            },
            "ms_per_step": {
                k: v / self.completed
                for k, v in self.totals.items()
                if not k.startswith("detail.")
            }
            if self.completed
            else {},
        }
