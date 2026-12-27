"""Optional collector timings. No synchronization, model inputs or RNG changes."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import ceil
from time import perf_counter

_active = ContextVar("mahjong_latency", default=None)
current = _active.get


@contextmanager
def collect():
    timer = Timer()
    token = _active.set(timer)
    try:
        yield timer
    finally:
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

    def start(self, phase):
        self.phase = phase
        self.stage = "other"
        self.start_time = self.since = self.last = perf_counter()
        self.seconds = Counter()
        self.batches = []
        self.steps = 0
        self.spans = []
        self.preview_spans = []
        self.preview_totals = Counter()
        self.preview_times = []
        self.towers = Counter()
        self.native = Counter()

    def switch(self, stage):
        now = perf_counter()
        self.seconds[self.stage] += now - self.since
        old, self.stage, self.since = self.stage, stage, now
        return old

    def batch(self, size):
        now = perf_counter()
        self.batches.append(now - self.last)
        self.last = now
        self.steps += size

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
        return {
            "phase": self.phase,
            "seconds": total,
            "steps": self.steps,
            "batches": len(ordered),
            "p50_ms": ordered[ceil(len(ordered) * 0.50) - 1] * 1000 if ordered else 0,
            "p95_ms": ordered[ceil(len(ordered) * 0.95) - 1] * 1000 if ordered else 0,
            "wall": dict(self.seconds),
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
