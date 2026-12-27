"""Bounded CUDA graph cache for one frozen WU collector. No replay of game RNG.

Only deterministic inference is replayed. Visibility has a variable number
of public projections, so compute those on real rows before each replay.
Archives, greedy choices and PRISM trials never see the padded rows.
"""

import gc
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import torch
from torch.utils._pytree import tree_map

from vlm_rl.envs.mahjong import latency, preview_reuse, wu_fast
from vlm_rl.envs.mahjong.wu_rollout import WIDTH

_current = ContextVar("wu_collection", default=None)


def enabled(name):
    fallback = "0" if name == "STRICT" else os.getenv("WU_COLLECT_FAST", "0")
    return os.getenv("WU_COLLECT_" + name, fallback) == "1"


def count(name, value=1):
    timer = latency.current()
    if timer and timer.phase:
        timer.native[name] += value


def finish_live():
    """After the last live decision, PRISM can use slots held by full policies."""
    cache = _current.get()
    if cache is not None:
        for key, slot in list(cache.slots.items()):
            if not slot.actor_only:
                del cache.slots[key]
                count("graph_released")


@contextmanager
def collection():
    cache = Graphs() if enabled("GRAPH") else None
    timer = latency.current()
    thresholds = None
    if timer and timer.cuda_device is not None and enabled("GC") and gc.isenabled():
        # The collector is a dedicated process. Reclaim old cycles before
        # allocating this bank, then avoid frequent scans of millions of
        # long-lived training records. Young generations still collect.
        gc.collect(2)
        thresholds = gc.get_threshold()
        gc.set_threshold(
            *[max(t, v) for t, v in zip(thresholds, (4096, 20, 80), strict=True)]
        )
    token = _current.set(cache)
    try:
        yield
    finally:
        _current.reset(token)
        if thresholds is not None:
            gc.set_threshold(*thresholds)
        if cache:
            # Drop graph-private pools before a DDP worker acquires the bank.
            cache.slots.clear()


@cache
def _compile(fn):
    print(f"WU 수집  {fn.__name__}  첫 GPU 연산 컴파일", flush=True)
    return torch.compile(fn, dynamic=True, fullgraph=True)


_failed = set()


def dispatch(fn, first, *args):
    """Compile the tensor portions of each live and branch tick."""
    if first.is_cuda and enabled("COMPILE") and fn not in _failed:
        try:
            result = _compile(fn)(first, *args)
        except (torch._dynamo.exc.TorchDynamoException, ImportError) as exc:
            if enabled("STRICT"):
                raise
            _failed.add(fn)
            print(
                f"WU {fn.__name__} 컴파일 실패, 기본 연산 사용  {str(exc)[:240]}",
                flush=True,
            )
            count("compile_fallback")
        else:
            count("compiled_ticks_" + fn.__name__)
            return result
    return fn(first, *args)


# history, actions, score rows, special actions, draw slots. Large unusual
# hands use eager execution instead of truncating a single choice or quote.
WIDTHS = ((128, 160), (16, 24), (32, 64, 96, 160), (6, 12), (16, 24))
ROWS = (32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096)


def layout(batch):
    widths = [0] * len(WIDTHS)
    for i, k in WIDTH.items():
        widths[k] = max(widths[k], batch[i].size(1))
    return (len(batch[0]), *widths)


def bucket(batch):
    sizes = layout(batch)
    result = []
    for actual, choices in zip(sizes, (ROWS, *WIDTHS), strict=True):
        width = next((n for n in choices if actual <= n), None)
        if width is None:
            return None
        result.append(width)
    # BF16 attention can round differently when extra tokens change the
    # sequence length. Group independent rows only, never change token axes.
    if wu_fast.mixed(batch[0]):
        return (result[0], *sizes[1:])
    return tuple(result)


def static_inputs(batch, shape):
    rows, *widths = shape
    out = []
    for i, src in enumerate(batch):
        dims = list(src.shape)
        dims[0] = rows
        if i in WIDTH:
            dims[1] = widths[WIDTH[i]]
        out.append(src.new_empty(dims))
    return tuple(out)


def fill(buffers, inputs):
    # Width padding follows joint.combine. Inactive lanes copy one valid
    # observation so every attention and softmax has at least one legal key.
    for dest, src in zip(buffers, inputs, strict=True):
        n = len(src)
        if dest.shape[1:] == src.shape[1:]:
            dest[:n].copy_(src)
        else:
            dest[:n, : src.size(1)].copy_(src)
            dest[:n, src.size(1) :].zero_()
        if n < len(dest):
            dest[n:].copy_(dest[:1].expand_as(dest[n:]))


def visibility(model, batch):
    # The native 21-column WU input ABI uses no historical hand memory.
    state, tokens, choices = batch[:3]
    return model._visibility(state, tokens, choices, None, batch[5], batch[7])


def trim(output, n, width, flags):
    # All returned values must outlive reuse of this graph by another wave.
    def own(x):
        return x[:n].clone() if torch.is_tensor(x) else x

    logits, value, risk, *heads = output
    if flags["action_values"]:
        heads[-1] = heads[-1][:, :width]
    if flags["forecast_predictions"]:
        pos = int(flags["predictions"])
        forecast = heads[pos]
        heads[pos] = forecast._replace(
            **{
                name: x[:, :width]
                for name, x in forecast._asdict().items()
                if torch.is_tensor(x) and x.ndim >= 2
            }
        )
    result = logits[:, :width], value
    if flags["return_discard_risks"]:
        result = (*result, risk[:, :width])
    return tree_map(own, (*result, *heads))


class Slot:
    def __init__(self, model, batch, vis, shape, flags):
        self.shape = shape
        self.inputs = static_inputs(batch, shape)
        self.vis = vis.new_empty(shape[0], shape[3], vis.size(-1))
        fill((*self.inputs, self.vis), (*batch, vis))
        # Warm kernels and constants on the same non-default stream. Recording
        # the deterministic model never consumes a draw from a table.
        stream = torch.cuda.Stream(device=vis.device)
        main = torch.cuda.current_stream(vis.device)
        stream.wait_stream(main)
        kwargs = dict(flags, return_discard_risks=True, _wu_visibility=self.vis)
        try:
            with torch.cuda.stream(stream), latency.unmeasured():
                for _ in range(2):
                    model(self.inputs, **kwargs)
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.outputs = model(self.inputs, **kwargs)
                finally:
                    self.graph.capture_end()
        finally:
            main.wait_stream(stream)

    def reference(self, model, batch, flags):
        # Isolate graph replay from the shape-dependent arithmetic of BF16.
        kwargs = dict(flags, return_discard_risks=True, _wu_visibility=self.vis)
        return trim(
            model(self.inputs, **kwargs), len(batch[0]), batch[2].size(1), flags
        )

    def run(self, batch, vis, flags):
        fill((*self.inputs, self.vis), (*batch, vis))
        self.graph.replay()
        return trim(self.outputs, len(batch[0]), batch[2].size(1), flags)


class Graphs:
    def __init__(self):
        self.slots = {}
        self.padding_errors = {}
        self.freq = Counter()
        self.limit = int(os.getenv("WU_GRAPH_LIMIT", "4"))
        self.hits = int(os.getenv("WU_GRAPH_HOT", "4"))
        self.disabled = False

    def infer(self, model, batch, flags):
        shape = bucket(batch)
        if self.disabled:
            return None
        if shape is None:
            count("graph_oversize")
            return None
        # Real row counts may vary. All tensor shapes, precision and head
        # choices in a captured graph are otherwise invariant.
        key = (
            model,
            shape,
            tuple(
                (x.dtype, x.shape[2:] if i in WIDTH else x.shape[1:])
                for i, x in enumerate(batch)
            ),
            tuple((k, v) for k, v in flags.items() if k != "return_discard_risks"),
        )
        # Refuse further speculative padding after repeated mismatches. The
        # cache and this budget are per collector and frozen policy.
        if key in self.padding_errors or (
            len(self.padding_errors) >= self.limit
            and key not in self.slots
            and shape != layout(batch)
        ):
            # This bucket changed a prediction. Never reuse it, even for
            # nearby widths. Only hot, identical layouts may recapture.
            shape = layout(batch)
            key = (*key, shape)
        slot = self.slots.get(key)
        new = slot is None
        if new:
            if len(self.slots) >= self.limit:
                count("graph_full")
                return None
            self.freq[key] += 1
            if self.freq[key] < self.hits:
                count("graph_cold")
                return None
            free, total = torch.cuda.mem_get_info(batch[0].device)
            if free < max(2 << 30, total // 5):
                count("graph_admission_skips")
                return None
        timer = latency.current()
        if timer and timer.phase is None:
            timer = None
        if timer:
            timer.mark(batch[0])
        vis = visibility(model, batch)
        if timer:
            timer.mark(batch[0], "visibility")
        if new:
            try:
                slot = Slot(model, batch, vis, shape, flags)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                if enabled("STRICT") or not any(
                    s in str(exc).lower()
                    for s in ("capture", "out of memory", "capturing")
                ):
                    raise
                self.slots.clear()
                self.disabled = True
                count("graph_fallback")
                print(
                    f"WU CUDA Graph 캡처 중단, 기본 추론 사용  {str(exc)[:240]}",
                    flush=True,
                )
                return None
            count("graph_captures")
            if timer:
                timer.mark(batch[0], "graph_setup")
        result = slot.run(batch, vis, flags)
        if timer:
            timer.mark(batch[0], "graph")
        if new:
            # One validation per admitted shape. Do not repeat a failed
            # capture or silently send its actions to PPO.
            with latency.unmeasured():
                expected = model(batch, **flags)
            try:
                torch.testing.assert_close(result, expected, atol=3e-3, rtol=1e-2)
            except AssertionError as exc:
                if wu_fast.mixed(batch[0]) and shape != layout(batch):
                    # Never use a rejected output. In strict probes, a
                    # replay defect on identical inputs must still fail.
                    if enabled("STRICT"):
                        with latency.unmeasured():
                            same_shape = slot.reference(model, batch, flags)
                        torch.testing.assert_close(
                            result,
                            same_shape,
                            atol=1e-5,
                            rtol=1e-5,
                            msg=lambda m: f"WU 동일 크기 그래프 재생 불일치  {m}",
                        )
                    self.padding_errors[key] = str(exc)
                    count("graph_padding_rejections")
                    count("eager_calls")
                    count("eager_rows", len(vis))
                    print(
                        f"WU BF16 패딩 결과 제외  {layout(batch)} → {shape}  "
                        "해당 묶음은 원본 크기로만 캡처",
                        flush=True,
                    )
                    return expected
                if enabled("STRICT"):
                    raise
                self.disabled = True
                self.slots.clear()
                count("graph_fallback")
                count("eager_calls")
                count("eager_rows", len(vis))
                print("WU CUDA Graph 출력 차이, 기본 추론 사용", flush=True)
                return expected
            slot.actor_only = flags["actor_only"]
            self.slots[key] = slot
        else:
            count("graph_reuses")
        count("graph_calls")
        count("graph_rows", len(vis))
        count("graph_slots", shape[0])
        return result


def forward(model, batch, **flags):
    cache = _current.get()
    if (
        cache is not None
        and batch[0].is_cuda
        and not torch.is_grad_enabled()
        and not model.training
        and not isinstance(batch, preview_reuse.Inputs)
        and len(batch) in (21, 22)
        and model.decision_tokens
        and model.plans
        and model.riichi_context
        and not model.opponent_history
    ):
        result = cache.infer(model, batch, flags)
        if result is not None:
            return result
    count("eager_calls")
    count("eager_rows", len(batch[0]))
    return model(batch, **flags)
