"""Bounded CUDA graph cache for one frozen WU collector. No replay of game RNG.

Only deterministic inference is replayed. Visibility has a variable number
of public projections, so compute those on real rows before each replay.
Archives, greedy choices and PRISM trials never see the padded rows.
"""

import gc
import os
import re
from collections import Counter, deque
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


def collector_precision():
    """Use the same matmul policy in dedicated graph collectors and probes."""
    torch.set_float32_matmul_precision("highest")
    # BF16 inputs and Flash stay enabled. Avoid split-K reduced-precision
    # partial sums when adding rows changes cuBLAS algorithm selection.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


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
                _release(cache.slots.pop(key))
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
            cache.clear()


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
AXES = ("rows", "history", "actions", "outcomes", "special", "plans")
WIDTHS = (
    (128, 160),
    (16, 24, 32, 40, 53),
    (32, 64, 96, 128, 160, 192, 256, 320, 384, 512),
    (6, 12, 16, 24, 32, 40, 53),
    (16, 24, 32, 40, 54),
)
ROWS = (32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096)


def layout(batch):
    widths = [0] * len(WIDTHS)
    for i, k in WIDTH.items():
        widths[k] = max(widths[k], batch[i].size(1))
    return (len(batch[0]), *widths)


def _overflow(shape):
    # Keep the previous largest allocations as ceilings. In particular a
    # quote has 232 int64 fields and the outcome reader masks A x K pairs.
    n, _, a, k, s, p = shape
    for axis, actual, choices in zip(AXES, shape, (ROWS, *WIDTHS), strict=True):
        if actual > choices[-1]:
            return axis
    if n * k > 4096 * 160:
        return "outcomes"
    if n * a > 4096 * 24:
        return "actions"
    if n * a * k > 4096 * 24 * 160:
        return "mask"
    if n * p > 4096 * 24:
        return "plans"
    if n * s > 4096 * 12:
        return "special"


def bucket(batch):
    return _bucket(layout(batch), wu_fast.mixed(batch[0]))


def _bucket(sizes, mixed):
    result = []
    for index, (actual, choices) in enumerate(zip(sizes, (ROWS, *WIDTHS), strict=True)):
        # Only history and special tokens change BF16 sequence positions or
        # the head width of the hand/option attention. Action rows, quotes
        # and draw plans use masked lookups and may share a padded buffer.
        if mixed and index in (1, 4):
            result.append(actual)
        else:
            result.append(next((n for n in choices if actual <= n), actual))
    shape = tuple(result)
    if reason := _overflow(shape):
        count("graph_oversize_" + reason)
        return None
    return shape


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
    if getattr(model, "public_latent", False):
        # Latent models do not run the separate visibility pass.
        return state.new_empty(len(state), batch[7].size(1), 0)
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
        result = (*result, risk if flags.get("_wu_preview") else risk[:, :width])
    return tree_map(own, (*result, *heads))


def _record(graph, model, inputs, kwargs):
    """Always end capture, but preserve a forward error if cleanup also fails."""
    # Failed assert_close tracebacks can keep an earlier capture alive in a
    # cycle. Its CUDA resources must not be finalized inside a new capture.
    enabled_gc = gc.isenabled()
    if enabled_gc:
        gc.disable()
    try:
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            output = model(inputs, **kwargs)
        except BaseException as first:
            try:
                graph.capture_end()
            except RuntimeError as cleanup:
                first.add_note(f"WU capture_end() 후속 오류  {cleanup}")
            raise
        graph.capture_end()
        return output
    finally:
        if enabled_gc:
            gc.enable()


def _release(slot):
    # Do this outside capture, even if an assertion traceback keeps the slot
    # alive. Returned results are owned clones, never views into these buffers.
    recorded = getattr(slot, "graph", None)
    if recorded is not None:
        recorded.reset()
        slot.graph = slot.inputs = slot.outputs = slot.vis = None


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
                self.outputs = _record(self.graph, model, self.inputs, kwargs)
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


def _failure(exc, flags):
    # assert_close reports the first differing leaf. Do not rescan all
    # prediction tensors or synchronize a second time for the log.
    labels = ["actor", "value"]
    for key, name in (
        ("return_discard_risks", "risk"),
        ("predictions", "predictor"),
        ("forecast_predictions", "forecast"),
        ("action_values", "q"),
    ):
        if flags.get(key):
            labels.append(name)
    message = str(exc)
    path = re.search(r"item \[(\d+)\]", message)
    i = int(path[1]) if path else len(labels)
    head = labels[i] if i < len(labels) else "other"
    return head, " ".join(message.split())[:550]


def _repeat_changed(first, again):
    try:
        torch.testing.assert_close(first, again, atol=1e-5, rtol=1e-5)
    except AssertionError:
        return True
    return False


class _ReplayMismatch(AssertionError):
    def __init__(self, difference, eager_changed, replay_changed):
        self.eager_changed = eager_changed
        self.replay_changed = replay_changed
        eager = "불일치" if eager_changed else "일치"
        replay = "불일치" if replay_changed else "일치"
        super().__init__(
            f"WU 동일 크기 그래프 재생 불일치  기본 반복 {eager}  그래프 반복 {replay}  {difference}"
        )


def _check_replay(slot, model, batch, vis, flags, result):
    # A padded capture must first reproduce eager inference at the *same*
    # shape. The looser cross-shape BF16 check cannot establish that.
    with latency.unmeasured():
        reference = slot.reference(model, batch, flags)
        try:
            torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
        except AssertionError as exc:
            # Only repeat the forwards after a failure. Keep input contents,
            # visibility, layout and weights identical for both comparisons.
            eager = _repeat_changed(reference, slot.reference(model, batch, flags))
            replay = _repeat_changed(result, slot.run(batch, vis, flags))
            raise _ReplayMismatch(exc, eager, replay) from None


def _diagnose_padding(slot, model, batch, flags, expected):
    # Replay already matched eager inference. Isolate row and width drift.
    with latency.unmeasured():
        n, *widths = layout(batch)
        if slot.shape[0] == n:
            return "width"
        if tuple(widths) == slot.shape[1:]:
            return "rows"
        rows = static_inputs(batch, (slot.shape[0], *widths))
        fill(rows, batch)
        row_output = model(
            rows,
            **dict(flags, return_discard_risks=True),
            _wu_visibility=slot.vis[:, : widths[2]].contiguous(),
        )
        try:
            torch.testing.assert_close(
                trim(row_output, n, batch[2].size(1), flags),
                expected,
                atol=3e-3,
                rtol=1e-2,
            )
        except AssertionError:
            return "rows"
        return "width"


class Graphs:
    def __init__(self):
        self.slots = {}
        self.padding_errors = {}
        self.rejected = Counter()
        self.freq = Counter()
        self.windows = {}
        self.limit = int(os.getenv("WU_GRAPH_LIMIT", "4"))
        self.hits = int(os.getenv("WU_GRAPH_HOT", "4"))
        self.disabled = False

    def clear(self):
        for slot in self.slots.values():
            _release(slot)
        self.slots.clear()

    def _select(self, family, shape, actual, actor_only):
        # Prefer the smallest verified buffer with the same row bucket and
        # both attention axes. Never reuse an exact retry for padded input.
        def fits(candidate):
            return all(shape[i] <= candidate[i] <= 2 * shape[i] for i in (2, 3, 5))

        compatible = [
            target
            for group, target, exact in self.slots
            if group == family and not exact and fits(target)
        ]
        if compatible:
            target = min(compatible, key=lambda x: (x[3], x[2], x[5]))
            return (family, target, False), self.hits

        if family in self.padding_errors or self.rejected[actor_only] >= self.limit:
            # Do not let Q drift on live VRPO calls exhaust the independent
            # actor-only PRISM budget. Exact retries count separately.
            key = (family, actual, True)
            self.freq[key] += 1
            return key, self.freq[key]

        # Warm up on a short window of compatible widths. A single rare
        # large request must not force a giant buffer for ordinary hands.
        window = self.windows.get(family)
        if window is None:
            window = self.windows[family] = deque(maxlen=max(1, self.hits))
        window.append(shape)
        cover = tuple(map(max, zip(*window)))
        if not fits(cover) or _overflow(cover):
            cover = shape
        seen = sum(all(x <= y for x, y in zip(prev, cover)) for prev in window)
        return (family, cover, False), seen

    def infer(self, model, batch, flags):
        if self.disabled:
            count("graph_disabled_calls")
            return None
        actual = layout(batch)
        shape = _bucket(actual, wu_fast.mixed(batch[0]))
        if shape is None:
            count("graph_oversize")
            return None
        # Real row counts may vary. All tensor shapes, precision and head
        # choices in a captured graph are otherwise invariant.
        family = (
            model,
            (getattr(model, "event_training", None) or ())[:-1],
            tuple(
                (x.dtype, x.shape[2:] if i in WIDTH else x.shape[1:])
                for i, x in enumerate(batch)
            ),
            tuple((k, v) for k, v in flags.items() if k != "return_discard_risks"),
            shape[0],
            shape[1],
            shape[4],
        )
        key, seen = self._select(family, shape, actual, flags["actor_only"])
        shape = key[1]
        slot = self.slots.get(key)
        new = slot is None
        if new:
            if len(self.slots) >= self.limit:
                count("graph_full")
                return None
            if seen < self.hits:
                count("graph_exact_cold" if key[2] else "graph_cold")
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
                self.clear()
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
                _check_replay(slot, model, batch, vis, flags, result)
                try:
                    torch.testing.assert_close(result, expected, atol=3e-3, rtol=1e-2)
                except AssertionError as exc:
                    if not wu_fast.mixed(batch[0]) or shape == actual:
                        raise
                    head, message = _failure(exc, flags)
                    reason = _diagnose_padding(slot, model, batch, flags, expected)
                    _release(slot)
                    self.padding_errors[family] = str(exc)
                    self.rejected[flags["actor_only"]] += 1
                    count("graph_error_" + head)
                    count("graph_padding_rejections")
                    count("graph_drift_" + reason)
                    count("eager_calls")
                    count("eager_rows", len(vis))
                    print(
                        f"WU BF16 패딩 결과 제외  {actual} → {shape}  "
                        f"동일 크기 재생 일치  {reason}  {head}  {message}",
                        flush=True,
                    )
                    return expected
            except (AssertionError, torch.cuda.OutOfMemoryError) as failure:
                _release(slot)
                if enabled("STRICT"):
                    raise
                self.disabled = True
                self.clear()
                count("graph_fallback")
                count("eager_calls")
                count("eager_rows", len(vis))
                head, message = _failure(failure, flags)
                if isinstance(failure, torch.cuda.OutOfMemoryError):
                    count("graph_check_oom")
                else:
                    count("graph_error_" + head)
                if isinstance(failure, _ReplayMismatch):
                    count("graph_replay_mismatch")
                    if failure.eager_changed:
                        count("graph_eager_unstable")
                    if failure.replay_changed:
                        count("graph_replay_unstable")
                    if not failure.eager_changed and not failure.replay_changed:
                        count("graph_stable_difference")
                print(
                    f"WU 그래프 대조 실패  {actual} → {shape}  {head}  {message}",
                    flush=True,
                )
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
