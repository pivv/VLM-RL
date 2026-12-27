"""Integer WT kernels shared by a CPU compatibility runner and CUDA rollout."""

import ctypes
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from math import prod
from pathlib import Path

import numpy as np

from . import latency

ROOT = Path(__file__).with_name("native")
DP = ROOT / "mikiri" / "riichi" / "dp_distance"
KERNEL = ROOT / "wt_features.cpp"
NAMES = (
    "wt_local",
    "wt_finish",
    "wt_extra",
    "wt_future",
    "wt_safety",
    "wt_tokens",
    "wu_discard",
    "wu_turns",
    "wu_quotes",
    "wu_walls",
    "wu_uniforms",
    "wu_tables",
    "wu_redeal",
    "wu_public",
    "wu_forms",
    "wu_labels",
    "wu_record",
    "wu_resolve",
    "wu_prism",
    "wu_select_roots",
    "wu_special_step",
    "wu_special_close",
    "wu_count_jobs",
    "wu_front",
    "wu_expand_jobs",
    "wu_price_jobs",
)


_trace = ContextVar("wt_preflight", default=None)


@contextmanager
def trace(report):
    token = _trace.set(report)
    try:
        yield
    finally:
        _trace.reset(token)


def report(name):
    if callback := _trace.get():
        callback(name)


@cache
def targets():
    from .shape import _targets
    from .yaku_distance import _allowed

    offsets = [0]
    codes = []
    for width in (9, 7):
        for i, shapes in enumerate(_targets(width)):
            simple, _, pungs = _allowed(width, i, ()).T
            code = ((1 << shapes) - 1) @ (1 << (4 * np.arange(width)))
            codes.append(code | (simple.astype(int) << 36) | (pungs.astype(int) << 37))
            offsets.append(offsets[-1] + len(shapes))
    return np.array(offsets, np.int32), np.concatenate(codes).astype(np.int64)


@cache
def _module():
    report("CPU 피처 C++ 컴파일")
    with tempfile.TemporaryDirectory(prefix="wt-compat-") as tmp:
        path = Path(tmp) / "batch.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                "-I",
                ROOT,
                KERNEL,
                DP.with_suffix(".cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        return ctypes.CDLL(str(path))


@cache
def _host():
    fn = _module().wt_batch
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4
    fn.restype = ctypes.c_int
    return fn


def _source():
    # Keep the vendored DP unchanged. Use libcudacxx in place of host STL.
    # Invalid rows are rejected before launch. A new failed invariant must
    # fault the kernel rather than silently produce an ordinary training row.
    src = DP.with_suffix(".hpp").read_text() + "\n" + DP.with_suffix(".cpp").read_text()
    src = re.sub(r"^#(?:include|pragma).*", "", src, flags=re.MULTILINE)
    src = re.sub(r'throw std::invalid_argument\("[^"]*"\);', "__trap();", src)
    src = src.replace("std::memcpy", "memcpy").replace("std::", "cuda::std::")
    return (
        """
#include <cuda/std/cstdint>
#include <cuda/std/array>
#include <cuda/std/__algorithm/any_of.h>
#include <cuda/std/__algorithm/find.h>
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__algorithm/max.h>
using namespace cuda::std;
"""
        + src
        + "\n"
        + KERNEL.read_text()
        .replace('#include "wt_preview.hpp"', (ROOT / "wt_preview.hpp").read_text())
        .replace('#include "wu_discard.hpp"', (ROOT / "wu_discard.hpp").read_text())
        .replace('#include "wu_turn.hpp"', (ROOT / "wu_turn.hpp").read_text())
        .replace('#include "wu_quotes.hpp"', (ROOT / "wu_quotes.hpp").read_text())
        .replace('#include "wu_wall.hpp"', (ROOT / "wu_wall.hpp").read_text())
        .replace('#include "wu_resident.hpp"', (ROOT / "wu_resident.hpp").read_text())
        .replace('#include "wu_link.hpp"', (ROOT / "wu_link.hpp").read_text())
        .replace('#include "wu_select.hpp"', (ROOT / "wu_select.hpp").read_text())
        .replace('#include "wu_special.hpp"', (ROOT / "wu_special.hpp").read_text())
        .replace('#include "wu_jobs.hpp"', (ROOT / "wu_jobs.hpp").read_text())
        .replace('#include "wu_table.hpp"', (ROOT / "wu_table.hpp").read_text())
    )


def _ok(result, operation="NVRTC"):
    status, *out = result
    if int(status):
        raise RuntimeError(
            f"WT CUDA kernel failure in {operation}: {status!r} (code {int(status)})"
        )
    return out[0] if out else None


@cache
def compile_cubin(arch):
    """Build native code for this GPU. Avoid a driver-side PTX JIT/version dependency."""
    from importlib.metadata import distribution

    from cuda.bindings import nvrtc

    from .wu_cubin import cached

    cccl = distribution("nvidia-cuda-cccl")
    include = Path(cccl.locate_file("nvidia/cu13/include"))
    options = [
        b"--std=c++17",
        b"--device-as-default-execution-space",
        f"--gpu-architecture=sm_{arch}".encode(),
        f"-I{include}/cccl".encode(),
        f"-I{include}".encode(),
    ]
    source = _source().encode()
    version = (
        cccl.version,
        distribution("nvidia-cuda-nvrtc").version,
        tuple(map(int, nvrtc.nvrtcVersion()[1:])),
    )
    return cached(
        arch,
        source,
        options,
        version,
        _trace.get() or (lambda msg: print(msg, flush=True)),
    )


def _compile(arch, source, options):
    from cuda.bindings import nvrtc

    prog = _ok(nvrtc.nvrtcCreateProgram(source, b"wt.cu", 0, [], []))
    try:
        (result,) = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(result):
            log = b" " * _ok(nvrtc.nvrtcGetProgramLogSize(prog))
            _ok(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(
                f"NVRTC sm_{arch} compilation failed ({result!r}): {log.decode(errors='replace')}"
            )
        size = _ok(nvrtc.nvrtcGetCUBINSize(prog), "nvrtcGetCUBINSize")
        if not size:
            raise RuntimeError(f"NVRTC produced an empty sm_{arch} image")
        data = bytes(size)
        _ok(nvrtc.nvrtcGetCUBIN(prog, data), "nvrtcGetCUBIN")
        return data
    finally:
        _ok(nvrtc.nvrtcDestroyProgram(prog))


@cache
def _gpu(device):
    import torch
    from cuda.bindings import driver

    report("CUDA 피처 테이블 생성 및 복사")
    tables = [torch.from_numpy(x).to(device) for x in targets()]
    major, minor = torch.cuda.get_device_capability(device)
    arch = major * 10 + minor
    image = compile_cubin(arch)
    report(f"CUDA 모듈 로드  sm_{arch}")
    module = _ok(
        driver.cuModuleLoadData(image), f"cuModuleLoadData(sm_{arch}, cuda:{device})"
    )
    functions = {
        name: _ok(
            driver.cuModuleGetFunction(module, name.encode()),
            f"cuModuleGetFunction({name})",
        )
        for name in NAMES
    }
    return tables, functions


def _output_views(buffer, n, total, lanes):
    """Kernel outputs and the two physical score quotes share one transfer.

    Order from wide to narrow so even batches of odd length are aligned.
    The 34 x 105 future scratch table stays on the device.
    """
    import torch

    shapes = (
        (torch.int64, (n, 22)),
        (torch.int64, (n, 34, 2)),
        (torch.int16, (n, 634)),
        (torch.int8, (total, 35, 9)),
        (torch.uint8, (lanes, 5, 34)),
    )
    offset = 0
    views = []
    for dtype, shape in shapes:
        size = prod(shape) * dtype.itemsize
        views.append(buffer[offset : offset + size].view(dtype).view(shape))
        offset += size
    return views


def _output_bytes(n, total, lanes):
    return n * (8 * (22 + 34 * 2) + 2 * 634) + total * 35 * 9 + lanes * 5 * 34


# These CUDA functions take one additional nullable pointer. The ordinary
# exact-sized ABI passes nullptr. The fixed-capacity scheduler passes device
# extents instead. Keep this a pointer even on 64-bit platforms.
_MASKED = {
    "wt_local",
    "wt_finish",
    "wt_future",
    "wt_extra",
    "wt_tokens",
    "wu_discard",
    "wu_labels",
}


def _launcher():
    import torch
    from cuda.bindings import driver

    index = torch.cuda.current_device()
    tables, funcs = _gpu(index)
    stream = torch.cuda.current_stream().cuda_stream

    def launch(name, grid, *args, live=None):
        if callback := _trace.get():
            callback(f"CUDA 실행  {name}  {grid}블록")
        values = tuple(v if isinstance(v, int) else v.data_ptr() for v in args)
        types = tuple(
            ctypes.c_int if isinstance(v, int) else ctypes.c_void_p for v in args
        )
        if name in _MASKED:
            values += (0 if live is None else live.data_ptr(),)
            types += (ctypes.c_void_p,)
        elif live is not None:
            raise ValueError(f"{name} has no device extents argument")
        _ok(
            driver.cuLaunchKernel(
                funcs[name], grid, 1, 1, 32, 1, 1, 0, stream, (values, types), 0
            ),
            f"cuLaunchKernel({name}, grid={grid}, cuda:{index})",
        )

        if callback:
            torch.cuda.current_stream().synchronize()

    return tables, launch


def turn_batch(before, device, walls, *, repeat=None):
    """Rule-only batch. The WU feature cache never sees the hidden hands."""
    if (
        before.ndim != 2
        or before.shape[1] != 198
        or before.dtype != np.int32
        or not before.flags.c_contiguous
    ):
        raise ValueError("invalid WU turn batch")
    n = len(before)
    if walls.ndim != 2 or walls.shape[1] != 136 or getattr(walls, "itemsize", 0) != 4:
        raise ValueError("invalid private wall storage")
    if (
        np.any(before[:, 196:] < 0)
        or np.any(before[:, 196] >= len(walls))
        or np.any(before[:, 197] > 136)
        or np.any(before[:, 100] > 5)
        or np.any(before[:, 83] > 2)
        or np.any(
            before[:, 197]
            + np.where(
                before[:, 76] == 10,
                before[:, 100],
                np.where(before[:, 82] >= 0, before[:, 83] + 1, 0),
            )
            > 136
        )
    ):
        raise ValueError("invalid private wall access")
    if repeat is not None:
        if (
            repeat.ndim != 2
            or repeat.shape[1] != 2
            or repeat.dtype != np.int64
            or np.any(repeat < 0)
            or np.any(repeat[:, 0] >= n)
            or np.any(repeat[:, 1] >= len(walls))
        ):
            raise ValueError("invalid WU trial row")
        n = len(repeat)
    if device == "cpu":
        if repeat is not None:
            before = before[repeat[:, 0]]
            before[:, 196] = repeat[:, 1]
        after = np.zeros((n, 461), np.int32)
        fn = _module().wu_turns
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
        fn.restype = None
        fn(before.ctypes.data, after.ctypes.data, walls.ctypes.data, n)
        return after
    if device != "cuda" or not n:
        raise ValueError("expected a nonempty CUDA batch")
    import torch

    _, launch = _launcher()
    packed = torch.from_numpy(before).to(device, non_blocking=True)
    if repeat is not None:
        ids = torch.from_numpy(repeat).to(device, non_blocking=True)
        packed = packed.index_select(0, ids[:, 0])
        packed[:, 196].copy_(ids[:, 1])
    after = torch.zeros((n, 461), dtype=torch.int32, device=device)
    launch(
        "wu_turns",
        n,
        packed,
        after,
        walls,
        n,
    )
    return after.cpu().numpy()


@latency.timed("kernel")
def run(
    rows,
    n,
    device,
    history,
    discard=None,
    *,
    layout=None,
    targets_out=None,
    deferred=False,
):
    """The first n rows are 3k+1 continuations. Others need only Mikiri."""
    total = len(rows)
    resident = (
        device == "cuda" and discard is not None and hasattr(discard, "view_device")
    )
    if resident:
        import torch

        if (
            rows.shape != (total, 115)
            or rows.dtype != torch.int32
            or history.dtype != torch.int64
            or history.shape != (discard.lanes, 5 + discard.stride)
            or rows.device != discard.view_device.device
            or history.device != rows.device
            or not rows.is_contiguous()
            or not history.is_contiguous()
            or not 0 < n <= total
        ):
            raise ValueError("invalid resident WT layout")
    else:
        if (
            history.ndim != 2
            or history.shape[1] < 5
            or history.dtype != np.int64
            or not history.flags.c_contiguous
            or rows.shape != (total, 115)
            or rows.dtype != np.int32
            or not rows.flags.c_contiguous
            or not 0 < n <= total
        ):
            raise ValueError("invalid WT kernel inputs")
        lanes = len(history)
        if (
            np.any((rows[:, :68] < 0) | (rows[:, :68] > 4))
            or np.any((rows[:, 68:70] < 0) | (rows[:, 68:70] > 3))
            or np.any((rows[:, 73] < 0) | (rows[:, 73] > 4))
            or np.any((rows[:, 79:113] < 0) | (rows[:, 79:113] > 4))
            or np.any((rows[:, 113] < 0) | (rows[:, 113] >= lanes))
            or np.any((rows[:, 114] < -1) | (rows[:, 114] > 33))
            or np.any(rows[:, :34].sum(1) != rows[:, 72])
            or np.any(
                rows[:, 72] + 3 * rows[:, 73] != np.where(np.arange(total) < n, 13, 14)
            )
        ):
            raise ValueError("invalid WT hand size, wind or tile count")
    lanes, stride = history.shape
    if device == "cpu":
        result = np.empty((n, 22), np.int64)
        draws = np.zeros((n, 34, 105), np.int64)
        extra = np.empty((total, 35, 9), np.int8)
        tokens = np.zeros((n, 634), np.int16)
        safety = np.empty((lanes, 5, 34), np.uint8)
        args = (rows, *targets(), result, draws, extra, tokens, history, safety)
        if _host()(*(x.ctypes.data for x in args), n, total, stride, lanes):
            raise ValueError("invalid WT structural input")
        if deferred:

            def finish_cpu():
                discard.cpu(_module(), rows, safety, tokens, extra)
                if targets_out is not None:
                    targets_out.prepare(layout, safety, result, draws)

            return finish_cpu
        if discard is not None:
            discard.cpu(_module(), rows, safety, tokens, extra)
            if targets_out is not None:
                targets_out.prepare(layout, safety, result, draws)
        return result, draws[:, :, 103:105], (extra, tokens, safety)
    if device != "cuda":
        raise ValueError(device)
    import torch

    tables, launch = _launcher()
    timer = latency.current()
    profile = timer is not None and timer.phase is not None
    if profile:
        timer.mark(tables[0])
    hands = rows if resident else torch.from_numpy(rows).to(device, non_blocking=True)
    events = (
        history if resident else torch.from_numpy(history).to(device, non_blocking=True)
    )
    if profile:
        timer.mark(hands, "feature_upload")
    groups = torch.empty((n, 4, 10, 5), dtype=torch.int64, device=device)
    buffer = torch.empty(
        _output_bytes(n, total, lanes), device=device, dtype=torch.uint8
    )
    result, quotes, tokens, extra, safety = _output_views(buffer, n, total, lanes)
    tokens.zero_()
    draws = torch.zeros((n, 34, 105), dtype=torch.int64, device=device)
    launch("wt_local", n * 40, hands, *tables, groups)
    launch("wt_finish", (n + 31) // 32, hands, groups, result, n)
    launch("wt_future", n, hands, result, draws)
    launch("wt_extra", (total + 31) // 32, hands, extra, total)
    if profile:
        timer.mark(hands, "shape_kernel")
    launch("wt_safety", (lanes + 31) // 32, events, safety, stride, lanes)
    launch("wt_tokens", (n + 31) // 32, hands, safety, result, extra, draws, tokens, n)
    if discard is not None:
        if profile:
            timer.mark(hands, "token_kernel")
        discard.cuda(launch, hands, safety, tokens, extra)
    quotes.copy_(draws[:, :, 103:105])
    if profile:
        timer.mark(hands, "wu_assembly" if discard is not None else "token_kernel")
    if targets_out is not None:
        targets_out.prepare(layout, safety, result, draws)
    if deferred:
        if not resident:
            raise ValueError("WU input prefetch requires resident lanes")
        handles = discard.start_archive(deferred=True)

        def finish_cuda():
            handles()
            discard.pricing.cuda(launch, discard, hands, safety, tokens, extra)
            discard.finish_archive()

        return finish_cuda
    sizes = n, total, lanes
    if discard is not None:
        valid = discard.start_archive()
        discard.pricing.cuda(launch, discard, hands, safety, tokens, extra)
        if valid.all() or resident:
            discard.finish_archive()
            if profile:
                timer.mark(hands, "feature_download")
            # Every observation is already complete. No host reductions are read.
            return None, None, (None, None, None)
        if valid.any():
            buffer, sizes = discard.compact(
                rows, n, (result, quotes, tokens, extra, safety), valid
            )
    host = buffer.cpu()
    if discard is not None:
        discard.finish_archive()
    if profile:
        timer.native["reduction_bytes"] += host.numel() * host.element_size()
        timer.mark(hands, "feature_download")
    result, quotes, tokens, extra, safety = _output_views(host, *sizes)
    return (
        result.numpy(),
        quotes.numpy(),
        (extra.numpy(), tokens.numpy(), safety.numpy()),
    )
