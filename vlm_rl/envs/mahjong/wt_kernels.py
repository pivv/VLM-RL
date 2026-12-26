"""Integer WT kernels shared by a CPU compatibility runner and CUDA rollout."""

import ctypes
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import numpy as np

from . import latency

ROOT = Path(__file__).with_name("native")
DP = ROOT / "mikiri" / "riichi" / "dp_distance"
KERNEL = ROOT / "wt_features.cpp"
NAMES = ("wt_local", "wt_finish", "wt_extra", "wt_future")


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
def _host():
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
        fn = ctypes.CDLL(str(path)).wt_batch
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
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
        + KERNEL.read_text().replace(
            '#include "wt_preview.hpp"', (ROOT / "wt_preview.hpp").read_text()
        )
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

    report(f"CUDA 커널 컴파일  NVRTC sm_{arch}")
    include = Path(distribution("nvidia-cuda-cccl").locate_file("nvidia/cu13/include"))
    prog = _ok(nvrtc.nvrtcCreateProgram(_source().encode(), b"wt.cu", 0, [], []))
    options = [
        b"--std=c++17",
        b"--device-as-default-execution-space",
        f"--gpu-architecture=sm_{arch}".encode(),
        f"-I{include}/cccl".encode(),
        f"-I{include}".encode(),
    ]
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


def _future_to_host(draws, results):
    """Only tenpai and one-away hands have a nonempty 34 x 105 preview."""
    import torch

    active = np.flatnonzero((results[:, 1] >> 34) <= 2)
    shape = tuple(draws.shape)
    if not len(active):
        return np.broadcast_to(np.int64(0), shape)
    # Avoid an extra kernel and index transfer for small, mostly active batches.
    if len(active) * 2 >= len(draws) or len(draws) < 16:
        return draws.cpu().numpy()
    indices = torch.as_tensor(active, device=draws.device)
    out = np.zeros(shape, dtype=np.int64)
    out[active] = draws.index_select(0, indices).cpu().numpy()
    return out


@latency.timed("kernel")
def run(rows, n, device):
    """The first n rows are 3k+1 continuations. Others need only Mikiri."""
    total = len(rows)
    if (
        rows.shape != (total, 79)
        or rows.dtype != np.int32
        or not rows.flags.c_contiguous
        or not 0 < n <= total
    ):
        raise ValueError("invalid WT kernel inputs")
    if (
        np.any((rows[:, :68] < 0) | (rows[:, :68] > 4))
        or np.any((rows[:, 68:70] < 0) | (rows[:, 68:70] > 3))
        or np.any((rows[:, 73] < 0) | (rows[:, 73] > 4))
        or np.any(rows[:, :34].sum(1) != rows[:, 72])
        or np.any(
            rows[:, 72] + 3 * rows[:, 73] != np.where(np.arange(total) < n, 13, 14)
        )
    ):
        raise ValueError("invalid WT hand size, wind or tile count")
    if device == "cpu":
        result = np.empty((n, 22), np.int64)
        draws = np.zeros((n, 34, 105), np.int64)
        extra = np.empty((total, 35, 16), np.int8)
        args = (rows, *targets(), result, draws, extra)
        if _host()(*(x.ctypes.data for x in args), n, total):
            raise ValueError("invalid WT structural input")
        return result, draws, extra
    if device != "cuda":
        raise ValueError(device)
    import torch
    from cuda.bindings import driver

    index = torch.cuda.current_device()
    tables, funcs = _gpu(index)
    stream = torch.cuda.current_stream().cuda_stream

    def launch(name, grid, *args):
        if callback := _trace.get():
            callback(f"CUDA 실행  {name}  {grid}블록")
        values = tuple(v if isinstance(v, int) else v.data_ptr() for v in args)
        types = tuple(
            ctypes.c_int if isinstance(v, int) else ctypes.c_void_p for v in args
        )
        _ok(
            driver.cuLaunchKernel(
                funcs[name], grid, 1, 1, 32, 1, 1, 0, stream, (values, types), 0
            ),
            f"cuLaunchKernel({name}, grid={grid}, cuda:{index})",
        )

        if callback:
            torch.cuda.current_stream().synchronize()

    hands = torch.from_numpy(rows).to(device)
    groups = torch.empty((n, 4, 10, 5), dtype=torch.int64, device=device)
    result = torch.empty((n, 22), dtype=torch.int64, device=device)
    draws = torch.zeros((n, 34, 105), dtype=torch.int64, device=device)
    extra = torch.empty((total, 35, 16), dtype=torch.int8, device=device)
    launch("wt_local", n * 40, hands, *tables, groups)
    launch("wt_finish", (n + 31) // 32, hands, groups, result, n)
    launch("wt_future", n, hands, result, draws)
    launch("wt_extra", (total + 31) // 32, hands, extra, total)
    result = result.cpu().numpy()
    return result, _future_to_host(draws, result), extra.cpu().numpy()
