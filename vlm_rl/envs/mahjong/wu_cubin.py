"""Cross-process NVRTC cache. Only complete, checksum-verified device images are used."""

import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def cache_dir():
    checkout = Path(__file__).resolve().parents[3]
    default = (
        checkout / ".cache" / f"wu-cubin-{os.getuid()}"
        if (checkout / "scripts/mahjong_wu.sh").is_file()
        else Path(tempfile.gettempdir()) / f"vlm-rl-wu-{os.getuid()}"
    )
    path = Path(os.getenv("WU_CUBIN_CACHE") or default).absolute()
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    meta = path.lstat()
    if (
        not stat.S_ISDIR(meta.st_mode)
        or meta.st_uid != os.getuid()
        or meta.st_mode & 0o022
    ):
        raise PermissionError(
            f"Set WU_CUBIN_CACHE to a private writable directory: {path}"
        )
    return path


def _read(path):
    try:
        blob = path.read_bytes()
    except FileNotFoundError:
        return None
    data = blob[32:]
    if data.startswith(b"\x7fELF") and hashlib.sha256(data).digest() == blob[:32]:
        return data
    return None


def _build(arch, source, options, folder, progress, timeout):
    # A Python heartbeat thread cannot run if NVRTC holds the interpreter
    # lock. Use a fresh process, without forking the parent's CUDA context.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        (work / "input.cu").write_bytes(source)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(arch),
            str(work),
            *(arg.decode() for arg in options),
        ]
        with subprocess.Popen(cmd) as child:
            started = time.monotonic()
            try:
                while True:
                    try:
                        code = child.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        elapsed = time.monotonic() - started
                        progress(f"PID {child.pid}  {elapsed:.0f}s")
                        if elapsed >= timeout:
                            raise TimeoutError(
                                f"NVRTC sm_{arch} exceeded {timeout}s. Check CPU/RAM or WU_NVRTC_TIMEOUT"
                            )
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            if code:
                raise RuntimeError(
                    f"NVRTC sm_{arch} compiler exited {code}. See compiler log above."
                )
        return (work / "image").read_bytes()


# The original CPU bootstrap pins this toolchain. Look up its exact key
# before importing any node-local compiler, including on offline GPU nodes.
CPU_BUILD = ("13.0.85", "13.0.88", (13, 0))


def _image_path(folder, arch, source, options, version):
    flags = [x for x in options if not x.startswith(b"-I")]
    key = hashlib.sha256(
        b"\0".join([source, str(arch).encode(), str(version).encode(), *flags])
    ).hexdigest()
    return folder / f"sm{arch}-{key}.cubin"


def _receipt(folder, arch, source, options):
    # A cache can contain many revisions. Look up this source and these
    # compiler flags only. Never use a filename supplied by another node.
    return _image_path(folder, arch, source, options, "wu-precompile-v1").with_suffix(
        ".build.json"
    )


def _publish(receipt, version, image):
    record = {"compiler": version, "sha256": hashlib.sha256(image).hexdigest()}
    with tempfile.NamedTemporaryFile("w", dir=receipt.parent, delete=False) as out:
        json.dump(record, out)
    os.replace(out.name, receipt)


def _published(receipt, arch, source, options):
    try:
        record = json.loads(receipt.read_text())
        cccl, nvrtc, runtime = record["compiler"]
        version = (cccl, nvrtc, tuple(runtime))
        path = _image_path(receipt.parent, arch, source, options, version)
        image = _read(path)
        if image is not None and hashlib.sha256(image).hexdigest() == record["sha256"]:
            return path, image
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        pass
    return None


def _missing(path, arch, version):
    folder = path.parent
    candidates = sorted(folder.glob("sm*.cubin"))
    if path.exists():
        reason = "file is truncated, damaged or not a verified WU binary"
    elif any(p.name.startswith(f"sm{arch}-") for p in candidates):
        reason = "different kernel source, build options or compiler key"
    elif candidates:
        reason = f"no image for sm_{arch} in this cache"
    else:
        reason = "empty cache on this node. Check the shared mount and WU_CUBIN_CACHE on both nodes"
    names = ", ".join(p.name for p in candidates[:4]) or "(none)"
    return RuntimeError(
        f"No verified CUDA image at {path}. {reason}. "
        f"Expected build {version}, visible files: {names}. "
        f"Run bash scripts/mahjong_wu.sh precompile --arch {arch} in the shared checkout "
        "or launch without WU_CUBIN_REQUIRED=1 to allow a local build."
    )


def cached(arch, source, options, version, report):
    folder = cache_dir()
    path = _image_path(folder, arch, source, options, version)
    timeout = int(os.environ.get("WU_NVRTC_TIMEOUT", "900"))
    started = time.monotonic()

    def progress(text):
        report(f"CUDA 커널 컴파일  NVRTC sm_{arch}  {text}")

    with path.with_suffix(".lock").open("a") as lock:
        notified = -10
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                elapsed = time.monotonic() - started
                if elapsed - notified >= 10:
                    progress(f"다른 프로세스의 컴파일 대기 {elapsed:.0f}s")
                    notified = elapsed
                if elapsed >= timeout:
                    raise TimeoutError(f"Timed out waiting for {path}")
                time.sleep(0.25)
        data = _read(path)
        if data is not None:
            progress("캐시 재사용")
            return data
        if os.getenv("WU_CUBIN_REQUIRED") == "1":
            raise _missing(path, arch, version)
        progress("시작")
        data = _build(arch, source, options, folder, progress, timeout)
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError("Invalid NVRTC image")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(hashlib.sha256(data).digest())
            f.write(data)
        os.replace(f.name, path)
        progress(f"완료 {time.monotonic() - started:.1f}s  {len(data):,} bytes")
        return data


ROOT = Path(__file__).with_name("native")
DP = ROOT / "mikiri" / "riichi" / "dp_distance"
KERNEL = ROOT / "wt_features.cpp"


def _source():
    # Use the same extended Mikiri DP with libcudacxx in place of host STL.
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
        .replace(
            '#include "wu_draw_prices.hpp"', (ROOT / "wu_draw_prices.hpp").read_text()
        )
        .replace('#include "wu_wall.hpp"', (ROOT / "wu_wall.hpp").read_text())
        .replace('#include "wu_resident.hpp"', (ROOT / "wu_resident.hpp").read_text())
        .replace('#include "wu_link.hpp"', (ROOT / "wu_link.hpp").read_text())
        .replace('#include "wu_select.hpp"', (ROOT / "wu_select.hpp").read_text())
        .replace('#include "wu_special.hpp"', (ROOT / "wu_special.hpp").read_text())
        .replace('#include "wu_jobs.hpp"', (ROOT / "wu_jobs.hpp").read_text())
        .replace('#include "wu_inputs.hpp"', (ROOT / "wu_inputs.hpp").read_text())
        .replace('#include "wu_table.hpp"', (ROOT / "wu_table.hpp").read_text())
    )


def _ok(result, operation="NVRTC"):
    status, *out = result
    if int(status):
        raise RuntimeError(
            f"WT CUDA kernel failure in {operation}: {status!r} (code {int(status)})"
        )
    return out[0] if out else None


def compile_cubin(arch, report=None, *, publish=False, suffix=b""):
    """Build native code for this GPU. Avoid a driver-side PTX JIT/version dependency."""
    from importlib.metadata import PackageNotFoundError, distribution

    report = report or (lambda msg: print(msg, flush=True))
    options = [
        b"--std=c++17",
        b"--device-as-default-execution-space",
        f"--gpu-architecture=sm_{arch}".encode(),
    ]
    source = _source().encode() + suffix
    folder = cache_dir()
    receipt = _receipt(folder, arch, source, options)
    pinned = _image_path(folder, arch, source, options, CPU_BUILD)
    data = _read(pinned)
    if data is not None:
        if publish:
            _publish(receipt, CPU_BUILD, data)
        report(f"CUDA 커널 컴파일  NVRTC sm_{arch}  CPU 빌드 캐시 재사용  {pinned}")
        return data
    built = _published(receipt, arch, source, options)
    if built is not None:
        path, data = built
        report(f"CUDA 커널 컴파일  NVRTC sm_{arch}  빌드 기록 대조 후 재사용  {path}")
        return data
    try:
        from cuda.bindings import nvrtc

        cccl = distribution("nvidia-cuda-cccl")
        nvrtc_package = distribution("nvidia-cuda-nvrtc")
    except (ImportError, PackageNotFoundError) as exc:
        if os.getenv("WU_CUBIN_REQUIRED") == "1":
            raise _missing(pinned, arch, CPU_BUILD) from exc
        raise
    include = Path(cccl.locate_file("nvidia/cu13/include"))
    options.extend([f"-I{include}/cccl".encode(), f"-I{include}".encode()])
    version = (
        cccl.version,
        nvrtc_package.version,
        tuple(map(int, nvrtc.nvrtcVersion()[1:])),
    )
    report(
        f"CUDA 커널 컴파일  NVRTC sm_{arch}  {version}  {_image_path(cache_dir(), arch, source, options, version)}"
    )
    data = cached(arch, source, options, version, report)
    if publish:
        _publish(receipt, version, data)
        report(f"공유용 빌드 기록  {receipt}")
    return data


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


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arch", type=int, default=90, help="90 for H100, 86 for RTX 3080 Ti"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="fail on a cache miss without running NVRTC",
    )
    args = parser.parse_args()
    if not 50 <= args.arch <= 999:
        parser.error("expected a numeric architecture, e.g. --arch 90")
    if args.check_only:
        os.environ["WU_CUBIN_REQUIRED"] = "1"

    print(
        f"WU sm_{args.arch}  uid={os.getuid()}  cache {cache_dir().resolve()}",
        flush=True,
    )
    start = time.monotonic()
    image = compile_cubin(args.arch, publish=not args.check_only)
    print(
        f"READY sm_{args.arch}  {len(image):,} bytes  {time.monotonic() - start:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        output = Path(sys.argv[3])
        data = _compile(
            int(sys.argv[2]),
            (output / "input.cu").read_bytes(),
            [arg.encode() for arg in sys.argv[4:]],
        )
        (output / "image").write_bytes(data)
    else:
        main()
