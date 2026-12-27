"""Cross-process NVRTC cache. Only complete, checksum-verified device images are used."""

import fcntl
import hashlib
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def cache_dir():
    path = Path(
        os.getenv("WU_CUBIN_CACHE")
        or Path(tempfile.gettempdir()) / f"vlm-rl-wu-{os.getuid()}"
    )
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
            "-m",
            "vlm_rl.envs.mahjong.wu_cubin",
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


def cached(arch, source, options, version, report):
    folder = cache_dir()
    # The compiler and CCCL versions are in the key. Different mounts of
    # exactly those packages on build and training nodes are interchangeable.
    flags = [x for x in options if not x.startswith(b"-I")]
    key = hashlib.sha256(
        b"\0".join([source, str(arch).encode(), str(version).encode(), *flags])
    ).hexdigest()
    path = folder / f"sm{arch}-{key}.cubin"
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
            raise RuntimeError(
                f"No verified CUDA image at {path}. Run bash scripts/mahjong_wu.sh precompile --arch {arch} with matching sources, CCCL and NVRTC."
            )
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


if __name__ == "__main__":
    from .wt_kernels import _compile

    output = Path(sys.argv[2])
    data = _compile(
        int(sys.argv[1]),
        (output / "input.cu").read_bytes(),
        [arg.encode() for arg in sys.argv[3:]],
    )
    (output / "image").write_bytes(data)
