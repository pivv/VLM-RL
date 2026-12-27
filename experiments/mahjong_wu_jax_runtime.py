"""Find the CUDA benchmark dependencies across nodes without importing JAX into WU."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REQUIREMENTS = "scripts/mahjong_jax_requirements.txt"
HERE = f"{sys.version_info.major}.{sys.version_info.minor}"
CHECK = """
import sys
from importlib.metadata import version
import jax, jaxlib, mahjax, flax, optax, omegaconf, pydantic
from flax.training.train_state import TrainState
from mahjax.wrappers.auto_reset_wrapper import auto_reset
for name in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "mahjax", "flax", "optax", "omegaconf", "pydantic"):
    v = version(name)
    if name.startswith("jax") and v != "0.6.2" or name == "mahjax" and v != "0.4.1":
        raise RuntimeError(f"Incompatible {name} {v}")
    print(name, v, end="  ")
if sys.argv[1] != "0":
    devices = jax.local_devices()
    if len(devices) != int(sys.argv[1]) or any(d.platform != "gpu" for d in devices):
        raise RuntimeError(f"Unexpected JAX devices {devices}")
    print([d.device_kind for d in devices], end="")
print()
"""


def root():
    return Path(os.environ.get("MAHJONG_JAX_VENV", "runs/mahjax-cuda"))


def locations(version):
    return (
        root() / "packages" / f"python{version}",
        root() / "lib" / f"python{version}" / "site-packages",
    )


def interpreters():
    # A shared venv's bin/python link can be dangling or resolve to a different
    # minor Python version on the worker. Only use a matching native ABI.
    candidates = [
        os.environ.get("WU_JAX_PYTHON"),
        root() / "bin/python",
        sys.executable,
        ".venv-cuda/bin/python",
        ".venv/bin/python",
        "python3.12",
        "python3.11",
        "python3.13",
    ]
    seen = set()
    for py in candidates:
        if not py or not (exe := shutil.which(str(py))) or exe in seen:
            continue
        seen.add(exe)
        try:
            check = subprocess.run(
                [exe, "-IS", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if check.returncode == 0:
            yield exe, check.stdout.strip()


def environment(base, path):
    env = dict(base)
    env.pop("PYTHONHOME", None)
    # Neither the CPU arena's mahjax-deps nor a PyTorch venv should leak
    # numpy, jaxlib, or any of the CUDA libraries into the reference process.
    env.update(
        PYTHONPATH=str(path.resolve()),
        PYTHONNOUSERSITE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS="cuda",
    )
    return env


def validate(py, env, devices=0):
    probe = subprocess.run(
        [py, "-S", "-c", CHECK, str(devices)],
        env=env if devices else dict(env, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""),
        text=True,
        check=False,
        capture_output=True,
    )
    if probe.returncode:
        reason = (probe.stderr or probe.stdout).strip().splitlines()
        detail = [line for line in reason if "Error:" in line or "Exception:" in line]
        raise ValueError(
            "  ".join((detail or reason)[-3:])[:900] or f"exit {probe.returncode}"
        )
    print(probe.stdout.strip(), flush=True)


def resolve(env, version=None, devices=0):
    diagnostics = []
    for py, minor in interpreters():
        if version and version != minor:
            continue
        for path in locations(minor):
            if not (path / "jax/__init__.py").is_file():
                continue
            runtime = environment(env, path)
            try:
                validate(py, runtime)
            except ValueError as exc:
                diagnostics.append(f"{py}  {path}  {exc}")
                continue
            print(f"MahJax  Python {minor}  {py}  {path}", flush=True)
            if devices:
                validate(py, runtime, devices)
            return py, runtime
        diagnostics.append(f"{py}  Python {minor}")
    paths = [
        str(p.parent)
        for pattern in ("lib/python*/site-packages/jax", "packages/python*/jax")
        for p in root().glob(pattern)
    ]
    raise ValueError(
        f"MahJax 실행 환경을 찾지 못했습니다. {root()}  설치 위치 {paths or '없음'}\n"
        + "\n".join(diagnostics)
        + f"\n인터넷 연결 노드에서 bash scripts/mahjong_wu.sh compare-speed --prepare --python-version {version or HERE}"
    )


def prepare(version=None):
    """Stage an isolated wheel tree on the shared volume. Never mutate a live venv."""
    if version and not re.fullmatch(r"3\.(11|12|13)", version):
        raise ValueError("Expected --python-version 3.11, 3.12 or 3.13")
    try:
        resolve(os.environ, version)
        return
    except ValueError:
        pass
    version = version or HERE
    target, _ = locations(version)
    py = next((py for py, minor in interpreters() if minor == version), None)
    if not py and (target / ".wu-installed").is_file():
        print(f"{target} 준비됨. GPU 노드에서 --check-only로 확인하세요.")
        return
    if target.exists():
        raise ValueError(
            f"기존 설치를 확인하세요. {target}  다른 경로는 MAHJONG_JAX_VENV로 지정하세요."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"MahJax Python {version} 패키지 준비  {target}", flush=True)
    pip = [sys.executable, "-m", "pip"]
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "site"
        flags = []
        if version != HERE:
            # OmegaConf needs a pure Python package published only as source.
            subprocess.run(
                [
                    *pip,
                    "wheel",
                    "--no-deps",
                    "--wheel-dir",
                    tmp,
                    "antlr4-python3-runtime==4.9.3",
                ],
                check=True,
            )
            flags = [
                "--only-binary=:all:",
                "--python-version",
                version,
                "--find-links",
                tmp,
            ]
        subprocess.run(
            [
                *pip,
                "install",
                "--target",
                str(stage),
                "--ignore-installed",
                "--no-compile",
                "--no-warn-conflicts",
                *flags,
                "-r",
                REQUIREMENTS,
            ],
            check=True,
        )
        if py:
            validate(py, environment(os.environ, stage))
        else:
            print(
                f"현재 노드에 Python {version} 없음. GPU 노드에서 --check-only로 확인하세요."
            )
        (stage / ".wu-installed").touch()
        stage.rename(target)
