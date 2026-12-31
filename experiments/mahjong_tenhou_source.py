"""Pinned Houou XML archive. Local mirrors and read-only yearly SQLite files work offline."""

import contextlib
import hashlib
import re
import shutil
import sqlite3
import subprocess
import tarfile
from pathlib import Path
from urllib.request import urlopen

from experiments.rollout_pool import lock
from experiments.run_storage import atomic, digest

ARCHIVE = "tenhou-original-xml.tar.zst"
REVISION = "6450bb584cef43ede3b514df48e301a832c6818b"
URL = f"https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai/resolve/{REVISION}/{ARCHIVE}"
SHA256 = "f01091a219b31e73d67eac2b14a1039af7411e31075569cbfbde67eaa02fd151"
SIZE = 18_634_638_587
YEARS = tuple(range(2009, 2026))


def download(target):
    """Keep partial transfers. Never append a complete HTTP 200 to a range."""
    dest = target.with_suffix(".part")
    print(f"천봉 4인 동남전 원본 다운로드  {target}  {SIZE / 1e9:.1f} GB", flush=True)
    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(dest), URL],
            check=True,
        )
    else:
        with urlopen(URL, timeout=120) as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst, 2**20)
    if dest.stat().st_size != SIZE or digest(dest) != SHA256:
        raise ValueError(f"천봉 원본 SHA-256 불일치  {dest}")
    dest.rename(target)


@contextlib.contextmanager
def decompress(path):
    try:
        import zstandard
    except ImportError:
        if not shutil.which("zstd"):
            raise RuntimeError("zstd 또는 Python zstandard 설치 필요") from None
        with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as p:
            try:
                yield p.stdout
            finally:
                p.stdout.close()
                if p.poll() is None:
                    p.terminate()
    else:
        with (
            path.open("rb") as src,
            zstandard.ZstdDecompressor().stream_reader(src) as f,
        ):
            yield f


def prepare(data, cache, years):
    if data and data.is_file() and data.suffix in (".db", ".sqlite"):
        return [data.resolve()]
    cache.mkdir(parents=True, exist_ok=True)
    files = [cache / f"{year}.db" for year in sorted(set(years), reverse=True)]
    with lock(cache / "extract.lock"):
        todo = {p for p in files if not p.is_file()}
        if not todo:
            return files
        archive = (
            cache / ARCHIVE
            if data is None
            else data / ARCHIVE
            if data.is_dir()
            else data
        )
        if data is None and not archive.exists():
            download(archive)
        elif archive.stat().st_size != SIZE or digest(archive) != SHA256:
            raise ValueError(f"천봉 원본 SHA-256 불일치  {archive}")
        with (
            decompress(archive) as stream,
            tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar,
        ):
            for item in tar:
                if not item.isfile():
                    continue
                target = cache / Path(item.name).name
                if target not in todo:
                    continue
                print(f"천봉 DB 추출  {target}", flush=True)
                with atomic(target) as dst:
                    shutil.copyfileobj(tar.extractfile(item), dst, 2**20)
                todo.remove(target)
                if not todo:
                    break
        if todo:
            raise ValueError(f"천봉 DB 누락  {todo}")
    return files


def connect(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("pragma trusted_schema=off")
    return db


def table(db):
    if db.execute(
        "select 1 from sqlite_master where type='table' and name='logs'"
    ).fetchone():
        return "logs"
    return "matches"


def split(files, limit, validation, seed):
    """Reserve a stable validation split by match ID, independent of train size."""
    train, valid = [], []
    for index, path in enumerate(files):
        with contextlib.closing(connect(path)) as db:
            name = table(db)
            where = "status='xml'" if name == "matches" else "length(log)>0"
            rows = db.execute(
                f"select id from {name} where {where} and substr(id,14,4)='00a9' order by id desc"
            )
            for (key,) in rows:
                if not re.fullmatch(r"\d{10}gm-00a9-\w{4}-\w{8}", key):
                    continue
                # Keep the holdout invariant across optimizer seeds.
                hold = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10 == 0
                if hold and len(valid) < validation:
                    valid.append((index, key))
                if not hold and (not limit or len(train) < limit):
                    train.append((index, key))
                if limit and len(train) == limit and len(valid) == validation:
                    break
        if limit and len(train) == limit and len(valid) == validation:
            break
    if not valid or not train:
        raise ValueError("학습·검증 기보 부족")
    import random

    random.Random(seed).shuffle(train)
    return train, valid


def fetch(db, name, key):
    return db.execute(f"select log from {name} where id=?", (key,)).fetchone()[0]
