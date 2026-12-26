"""Durable writes on a POSIX experiment volume."""

import hashlib
import json
import os
from contextlib import contextmanager
from uuid import uuid4


@contextmanager
def atomic(path):
    """Publish after the file is complete, then persist the directory entry."""
    tmp = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    with atomic(path) as f:
        f.write(json.dumps(value).encode())
