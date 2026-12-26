"""Immutable, run-local pages for the large predictor replay.

Only an updated page needs writing. The ordered hashes are part of the committed
training state, so a crash cannot change the data seen by an older checkpoint.
"""

import hashlib
import io
import re

import numpy as np
import torch

from experiments.run_storage import atomic, digest

PAGE_SIZE = 32_768


def save(replay, out):
    folder = out / "replay"
    folder.mkdir(exist_ok=True)
    hashes = []
    for start in range(0, len(replay.rows), PAGE_SIZE):
        page = start // PAGE_SIZE
        if page not in replay.pages:
            rows = replay.rows[start : start + PAGE_SIZE]
            ix = slice(start, start + len(rows))
            names, codes = np.unique(replay.strata[ix], return_inverse=True)
            block = {
                "lengths": torch.tensor(list(map(len, rows)), dtype=torch.int32),
                "data": torch.frombuffer(bytearray().join(rows), dtype=torch.uint8),
                "names": names.tolist(),
                "codes": torch.from_numpy(codes.astype(np.uint8)),
                "mass": torch.from_numpy(replay.mass[ix].copy()),
                "prism": torch.from_numpy(replay.prism[ix].copy()),
                "generations": torch.from_numpy(replay.generations[ix].copy()),
                "stages": torch.from_numpy(replay.stages[ix].copy()),
                "uncertain": torch.from_numpy(replay.uncertain_ron[ix].copy()),
            }
            buf = io.BytesIO()
            torch.save(block, buf)
            sha = hashlib.sha256(buf.getbuffer()).hexdigest()
            with atomic(folder / f"{sha}.pt") as stream:
                stream.write(buf.getbuffer())
            replay.pages[page] = sha
        hashes.append(replay.pages[page])
    return {"pages": hashes, "size": len(replay.rows)}


def files(state, out):
    for sha in state.get("pages", ()):
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("invalid predictor replay page")
        path = out / "replay" / f"{sha}.pt"
        if digest(path) != sha:
            raise ValueError(f"corrupt predictor replay {path.name}")
        yield path


def blocks(state, out):
    size = 0
    for path in files(state, out):
        part = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if len(part["lengths"]) != min(PAGE_SIZE, state["size"] - size):
            raise ValueError("bad predictor replay page size")
        size += len(part["lengths"])
        yield part
    if size != state["size"] or size > state["capacity"]:
        raise ValueError("incomplete predictor replay")


def restore(replay, state, out):
    for i, part in enumerate(blocks(state, out)):
        data = part["data"].numpy()
        start = len(replay.rows)
        pos = 0
        for n in part["lengths"].tolist():
            replay.rows.append(data[pos : pos + n].tobytes())
            pos += n
        if pos != len(data):
            raise ValueError("bad predictor replay lengths")
        ix = slice(start, len(replay.rows))
        replay.strata[ix] = np.asarray(part["names"])[part["codes"].numpy()]
        replay.mass[ix] = part["mass"].numpy()
        replay.prism[ix] = part["prism"].numpy()
        replay.generations[ix] = part["generations"].numpy()
        replay.stages[ix] = part["stages"].numpy()
        replay.uncertain_ron[ix] = part["uncertain"].numpy()
        replay.pages[i] = state["pages"][i]
    replay.cursor = state["cursor"]


def packed_state(state, out):
    """Expose the original compact layout to offline replay analysis tools."""
    if not state.get("pages"):
        return state
    parts = list(blocks(state, out))
    return dict(
        state,
        packed=torch.cat([p["data"] for p in parts]),
        packed_lengths=torch.cat([p["lengths"] for p in parts]).long(),
    )
