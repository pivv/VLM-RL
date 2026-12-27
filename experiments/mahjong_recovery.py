"""Commit WT at update boundaries. League files keep their original cadence."""

import hashlib
import json
import time
from pathlib import Path

import torch

from experiments import mahjong_replay_pages
from experiments.run_storage import atomic, digest, write_json


def _file(out, name):
    if Path(name).name != name:
        raise ValueError("expected a local run file")
    return out / name


class _CheckpointWriter:
    """Hash the same bytes passed to the atomic stream, in write order."""

    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()
        self.hash_seconds = 0.0

    def write(self, data):
        count = self.stream.write(data)
        if count != len(data):
            raise OSError("incomplete checkpoint write")
        t = time.perf_counter()
        self.hash.update(data)
        self.hash_seconds += time.perf_counter() - t
        return count

    def flush(self):
        self.stream.flush()


def commit(out, state, league, *, before_publish=None):
    """Keep the last two recovery points, plus every regular league snapshot."""
    step = state["iteration"]
    state = dict(state)
    active = state.get("self_grp", {}).get("active")
    if active:
        data = _file(out, active["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != active["sha256"]:
            raise ValueError("active GRP does not match its checkpoint")
        state["grp_file"] = data
    if state["config"]["device"] == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    name = f"step-{step:04}.pt" if league else f"recovery-{step:04}.pt"
    path = out / name
    started = time.perf_counter()
    with atomic(path) as f:
        writer = _CheckpointWriter(f)
        torch.save(state, writer)
    saved = time.perf_counter()
    manifest = out / f"commit-{step:04}.json"
    sha = writer.hash.hexdigest()
    if before_publish:
        before_publish(
            {
                "checkpoint_write_seconds": saved - started - writer.hash_seconds,
                "checkpoint_hash_seconds": writer.hash_seconds,
                "checkpoint_mib": path.stat().st_size / 2**20,
            }
        )
    write_json(manifest, {"step": step, "file": name, "sha256": sha})
    # Recovery-only snapshots never become league opponents.
    for old in out.glob("recovery-*.pt"):
        number = int(old.stem.split("-")[1])
        if number < step - 1:
            (out / f"commit-{number:04}.json").unlink(missing_ok=True)
            old.unlink(missing_ok=True)


def recover(out):
    manifests = sorted(
        (p for p in out.glob("commit-*.json") if p.stem[7:].isdigit()),
        reverse=True,
        key=lambda p: int(p.stem[7:]),
    )
    for manifest in manifests:
        try:
            row = json.loads(manifest.read_bytes())
            path = _file(out, row["file"])
            if digest(path) != row["sha256"]:
                raise ValueError("digest mismatch")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            # A committed replay and its network must roll back as one unit.
            list(mahjong_replay_pages.files(saved.get("aux_replay", {}), out))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Skipping {manifest.name} ({exc})", flush=True)
            continue
        step = saved["iteration"]
        if step != row["step"] or step != int(manifest.stem[7:]):
            raise ValueError("wrong recovery iteration")
        if saved["config"].get("league_size"):
            for i in range(
                saved["config"]["save_every"], step + 1, saved["config"]["save_every"]
            ):
                entry = json.loads((out / f"commit-{i:04}.json").read_bytes())
                if (
                    entry["file"] != f"step-{i:04}.pt"
                    or digest(out / entry["file"]) != entry["sha256"]
                ):
                    raise ValueError(f"corrupt league checkpoint at {i}")
        active = saved.get("self_grp", {}).get("active")
        if active:
            data = saved.pop("grp_file")
            if hashlib.sha256(data).hexdigest() != active["sha256"]:
                raise ValueError("embedded GRP digest mismatch")
            target = _file(out, active["file"])
            if not target.exists() or digest(target) != active["sha256"]:
                with atomic(target) as f:
                    f.write(data)
        return saved
    raise ValueError("no intact checkpoint available. Refusing to reset the run")


def truncate_metrics(path, begin):
    """Drop speculative rows, including a last partial JSON or UTF-8 line."""
    if not path.exists():
        return 0.0
    elapsed = 0.0
    with path.open("rb") as src, atomic(path) as dst:
        for line in src:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["iteration"] < begin:
                elapsed = row["seconds"]
                dst.write(line)
    return elapsed
