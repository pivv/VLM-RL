"""Transfer only committed WU results. Review PCs need Python 3.11 and Git."""

import gzip
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.run_storage import digest, write_json

PREFIX = "results/wu/"
REQUIRED = {"model.pt", "config.json", "metrics.jsonl", "summary.json", "run.json"}
MANIFEST = "manifest.json"
RECENT_NORMAL_UPDATES = 10


def git(*args, cwd=None):
    # Preserve Linux JSONL bytes on a Windows handoff PC.
    return subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", *args], cwd=cwd, text=True
    ).strip()


def read(path):
    return json.loads(path.read_bytes())


def name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError("use letters, digits, hyphen and underscore for the run ID")
    return value


def latest(out):
    return max(
        (p for p in out.glob("commit-*.json") if p.stem[7:].isdigit()),
        key=lambda p: int(p.stem[7:]),
        default=None,
    )


def completed_after_failure(out, pointer):
    """A later commit and clean fleet exit supersede a stale launcher error."""
    if not pointer:
        return False
    try:
        failure = (out / "failed.json").stat().st_mtime_ns
        return (
            pointer.stat().st_mtime_ns > failure
            and (out / "complete").stat().st_mtime_ns > failure
        )
    except FileNotFoundError:
        return False


def open_log(log):
    return gzip.open(log, "rb") if log.suffix == ".gz" else log.open("rb")


def committed(log, step):
    """Metrics are appended before the checkpoint transaction commits."""
    rows = []
    if step:
        with open_log(log) as stream:
            for line in stream:
                row = json.loads(line)
                if row["iteration"] != len(rows) + 1 or not line.endswith(b"\n"):
                    raise ValueError(
                        f"incomplete or unordered metrics at {len(rows) + 1}"
                    )
                rows.append(row)
                if len(rows) == step:
                    break
    if len(rows) != step:
        raise ValueError(f"only {len(rows)} rows for committed step {step}")
    return rows


def normal_records(out, steps):
    """Decode only the selected records. PPO logs can contain large diagnostics."""
    log = out / "metrics.jsonl"
    if not log.exists():
        log = out / "metrics.jsonl.gz"
    rows = {}
    if steps and log.exists():
        last = max(steps)
        with open_log(log) as stream:
            for i, line in enumerate(stream, 1):
                if i in steps and line.endswith(b"\n"):
                    r = json.loads(line)
                    if r["iteration"] != i:
                        raise ValueError(f"일반 갱신 기록 순서 오류 {i}회")
                    if r["start"] == "normal" and not r.get("metrics_incomplete"):
                        rows[i] = r
                if i == last:
                    break
    return rows


def recent_normal(out, step, limit):
    """Read only the tail of committed updates in steady-state self-play."""
    first = max(1, step - limit + 1)
    rows = list(normal_records(out, range(first, step + 1)).values())
    if first > 1 and len(rows) < limit:
        # During the initial curriculum, practices and recovered rows can
        # separate the last few usable normal updates.
        earlier = normal_records(out, range(1, first))
        rows = list(earlier.values())[-(limit - len(rows)) :] + rows
    return rows


def prism_metrics(rows):
    """Sum distinct decisions before dividing. Epochs and alternate actions
    do not multiply the count of labelled roots in the original PPO paths.
    """
    rows = [r for r in rows if not r.get("metrics_incomplete")]
    keys = (
        "matches practice_rounds env_steps branch_steps branch_pairs branch_rollouts "
        "branch_extra_actions ppo_steps ppo_prism_pairs prism_rollin_rows rollin_nonzero_rows"
    )
    data = {k: sum(int(r.get(k, 0)) for r in rows) for k in keys.split()}
    n = data["ppo_steps"]
    extra = data["prism_rollin_rows"]
    nz = data["rollin_nonzero_rows"]
    roots = data["ppo_prism_pairs"]
    total = n + extra
    points = data["branch_pairs"]
    branches = data["branch_steps"]
    data.update(
        total_training_rows=total,
        prism_training_rows=roots + extra,
        rollin_zero_rows=extra - nz,
        prism_step_share=branches / max(1, branches + data["env_steps"]),
        prism_root_row_share=roots / max(1, n),
        prism_rollin_share=extra / max(1, total),
        prism_training_share=(roots + extra) / max(1, total),
        rollin_nonzero_share=nz / max(1, total),
        rollin_nonzero_rate=nz / max(1, extra),
        points_per_match=points / data["matches"]
        if data["matches"] and not data["practice_rounds"]
        else None,
        actions_per_point=(2 * points + data["branch_extra_actions"]) / points
        if points
        else None,
    )
    return data


def prism_text(p):
    return (
        f"PRISM 분기 스텝 {p['prism_step_share']:.2%}  "
        f"원본 {p['ppo_steps']:,}행 중 비교 {p['ppo_prism_pairs']:,}행 ({p['prism_root_row_share']:.2%})  "
        f"롤인 +{p['prism_rollin_rows']:,}행 ({p['prism_rollin_share']:.2%})  "
        f"비교 포함 {p['prism_training_rows']:,}/{p['total_training_rows']:,}행 ({p['prism_training_share']:.2%})  "
        f"롤인 중 정산 차이 있음 {p['rollin_nonzero_rows']:,}행 ({p['rollin_nonzero_rate']:.2%}, 전체 {p['rollin_nonzero_share']:.2%})"
    )


def totals(rows):
    keys = (
        "matches rounds practice_rounds seat_rounds wins dealt_in draw_seats tenpai "
        "env_steps branch_steps branch_pairs branch_alt_better branch_ties predictor_update"
    )
    counts = {k: sum(r.get(k, 0) for r in rows) for k in keys.split()}
    for metric, num, den in (
        ("win_rate", "wins", "seat_rounds"),
        ("deal_in_rate", "dealt_in", "seat_rounds"),
        ("draw_tenpai_rate", "tenpai", "draw_seats"),
    ):
        counts[metric] = counts[num] / counts[den] if counts[den] else None
    if any("prism_rollin_share" in r for r in rows):
        counts["prism"] = prism_metrics(rows)
    return counts


def summary(rows, updates):
    normal = [r for r in rows if r["start"] == "normal"]
    return {
        "step": len(rows),
        "updates": updates,
        "finished": len(rows) == updates,
        "seconds": rows[-1]["seconds"] if rows else 0,
        "all": totals(rows),
        "normal": totals(normal),
        "recent_normal": totals(normal[-RECENT_NORMAL_UPDATES:]),
        "practice": totals([r for r in rows if r["start"] != "normal"]),
        "last_grp": next(
            (r["grp_validation"] for r in reversed(rows) if r.get("grp_validation")),
            None,
        ),
    }


def verify(folder):
    if folder.is_symlink() or any(
        p.is_symlink() or not p.is_file() for p in folder.iterdir()
    ):
        raise ValueError("expected a flat review folder without links")
    manifest = read(folder / MANIFEST)
    name(manifest["id"])
    files = manifest["files"]
    if (
        manifest["format"] != "wu-1"
        or not REQUIRED - {"metrics.jsonl"}
        <= set(files)
        <= REQUIRED
        | {
            "grp.pt",
            "devices.jsonl",
            "curriculum.pt",
            "hanchan-102400.pt",
            "metrics.jsonl.gz",
            "arena.json",
        }
        or len({"metrics.jsonl", "metrics.jsonl.gz"} & set(files)) != 1
        or {p.name for p in folder.iterdir()} != set(files) | {MANIFEST}
    ):
        raise ValueError("unexpected review contents")
    for f, checksum in files.items():
        if (folder / f).stat().st_size >= 95 * 2**20 or digest(folder / f) != checksum:
            raise ValueError(f"review size or SHA-256 mismatch: {f}")
    step = manifest["step"]
    config = read(folder / "config.json")
    metrics = folder / (
        "metrics.jsonl.gz" if "metrics.jsonl.gz" in files else "metrics.jsonl"
    )
    expected = {filename for i, filename in snapshots(config).items() if i <= step}
    if not expected <= set(files):
        raise ValueError("missing WU milestone")
    run = read(folder / "run.json")
    if (
        len(run["schedule"]) != config["updates"]
        or not manifest["id"].endswith(f"-{step:04}")
        or not re.fullmatch("[0-9a-f]{40,64}", run["revision"])
    ):
        raise ValueError("inconsistent source or run metadata")
    rows = committed(metrics, step)
    with open_log(metrics) as stream:
        if sum(1 for _ in stream) != step:
            raise ValueError("unexpected extra metrics")
    if (
        not config.get("decision_tokens")
        or not 0 <= step <= config["updates"]
        or read(folder / "summary.json") != summary(rows, config["updates"])
    ):
        raise ValueError("WU metadata and metrics disagree")
    return manifest


def snapshots(cfg):
    if not cfg.get("wu_tables"):
        return {}
    from experiments.mahjong_wu_scale import milestones, plan_options

    return milestones(cfg["wu_tables"], cfg.get("wu_drills", 1), **plan_options(cfg))


def pack(out):
    import torch

    from experiments.mahjong_weights import export

    pointer = latest(out)
    if pointer is None:
        raise ValueError("no committed step")
    info = read(pointer)
    step = info["step"]
    checkpoint = out / info["file"]
    if (
        int(pointer.stem[7:]) != step
        or checkpoint.name != info["file"]
        or digest(checkpoint) != info["sha256"]
    ):
        raise ValueError("invalid checkpoint or checksum")
    run_id = name(f"{out.name}-{step:04}")
    parent = out / "review"
    parent.mkdir(exist_ok=True)
    target = parent / run_id
    if target.exists():
        if verify(target)["checkpoint"] != info["sha256"]:
            raise ValueError("a different result already exists here")
        return target
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = saved["config"]
    if not cfg.get("decision_tokens") or saved["iteration"] != step:
        raise ValueError("expected a WU checkpoint for this update")
    rows = committed(out / "metrics.jsonl", step)
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / run_id
        stage.mkdir()
        params = export(checkpoint, stage / "model.pt")
        for i, filename in snapshots(cfg).items():
            if i <= step and filename != "model.pt":
                shutil.copyfile(out / "models" / filename, stage / filename)
        if "grp_file" in saved:
            (stage / "grp.pt").write_bytes(saved["grp_file"])
            if digest(stage / "grp.pt") != saved["self_grp"]["active"]["sha256"]:
                raise ValueError("invalid GRP checkpoint")
        write_json(stage / "config.json", cfg)
        write_json(stage / "summary.json", summary(rows, cfg["updates"]))
        run = read(out / "run.json")
        from experiments.mahjong_wu_scale import collection_changed, from_config

        if cfg.get("wu_tables") and collection_changed(run, cfg):
            # A new collection plan may have been requested after this last
            # checkpoint. Export the schedule the checkpoint actually used.
            run.update(
                wu_packing=cfg.get("wu_packing", ""),
                wu_arena_align_from=cfg.get("wu_arena_align_from"),
                schedule=[j.task for j in from_config(cfg)],
            )
        write_json(stage / "run.json", run)
        if (out / "devices.jsonl").exists():
            with (
                (out / "devices.jsonl").open("rb") as src,
                (stage / "devices.jsonl").open("wb") as dst,
            ):
                for line in src:
                    if line.endswith(b"\n"):
                        dst.write(line)
        metrics = stage / "metrics.jsonl"
        with (
            gzip.open(metrics.with_suffix(".jsonl.gz"), "wt", compresslevel=3)
            if cfg.get("wu_tables")
            else metrics.open("w")
        ) as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
        write_json(
            stage / MANIFEST,
            {
                "format": "wu-1",
                "id": run_id,
                "step": step,
                "parameters": params,
                "checkpoint": info["sha256"],
                "files": {p.name: digest(p) for p in stage.iterdir()},
            },
        )
        verify(stage)
        stage.rename(target)
    return target


def show(folder):
    m = verify(folder)
    s = read(folder / "summary.json")
    print(f"SHA-256 OK  {folder.resolve()}  {m['parameters']:,} parameters")
    print(
        f"code {read(folder / 'run.json')['revision']}  {s['step']}/{s['updates']}  "
        f"{'학습 완료' if s['finished'] else '중간 저장'}"
    )
    print(json.dumps(s["normal"], ensure_ascii=False))
    return m["id"]


def publish(folder, remote):
    # An orphan history keeps the upload independent of both PCs' working trees.
    m = verify(folder)
    ref = PREFIX + m["id"]
    with TemporaryDirectory() as tmp:
        tree = Path(tmp)
        for file in [MANIFEST, *m["files"]]:
            shutil.copyfile(folder / file, tree / file)
        if verify(tree) != m:
            raise ValueError("review changed during copy")
        git("init", "-q", "-b", ref, cwd=tree)
        git("add", "-f", "--", MANIFEST, *m["files"], cwd=tree)
        git(
            "-c",
            "user.name=" + git("config", "user.name"),
            "-c",
            "user.email=" + git("config", "user.email"),
            "commit",
            "-q",
            "-m",
            f"Review WU {m['id']} at step {m['step']}",
            cwd=tree,
        )
        git("push", "--", remote, "HEAD:refs/heads/" + ref, cwd=tree)
    print(f"bash scripts/mahjong_wu.sh pull {m['id']}")


def receive(source, port, dest):
    """Download from the server, independently of Git push credentials."""
    if ":" not in source or source.startswith("-"):
        raise ValueError("expected user@server:/path/to/review-folder")
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "download"
        opts = ["-P", str(port)] if port else []
        subprocess.run(["scp", "-r", *opts, source, stage], check=True)
        target = dest / verify(stage)["id"]
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    show(target)
    print(f"bash scripts/mahjong_wu.sh publish {target}")
    return target


def pull(run_id, remote, dest):
    run_id = name(run_id)
    target = dest / run_id
    if target.exists():
        if show(target) != run_id:
            raise ValueError("existing review ID mismatch")
        return target
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        repo = Path(tmp) / "repo"
        git(
            "clone",
            "-q",
            "--depth=1",
            "--single-branch",
            "--no-tags",
            "-b",
            PREFIX + run_id,
            "--",
            remote,
            repo,
        )
        # Never carry .git, hooks or the user's index into a result directory.
        stage = Path(tmp) / run_id
        stage.mkdir()
        for file in repo.iterdir():
            if file.name != ".git":
                file.rename(stage / file.name)
        if verify(stage)["id"] != run_id:
            raise ValueError("result ID mismatch")
        stage.rename(target)
    show(target)
    return target
