"""Committed checkpoint evaluation and a single portable WU diagnostics file."""

import gzip
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from threading import Event, Thread

from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_wu_compare import CORE
from experiments.rollout_pool import lock
from experiments.run_storage import atomic, write_json

SCRIPT = ["bash", "scripts/mahjong_wu.sh"]
INTERIM_SEED = 1000670000


@dataclass(frozen=True)
class Stage:
    step: int
    matches: int
    model: str
    pairs: tuple


@lru_cache(maxsize=16)
def stages(tables, multiplier, suite="all", packing=""):
    if not tables:
        return ()
    plan = scale.plan(tables, multiplier, packing)
    files = scale.milestones(tables, multiplier, packing)
    rows = []
    matches = 0
    threshold = 81920
    for step, job in enumerate(plan, 1):
        if job.task == "normal":
            matches += job.size
        end = step == len(plan) or plan[step].phase != job.phase
        if not end and matches < threshold:
            continue
        if matches >= threshold:
            threshold += 20480
        pairs = {}
        if suite == "core":
            if step in files and step != len(plan):
                pairs = dict.fromkeys(CORE, 16)
        elif step != len(plan):
            large = step in files
            pairs["wh"] = 32 if large else 16
            if rows:
                pairs["previous"] = 32 if large else 16
            if large:
                pairs.update(wt=32, epsilon=32, **{"miai-c": 32})
        rows.append(
            Stage(
                step,
                matches,
                files.get(step, f"arena-{step:04}.pt"),
                tuple(pairs.items()),
            )
        )
    return tuple(rows)


def checkpoint_name(tables, multiplier, step, packing=""):
    return next(
        (
            s.model
            for s in stages(tables, multiplier, packing=packing)
            if s.step == step
        ),
        None,
    )


def suite_for(out):
    path = out / "arena-options.json"
    return review.read(path)["suite"] if path.is_file() else "all"


def plan_for_run(run, out=None):
    return stages(
        (run.get("tables_per_gpu") or 0) * run.get("shards", 1),
        run.get("drill_multiplier") or 1,
        suite_for(out) if out is not None else "all",
        run.get("wu_packing", ""),
    )


def arena_status(out, manifest, step):

    journal = out / "arena.jsonl"
    matches = {}
    if journal.is_file():
        with journal.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if not 0 < row.get("step", 0) <= step or row.get("type") not in (
                    "arena",
                    "arena_error",
                ):
                    continue
                key = row["step"], row["opponent"]
                result = row.get("result", {})
                matches[key] = {
                    "step": row["step"],
                    "opponent": row["opponent"],
                    "pairs": result.get("pairs"),
                    "excluded": result.get("excluded_pairs", 0),
                    "gap": result.get("rank_gap"),
                    "ci": result.get("rank_gap_95"),
                    "error": row.get("error"),
                }
    stages = plan_for_run(manifest, out)
    pending = next(
        (
            (s.step, s.matches, name, 2 * pairs)
            for s in stages
            for name, pairs in s.pairs
            if (s.step, name) not in matches
        ),
        None,
    )
    state = None
    if pending:
        stage, _, name, _ = pending
        folder = out / "arena-progress" / f"{stage:04}" / name
        if stage > step:
            state = "저장 전"
        elif (folder / "comparison.json").exists():
            state = "결과 기록 중"
        elif (folder / "match.log").exists():
            state = "대결 로그 있음 · 결과 대기"
        else:
            state = "시작 기록 없음"
    return {"results": list(matches.values()), "next": pending, "state": state}


def arena_lines(status, limit=1):
    for game in status["results"][-limit:]:
        prefix = f"{game['step']}회 {game['opponent']}"
        if game["error"]:
            yield f"{prefix} 실패  arena.jsonl 확인"
        elif game["pairs"] is not None and game["gap"] is not None:
            skipped = f"  제외 {game['excluded']}쌍" if game.get("excluded") else ""
            yield f"{prefix} {2 * game['pairs']}반장{skipped}  평균순위차 WU−상대 {game['gap']:+.3f}"
    if status["next"]:
        stage, normal, name, n = status["next"]
        yield f"다음 {stage}회  일반 {normal:,}반장  {name} {n}반장  {status['state']}"


def journal(out, row):
    # A crash during append cannot invalidate preceding matches. Repair only a
    # torn final line, and identify a rerun by both model hashes and seed block.
    with lock(out / "arena-log.lock"), (out / "arena.jsonl").open("a+b") as stream:
        stream.seek(0)
        for line in stream:
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            if json.loads(line)["id"] == row["id"]:
                return
        stream.write(
            json.dumps(
                row | {"time": time.time()}, ensure_ascii=False, allow_nan=False
            ).encode()
            + b"\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def record(out, folder, stage, name):
    report = review.read(folder / "comparison.json")
    for side in ("A", "B"):
        report[side].pop("path", None)
    data = {
        k: review.read(folder / (k + ".json"))
        for k in ("config", "timing", "paired", "summary", "behavior", "excluded")
        if (folder / (k + ".json")).exists()
    }
    key = [
        stage.step,
        name,
        report["A"]["sha256"],
        report["B"]["sha256"],
        data["config"].get("start"),
        report["pairs"],
    ]
    journal(
        out,
        dict(
            type="arena",
            id=key,
            step=stage.step,
            matches=stage.matches,
            opponent=name,
            result=report,
            **data,
        ),
    )


def failure(out, stage, name, reason):
    print(f"아레나 {stage.step}회 {name} 실패  {reason}", flush=True)
    journal(
        out,
        {
            "type": "arena_error",
            "id": [stage.step, name, "error", time.time_ns()],
            "step": stage.step,
            "matches": stage.matches,
            "opponent": name,
            "error": str(reason)[-1500:],
        },
    )


def archive(out, *, wait=True):
    """Atomically replace an analysis-only snapshot. Never include network weights."""
    target = out / "analysis.jsonl.gz"
    with lock(out / "analysis.lock", wait=wait):
        run = review.read(out / "run.json")
        pointer = review.latest(out)
        mark = review.read(pointer) if pointer else {"step": 0}
        rows = review.committed(out / "metrics.jsonl", mark["step"])
        with (
            atomic(target) as file,
            gzip.GzipFile(fileobj=file, mode="wb", compresslevel=2) as stream,
        ):

            def emit(x):
                stream.write(
                    json.dumps(
                        x, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    ).encode()
                    + b"\n"
                )

            cfg = (
                review.read(out / "config.json")
                if (out / "config.json").exists()
                else {}
            )
            cfg.pop("out", None)
            emit(
                {
                    "type": "run",
                    "version": 1,
                    "name": out.name,
                    "run": run,
                    "config": cfg,
                    "commit": mark,
                    "arena_suite": suite_for(out),
                    "schedule": [vars(x) for x in plan_for_run(run, out)],
                    "totals": review.summary(rows, len(run["schedule"])),
                }
            )
            played = 0
            for row in rows:
                played += row.get("matches", 0)
                emit(
                    {
                        "type": "update",
                        "step": row["iteration"],
                        "matches": played,
                        "prism": review.prism_metrics([row]),
                        "metrics": row,
                    }
                )
            with lock(out / "arena-log.lock", wait=wait):
                path = out / "arena.jsonl"
                if path.exists():
                    with path.open("rb") as events:
                        for line in events:
                            if line.endswith(b"\n"):
                                stream.write(line)
    return target


def refresh(out, *, wait=True):
    try:
        return archive(out, wait=wait)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            f"분석 파일 갱신 실패  {exc}  analysis 명령으로 다시 만들 수 있습니다.",
            flush=True,
        )


def evaluate(out, stage, name, opponent, pairs, workers, tables, devices, stop):
    folder = out / "arena-progress" / f"{stage.step:04}" / name
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "match.log"
    cmd = [
        *SCRIPT,
        "compare",
        str(out / "models" / stage.model),
        str(opponent),
        "--pairs",
        str(pairs),
        "--start",
        str(INTERIM_SEED),
        "--workers",
        str(workers),
        "--arena-tables",
        str(tables),
        "--arena-gpus",
        str(devices),
        "--out",
        str(folder),
    ]
    print(f"중간 아레나  {stage.step}회  {name}  {2 * pairs}반장  {log}", flush=True)
    with (
        log.open("ab") as f,
        subprocess.Popen(
            cmd,
            env=dict(os.environ, WU_ARENA_OFFLINE="1"),
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as result,
    ):
        try:
            while result.poll() is None:
                if stop.wait(1):
                    return
        finally:
            if result.poll() is None:
                os.killpg(result.pid, signal.SIGTERM)
                try:
                    result.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(result.pid, signal.SIGKILL)
                    result.wait()
    if result.returncode:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 1200))
            raise RuntimeError(f.read().decode(errors="replace"))
    record(out, folder, stage, name)


def retry(out, step, opponent, *, workers=2, tables=32, devices=0):
    """Retry one committed matchup without taking the live watcher's lifetime lock."""
    pointer = review.latest(out)
    if not pointer or step > review.read(pointer)["step"]:
        raise ValueError(f"아직 저장되지 않은 아레나 시점 {step}")
    previous = None
    for stage in plan_for_run(review.read(out / "run.json"), out):
        if stage.step == step:
            break
        previous = out / "models" / stage.model
    else:
        raise ValueError(f"아레나 일정에 없는 저장 시점 {step}")
    pairs = dict(stage.pairs).get(opponent)
    if not pairs:
        raise ValueError(f"{step}회에 예정되지 않은 상대 {opponent}")
    folder = out / "arena-progress" / f"{step:04}" / opponent
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "comparison.json"
    with lock(folder / "retry.lock", wait=False):
        if result.exists() and review.read(result)["pairs"] == pairs:
            record(out, folder, stage, opponent)
        else:
            # compare also locks this folder. Do not race a running match
            # or append a misleading failure for an already busy worker.
            with lock(folder / "compare.lock", wait=False):
                pass
            other = previous if opponent == "previous" else opponent
            try:
                evaluate(
                    out,
                    stage,
                    opponent,
                    other,
                    pairs,
                    workers,
                    tables,
                    devices,
                    Event(),
                )
            except RuntimeError as exc:
                failure(out, stage, opponent, exc)
                refresh(out)
                raise
        refresh(out)
        report = review.read(result)
        print(
            f"{step}회 {opponent} 유효 {report['pairs']}/{pairs}쌍  평균순위 WU {report['A']['avg_rank']:.3f}  상대 {report['B']['avg_rank']:.3f}  차이 {report['rank_gap']:+.3f}"
        )
        print(result)


def watch(out, *, workers=2, tables=32, devices=0, follow=False, stop=None):
    # train-arena starts its watcher before the resumed child clears the
    # last run's failed.json. Its lifetime is controlled by alongside().
    managed = stop is not None
    stop = stop or Event()
    out.mkdir(exist_ok=True, parents=True)
    tried = set()
    failures = 0
    with lock(out / "arena-progress.lock", wait=False):
        while True:
            pointer = review.latest(out)
            if pointer and (out / "run.json").exists():
                run = review.read(out / "run.json")
                step = review.read(pointer)["step"]
                previous = None
                for stage in plan_for_run(run, out):
                    if stage.step > step:
                        break
                    for name, pairs in stage.pairs:
                        if stop.is_set():
                            return failures
                        key = stage.step, name
                        if key in tried:
                            continue
                        tried.add(key)
                        opp = previous if name == "previous" else name
                        folder = out / "arena-progress" / f"{stage.step:04}" / name
                        try:
                            if (folder / "comparison.json").exists():
                                record(out, folder, stage, name)
                            elif (out / "models" / stage.model).exists():
                                evaluate(
                                    out,
                                    stage,
                                    name,
                                    opp,
                                    pairs,
                                    workers,
                                    tables,
                                    devices,
                                    stop,
                                )
                            else:
                                raise FileNotFoundError(stage.model)
                        except (
                            OSError,
                            RuntimeError,
                            ValueError,
                            KeyError,
                            TypeError,
                            subprocess.SubprocessError,
                        ) as exc:
                            failures += 1
                            failure(out, stage, name, exc)
                        refresh(out)
                    previous = out / "models" / stage.model
                if (
                    step == len(run["schedule"])
                    or stop.is_set()
                    or (not managed and (out / "failed.json").exists())
                ):
                    break
            if not follow or stop.wait(10):
                break
    return failures


@contextmanager
def alongside(out, enabled, workers, suite="all"):
    """Keep interim matches off learner GPUs and outside the commit transaction."""
    write_json(out / "arena-options.json", {"suite": suite})
    if not enabled:
        yield
        return
    stop = Event()

    def runner():
        try:
            watch(out, workers=workers, follow=True, stop=stop)
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            print(
                f"중간 아레나 중단  {exc}  arena-watch 명령으로 재개 가능합니다.",
                flush=True,
            )

    thread = Thread(target=runner, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=12)
