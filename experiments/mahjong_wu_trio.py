"""Compare three WU runs at equal training budgets and backfill their arenas."""

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, combinations, groupby, islice
from pathlib import Path
from threading import Event

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_evaluation as arena
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_trio_progress as progress
from experiments import mahjong_wu_trio_series as series
from experiments.mahjong_wu_arena_report import forecast_folder
from experiments.mahjong_wu_compare import arena_rates
from experiments.mahjong_wu_display import print_table, watch_line
from experiments.rollout_pool import lock, lock_state
from experiments.run_storage import digest, write_json

NAMES = ("prob", "latent", "hybrid")
DEFAULT_RUNS = tuple(Path(f"runs/wu-ftt-192-{name}") for name in NAMES)


@dataclass(frozen=True)
class DuelCycle:
    plan: Path
    matches: int
    number: int
    pairs: int
    tables: int
    logs: tuple

    def describe(self):
        return f"{self.matches:,}반장  {self.number}바퀴째  조합당 {self.pairs}쌍"


@dataclass(frozen=True)
class Job:
    label: str
    log: Path
    command: tuple
    source: str = ""
    cycle: DuelCycle | None = None

    @property
    def compact(self):
        return self.cycle is not None and self.cycle.number > 1


@lru_cache(maxsize=2048)
def model_hash(path, inode, size, modified):
    return digest(path)


def snapshots(out, cache, warnings, *, upcoming=None):
    pointer = review.latest(out)
    if not pointer:
        return {}
    step = review.read(pointer)["step"]
    run = review.read(out / "run.json")
    # A fork's zero-budget placeholder points to its parent, not this policy.
    plan = {
        stage.matches: stage
        for stage in arena.plan_for_run(run, out)
        if stage.matches and (stage.pairs or stage.model == "model.pt")
    }
    stages = {k: v for k, v in plan.items() if v.step <= step}
    if cache is not None:
        series.intermediate(out, cache, run, step, stages, warnings, plan=plan)
    if upcoming is not None:
        upcoming.update({k: (step, v.step) for k, v in plan.items()})
    return stages


def next_snapshot(plans, stages, latest):
    """Skip budgets already passed without a retained model on at least one run."""
    common = set.intersection(*(set(p) for p in plans.values()))
    missing = {}
    for count in sorted(c for c in common if c > latest):
        skipped = [
            name
            for name, p in plans.items()
            if p[count][0] >= p[count][1] and count not in stages[name]
        ]
        if skipped:
            missing = {"matches": count, "models": skipped}
            continue
        return {
            "matches": count,
            "last_missing": missing,
            "steps": {name: p[count] for name, p in plans.items()},
        }
    return None


def block(args, count, models, folder, start, pairs, cycle):
    """The first cycle uses existing duel directories, subsequent cycles are disjoint."""
    rows, jobs = [], []
    paths, completed = {}, {}
    for a, b in combinations(models, 2):
        sha, other = models[a][1], models[b][1]
        tag = f"{a}-vs-{b}"
        dest = (
            args.out / str(count) / tag / f"{sha[:12]}-{other[:12]}-{start}"
            if cycle == 1
            else folder / str(start) / tag
        )
        paths[a, b] = dest
        result = dest / "comparison.json"
        if result.exists():
            row = review.read(result)
            if (row["A"]["sha256"], row["B"]["sha256"]) != (sha, other):
                raise ValueError(f"대결 모델 불일치  {result}")
            completed[a, b] = row
    # Before cycle plans were recorded, an open first cycle could have
    # 32 pairs. Keep that same seed block for the other matchups on resume.
    if pairs is None:
        pairs = max(
            (arena.requested_pairs(row) for row in completed.values()),
            default=arena.INTERIM_GAMES // 2,
        )
    group = DuelCycle(
        folder / str(start) / "pairs.json",
        count,
        cycle,
        pairs,
        min(2 * pairs, args.arena_tables),
        tuple((f"{a}-vs-{b}", path / "duel.log") for (a, b), path in paths.items()),
    )
    for (a, b), dest in paths.items():
        (first, _, sa), (second, _, sb) = models[a], models[b]
        tag = f"{a}-vs-{b}"
        row = completed.get((a, b))
        if row and arena.requested_pairs(row) >= pairs:
            path = dest / "behavior.json"
            behavior = review.read(path) if path.is_file() else {}
            rows.append(
                dict(
                    row,
                    rates=[
                        list(arena_rates(row[key], behavior.get(player, {})))
                        for key, player in (("A", "ppo"), ("B", "past"))
                    ],
                    matches=count,
                    a=a,
                    b=b,
                    steps=[sa.step, sb.step],
                    folder=str(dest),
                )
            )
            continue
        jobs.append(
            Job(
                tag,
                dest / "duel.log",
                (
                    "duel",
                    first,
                    second,
                    "--pairs",
                    pairs,
                    "--start",
                    start,
                    "--arena-gpus",
                    1,
                    "--arena-tables",
                    args.arena_tables,
                    "--out",
                    dest,
                ),
                cycle=group,
            )
        )
    return rows, jobs


def cycle_jobs(args, count, models, latest, summary):
    identity = "-".join(sha[:12] for _, sha, _ in models.values())
    folder = args.out / str(count) / f"series-{identity}-{args.start}"
    state = folder / "totals.json"
    total = review.read(state) if state.exists() else None
    if total and not total.get("dan"):
        try:
            series.dan_report(total, args.start, folder)
            write_json(state, total)
        except (OSError, ValueError, KeyError) as exc:
            summary["warnings"].append(f"7단 CI 복원 보류  {count:,}반장  {exc}")
    while True:
        cycle = total["cycles"] + 1 if total else 1
        start = total["next_seed"] if total else args.start
        plan = folder / str(start) / "pairs.json"
        continuing = plan.parent.is_dir()
        if total and not continuing and (not latest or args.once):
            jobs = []
            break
        pairs = review.read(plan)["pairs"] if plan.is_file() else args.pairs
        rows, jobs = block(args, count, models, folder, start, pairs, cycle)
        if jobs:
            break
        previous, part = total, rows
        if total:
            rows = [
                series.combine(old, new, args.start, start)
                for old, new in zip(total["rows"], rows, strict=True)
            ]
        # Commit all matchups together. A restart sees the previous total or the
        # entire new cycle, never a mixture of different seed counts.
        offset = max(arena.requested_pairs(r) for r in rows)
        total = {"cycles": cycle, "next_seed": args.start + offset, "rows": rows}
        try:
            series.dan_report(total, args.start, folder, previous, part, start)
        except (OSError, ValueError, KeyError) as exc:
            summary["warnings"].append(f"7단 CI 집계 보류  {count:,}반장  {exc}")
            for row in rows:
                row.pop("dan_gap_95", None)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(state, total)
    if total:
        summary["results"].extend(
            dict(row, cycles=total["cycles"], dan_ci=total.get("dan", {}).get("ci", {}))
            for row in total["rows"]
        )
    # Finish an open cycle before switching to a newer checkpoint. Give every
    # historical checkpoint a first pass before repeating the newest one.
    started = len(jobs) < 3 or any(j.log.exists() for j in jobs)
    priority = 0 if started else 1 if not total else 2
    return priority, jobs


def comparisons(args, runs, summary):
    cache = args.out / "snapshots" if args.every == series.INTERVAL else None
    plans = {name: {} for name in runs}
    stages = {
        name: snapshots(
            out,
            cache / name if cache else None,
            summary["warnings"],
            upcoming=plans[name],
        )
        for name, out in runs.items()
    }
    scheduled = set.intersection(*(set(rows) for rows in stages.values()))
    for name, rows in stages.items():
        for count in sorted(rows, reverse=True):
            path = runs[name] / "models" / rows[count].model
            if not path.is_file():
                del rows[count]
                if count in scheduled:
                    summary["warnings"].append(f"모델 대기  {path}")
    summary["latest"] = {name: max(rows, default=0) for name, rows in stages.items()}
    common = sorted(
        set.intersection(*(set(rows) for rows in stages.values())), reverse=True
    )
    summary["common"] = common
    summary["next_snapshot"] = next_snapshot(plans, stages, common[0] if common else 0)
    queues = [[], [], []]
    latest = True
    for count in common:
        models = {}
        for name, out in runs.items():
            stage = stages[name][count]
            path = out / "models" / stage.model
            try:
                st = path.stat()
            except FileNotFoundError:
                summary["warnings"].append(f"모델 대기  {path}")
                break
            models[name] = (
                path,
                model_hash(path, st.st_ino, st.st_size, st.st_mtime_ns),
                stage,
            )
        if len(models) < 3:
            continue
        try:
            priority, jobs = cycle_jobs(args, count, models, latest, summary)
        except (OSError, ValueError, KeyError) as exc:
            summary["warnings"].append(f"대결 집계 보류  {count:,}반장  {exc}")
            continue
        latest = False
        queues[priority].extend(jobs)
    for tasks in queues:
        yield from tasks


@lru_cache(maxsize=4096)
def _ready(out, step, name, source, draw, inode, modified, public):
    """Keep only a validity bit per report between polls."""
    game = {"step": step, "opponent": name, "forecast_key": source}
    cached = analysis.cached(out, game, draw=draw)
    if not cached or cached.get("missing"):
        return False
    return draw or not (
        analysis.needs_boundaries(cached)
        or analysis.needs_grp_audit(cached)
        or analysis.needs_waits(cached)
        or analysis.needs_public(cached, {"public_interaction": public})
    )


def ready(out, game, draw, public=False):
    path = forecast_folder(out, game) / ("draw-gate.json" if draw else "analysis.json")
    try:
        st = path.stat()
    except FileNotFoundError:
        return False
    return _ready(
        out,
        game["step"],
        game["opponent"],
        game["forecast_key"],
        draw,
        st.st_ino,
        st.st_mtime_ns,
        public,
    )


def backfills(args, runs, summary):
    # Interleave the runs by training budget, even with a large historical queue.
    pending = []
    for name, out in runs.items():
        total = done = 0
        if not review.latest(out):
            continue
        games, _ = analysis.completed(out)
        public = review.read(out / "run.json").get("public_interaction", False)
        for game in games:
            if game["error"]:
                continue
            step, opponent = game["step"], game["opponent"]
            for draw in (False, True) if args.draw else (False,):
                total += 1
                if ready(out, game, draw, public):
                    done += 1
                    continue
                kind = "draw" if draw else "full"
                log = (
                    args.out
                    / "backfill"
                    / name
                    / f"{step:04}"
                    / f"{opponent}-{kind}.log"
                )
                job = Job(
                    f"{name}  {opponent}@{step}  {kind}",
                    log,
                    (
                        "arena-backfill",
                        "--out",
                        out,
                        "--device",
                        "cuda",
                        "--gpus",
                        1,
                        "--batch",
                        args.batch,
                        "--step",
                        step,
                        "--opponent",
                        opponent,
                        *(("--draw-gate",) if draw else ()),
                    ),
                    game["forecast_key"],
                )
                pending.append((-(game.get("matches") or step), draw, job))
        summary["backfill"][name] = [done, total]
    return [job for _, _, job in sorted(pending, key=lambda item: item[:2])]


def matchup(row):
    """The saved gap is A minus B. Smaller ranks are better."""
    gap = row["rank_gap"]
    leader = row["a"] if gap < 0 else row["b"] if gap > 0 else "동률"
    ci = row.get("rank_gap_95")
    if not ci:
        return leader, "CI 없음"
    clear = (gap < 0 and ci[1] < 0) or (gap > 0 and ci[0] > 0)
    return leader, "우세" if clear else "우열 미정"


def averages(games, metric):
    """Give each opponent equal weight even if a duel excluded some seed pairs."""
    scores = {name: [] for name in NAMES}
    for row in games:
        for side in ("a", "b"):
            result = row[side.upper()]
            scores[row[side]].append(
                series.dan_points(result) if metric == "dan" else result.get(metric)
            )
    return {
        name: sum(values) / 2 if len(values) == 2 and None not in values else None
        for name, values in scores.items()
    }


def standings(count, games):
    prefix = f"{count:,}반장  {len(games)}/3 완료"
    if not games:
        print(f"{count:,}반장  첫 바퀴 결과 대기")
        return
    if len(games) < 3:
        for row in games:
            leader, verdict = matchup(row)
            gap = abs(row["rank_gap"])
            result = f"{leader} {gap:.3f} 앞섬" if gap else "동률"
            watch_line(
                f"{prefix}  {row['a']} vs {row['b']}  평균순위 {result} ({verdict})"
            )
        return

    means = averages(games, "avg_rank")
    order = sorted(NAMES, key=means.get)
    places = []
    rank = 1
    for mean, tied in groupby(order, key=means.get):
        names = list(tied)
        label = "공동 " if len(names) > 1 else ""
        places.append(f"{label}{rank}위 {'·'.join(names)} {mean:.3f}")
        rank += len(names)
    watch_line(f"{prefix}  두 상대 평균순위  " + "  |  ".join(places))


def history(grouped, limit):
    rows = {}
    for count, games in grouped.items():
        if len(games) != 3:
            continue
        ranks = averages(games, "avg_rank")
        points = averages(games, "net_score")
        dan = averages(games, "dan")
        best = min(ranks.values())
        row = {
            "바퀴": f"{games[0].get('cycles', 1):,}",
            "총 반장": f"{sum(r['pairs'] for r in games) * 2:,}",
            "순위 선두": "·".join(name for name in NAMES if ranks[name] == best),
        }
        for name in NAMES:
            score = f"{points[name]:+,.0f}" if points[name] is not None else "-"
            pt = f"{dan[name]:+.2f}" if dan[name] is not None else "-"
            row[f"{name} 순위/순점/7단"] = f"{ranks[name]:.3f}/{score}/{pt}"
        rows[f"{count:,}"] = row
        if len(rows) == limit:
            break
    if rows:
        print_table("일반 누적", rows)
        print(
            "세 조합 완료분 누적. 두 상대 동일 비중, 순점은 25,000점 대비 좌석당 평균."
        )


def dan_standings(games):
    if len(games) != 3:
        return
    means = averages(games, "dan")
    if None in means.values():
        return
    intervals = games[0].get("dan_ci", {})
    entries = []
    for name in sorted(NAMES, key=means.get, reverse=True):
        bounds = intervals.get(name)
        ci = f" [{bounds[0]:+.2f}, {bounds[1]:+.2f}]" if bounds else ""
        entries.append(f"{name} {means[name]:+.2f}{ci}")
    watch_line("7단 pt 높은 순  두 상대 평균 [95% CI]  " + "  |  ".join(entries))


def show(summary, last, detail=False):
    grouped = {count: [] for count in summary["common"]}
    for row in summary["results"]:
        grouped[row["matches"]].append(row)
    latest = next(iter(grouped), None)
    if latest is not None:
        standings(latest, grouped[latest])
        dan_standings(grouped[latest])
    print(
        f"세 모델 대결  {summary['time']}  최근 대결용 저장본  "
        + "  ".join(f"{name} {count:,}" for name, count in summary["latest"].items())
    )
    if pending := summary.get("next_snapshot"):
        status = "  ".join(
            f"{name} "
            + (f"{target}회 확보" if step >= target else f"{step}→{target}회")
            for name, (step, target) in pending["steps"].items()
        )
        print(
            f"다음 공통 저장 후보  {pending['matches']:,}반장  {status}  세 모델 확보 후 진행 중인 바퀴를 마치면 전환"
        )
        if missing := pending["last_missing"]:
            print(
                f"최근 공통 저장 불가  {missing['matches']:,}반장  {', '.join(missing['models'])} 저장본 없음"
            )
    print(
        "백필 완료/대상  "
        + "  ".join(
            f"{name} {done}/{total}"
            for name, (done, total) in summary["backfill"].items()
        )
    )
    for gpu, state in enumerate(summary["workers"]):
        print(f"GPU {gpu}  {state}")
    progress.show(summary)
    speed = summary.get("duel_speed")
    if speed:
        print(
            f"직전 완주  {speed['matches']:,}반장  {speed['cycle']}바퀴째  "
            f"유효 {speed['games']:,}반장 / {speed['seconds']:.1f}초  "
            f"{speed['games'] / speed['seconds']:.2f}반장/s"
        )
    for warning in summary["warnings"][:5]:
        print(warning)
    if latest is None:
        print("세 모델의 같은 누적 반장 수에 저장된 모델 대기")
        return
    history(grouped, last)
    rows = {}
    details = {}
    recent = islice((games for games in grouped.values() if games), last)
    for row in chain.from_iterable(recent):
        ci = row.get("rank_gap_95")
        leader, verdict = matchup(row)
        label = f"{row['matches']:,}  {row['a']}−{row['b']}"
        rows[label] = {
            "표본 선두": leader,
            "판정": verdict,
            "저장 A/B": "/".join(map(str, row["steps"])),
            "반장": str(row["pairs"] * 2),
            "평균순위 A/B": f"{row['A']['avg_rank']:.3f}/{row['B']['avg_rank']:.3f}",
            "A−B": f"{row['rank_gap']:+.3f}",
            "시드 쌍 95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-",
            "제외 쌍": str(row.get("excluded_pairs", 0)),
            "7단 A−B [95% CI]": "-",
        }
        a, b = (series.dan_points(row[key]) for key in ("A", "B"))
        if a is not None and b is not None:
            bounds = row.get("dan_gap_95")
            rows[label]["7단 A−B [95% CI]"] = f"{a - b:+.2f} " + (
                f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]" if bounds else "-"
            )
        if detail and row["matches"] == latest:
            fields = ("1위", "2위", "3위", "4위", "화료", "방총", "리치", "부로")
            for key, rates in zip(("a", "b"), row["rates"], strict=True):
                details[f"{label}  {row[key]}"] = {
                    k: f"{v:.2%}" if v is not None else "-"
                    for k, v in zip(fields, rates[1:], strict=True)
                }
    if rows:
        print_table("일반 반장  A−B", rows)
        print(
            "평균순위는 낮을수록 좋음. 대결별 95% CI가 0을 벗어나면 우세로 표시. 반복 조회 보정 없음."
        )
        print(
            "7단 pt는 +90/+45/0/−135, 양의 차이는 A 우세. 종합 CI는 세 조합의 같은 시드를 묶어 재표집."
        )
        if details:
            print_table("대결  모델", details)


def launch(job, device):
    job.log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHON_BIN=sys.executable)
    if job.cycle and not job.cycle.plan.is_file():
        job.cycle.plan.parent.mkdir(parents=True, exist_ok=True)
        write_json(job.cycle.plan, {"pairs": job.cycle.pairs})
    if job.compact:
        env.update(WU_ARENA_SCORES="0", WU_ARENA_SUMMARY_ONLY="1")
    with job.log.open("ab") as log:
        if job.cycle:
            env["WU_TRIO_PROGRESS"] = str(progress.INTERVAL)
            if log.tell():
                log.write(f"\n{progress.ATTEMPT}\n".encode())
                log.flush()
        return subprocess.Popen(
            [*arena.SCRIPT, *map(str, job.command)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def shutdown(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def running_status(running):
    first = running[0]
    if not first.cycle:
        return f"진행 {first.label}  {first.log}"
    cycle = first.cycle
    count = len(running)
    names = "  ".join(job.label for job in running)
    return (
        f"진행 {cycle.describe()}  동시 {count}조합  "
        f"최대 {count * cycle.tables:,}탁  {names}"
    )


def live_duels(running, queue, retry):
    """Keep finished and waiting matchups in the denominator until cycle commit."""
    cycle = (running or queue)[0].cycle
    active = {job.log for job in running}
    waiting = {job.log: job for job in queue if job.cycle == cycle}
    result = {}
    for name, path in cycle.logs:
        if path in active:
            state = "진행"
        elif path in waiting:
            state = "재시도 대기" if waiting[path] in retry else "대기"
        elif (path.parent / "comparison.json").is_file():
            state = "완료"
        else:
            state = "대기"
        result[name] = {"log": str(path), "total": 2 * cycle.pairs, "state": state}
    return result


def cycle_speed(cycle, completed, began):
    """Time all three jobs together, including startup and verification."""
    elapsed = time.monotonic() - began
    try:
        games = 2 * sum(review.read(path)["pairs"] for path in completed)
    except (OSError, ValueError, KeyError):
        return None
    if elapsed <= 0 or not games:
        return None
    return {
        "matches": cycle.matches,
        "cycle": cycle.number,
        "games": games,
        "seconds": elapsed,
    }


def watch(args, devices, stop):
    runs = dict(zip(NAMES, args.runs, strict=True))
    active = {}
    retry = {}
    timed_cycle = speed = None
    began = 0.0
    completed = set()
    failed = False
    try:
        while not stop.is_set():
            retry = {
                job: until for job, until in retry.items() if until > time.monotonic()
            }
            for job, (i, process) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[job]
                if job.cycle and not code:
                    completed.add(job.log.parent / "comparison.json")
                    if len(completed) == 3:
                        speed = cycle_speed(job.cycle, completed, began)
                # A successful replay can still lack a historical GRP. Give
                # other opponents a turn before trying missing inputs again.
                retry[job] = (
                    float("inf")
                    if args.once
                    else time.monotonic() + (1800 if code else 3600)
                )
                failed |= bool(code)
                print(f"GPU {i}  {job.label}  종료 {code}  {job.log}")
            summary = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "latest": {},
                "common": [],
                "results": [],
                "backfill": {},
                "workers": [],
                "duel_speed": speed,
                "warnings": [],
            }
            pending = False
            for i, scan in enumerate((comparisons, backfills)):
                running = [job for job, (gpu, _) in active.items() if gpu == i]
                limit = args.duel_jobs if i == 0 else 1
                try:
                    queue = list(scan(args, runs, summary))
                    pending |= bool(queue)
                    for job in queue:
                        if len(running) >= limit or stop.is_set():
                            break
                        if job in active or job in retry:
                            continue
                        # Fill only this seed block. Never start the next one
                        # while a slower matchup is still running on GPU 0.
                        if running and job.cycle != running[0].cycle:
                            continue
                        if job.cycle and job.cycle != timed_cycle:
                            timed_cycle = job.cycle
                            began = time.monotonic()
                            completed.clear()
                        active[job] = i, launch(job, devices[i])
                        running.append(job)
                    if i == 0 and (running or queue):
                        summary["live_duels"] = live_duels(running, queue, retry)
                    state = f"미완료 {len(queue)}건"
                    if queue and not running:
                        state += f"  재시도 대기  {queue[0].log}"
                except (OSError, ValueError, RuntimeError, KeyError) as exc:
                    failed = True
                    state = f"조회·시작 실패  {exc}"
                    summary["warnings"].append(state)
                if running:
                    state += "  " + running_status(running)
                summary["workers"].append(("대결  " if i == 0 else "백필  ") + state)
            summary["logs"] = [str(job.log) for job in active]
            write_json(args.out / "summary.json", summary)
            show(summary, args.last, args.detail)
            if args.once and not active:
                return int(failed or pending or bool(summary["warnings"]))
            until = time.monotonic() + args.interval
            next_progress = time.monotonic() + progress.INTERVAL
            while not stop.wait(1) and time.monotonic() < until:
                if any(p.poll() is not None for _, p in active.values()):
                    break
                if time.monotonic() >= next_progress and any(
                    job.cycle for job in active
                ):
                    progress.show(summary, stamp=True)
                    next_progress = time.monotonic() + progress.INTERVAL
    finally:
        for _, process in active.values():
            shutdown(process)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        nargs=3,
        default=DEFAULT_RUNS,
        metavar=("PROB", "LATENT", "HYBRID"),
    )
    parser.add_argument("--out", type=Path, default=Path("runs/wu-trio"))
    parser.add_argument(
        "--pairs",
        type=int,
        help="pairs per matchup per cycle (default 128, including the first cycle)",
    )
    parser.add_argument(
        "--every",
        type=int,
        choices=(series.INTERVAL, arena.INTERIM_INTERVAL),
        default=series.INTERVAL,
        help="target training interval for trio snapshots (default 40960)",
    )
    parser.add_argument("--start", type=int, default=1_001_070_000)
    parser.add_argument(
        "--arena-tables",
        type=int,
        default=256,
        help="maximum concurrent tables per matchup",
    )
    parser.add_argument(
        "--duel-jobs",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="simultaneous matchups on GPU 0 within the same cycle (default 3)",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument(
        "--detail",
        action="store_true",
        help="include rank and play rates for both sides at the latest common checkpoint only",
    )
    parser.add_argument(
        "--last",
        type=int,
        default=6,
        help="recent checkpoints for standings history and head-to-head comparisons (default 6)",
    )
    parser.add_argument(
        "--no-draw",
        dest="draw",
        action="store_false",
        help="omit the additional draw gate audit",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once", action="store_true", help="drain the available work then exit"
    )
    mode.add_argument(
        "--status", action="store_true", help="show the saved summary without a GPU"
    )
    args = parser.parse_args(argv)
    if (
        min(args.interval, args.last, args.arena_tables, args.batch) <= 0
        or args.start < 0
    ):
        parser.error("positive counts and a nonnegative start seed required")
    if args.pairs is not None and (args.pairs <= 0 or args.pairs % 4):
        parser.error("--pairs must be a positive multiple of four for seat balance")
    guard = args.out / "trio.lock"
    if args.status:
        if not (args.out / "summary.json").is_file():
            parser.error(f"대결 집계 대기  {args.out}")
        show(review.read(args.out / "summary.json"), args.last, args.detail)
        print(f"실행 잠금  {lock_state(guard)}  마지막 조회 기준")
        return 0
    if len({path.resolve() for path in args.runs}) != 3:
        parser.error("세 모델의 실행 폴더가 모두 달라야 합니다")
    if (args.out / "run.json").exists():
        parser.error("--out에는 세 모델 대결 전용 결과 폴더를 지정하세요")
    for path in args.runs:
        if not (path / "run.json").is_file():
            parser.error(f"WU 실행 폴더 확인 필요  {path}")
    import torch

    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = [item.strip() for item in visible.split(",")] if visible else ["0", "1"]
    if torch.cuda.device_count() < 2 or len(set(devices[:2])) < 2:
        parser.error("대결과 백필에 사용할 GPU 두 장이 필요합니다")
    args.out.mkdir(parents=True, exist_ok=True)
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with lock(guard, wait=False):
        return watch(args, devices, stop)


if __name__ == "__main__":
    sys.exit(main())
