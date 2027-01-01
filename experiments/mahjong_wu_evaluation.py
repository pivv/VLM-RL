"""Committed checkpoint evaluation and a single portable WU diagnostics file."""

import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from statistics import median
from threading import Event, Thread

from experiments import mahjong_wu_arena_report as report_view
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_wu_compare import CORE, arena_rates, print_rates
from experiments.mahjong_wu_display import print_table, watch_line
from experiments.rollout_pool import lock, lock_state
from experiments.run_storage import atomic, digest, write_json

SCRIPT = ["bash", "scripts/mahjong_wu.sh"]
INTERIM_SEED = 1000670000
FINAL_SEED = 1000870000
# Index both budgets on the same absolute match clock, including after forks.
INTERIM_INTERVAL = scale.MATCHES
LARGE_INTERVAL = 5 * INTERIM_INTERVAL
SMALL_GAMES = 64
INTERIM_GAMES = 256  # per opponent, including both seating directions
FINAL_GAMES = 20_000

# Reconstruct the committed prefix of older runs for retries and "previous".
LEGACY_GOALS = (
    scale.MATCHES,
    1_024_000,
    *range(scale.FTT_FIRST_GOAL, scale.MAHJAX_MATCHES, 1_000_000),
)


def long_arena(matches, eval_through):
    return matches == scale.MAHJAX_MATCHES and eval_through == scale.FTT_FIRST_GOAL


@dataclass(frozen=True)
class Stage:
    step: int
    matches: int
    model: str
    pairs: tuple


@lru_cache(maxsize=16)
def stages(
    tables,
    multiplier,
    suite="standard",
    packing="",
    matches=scale.MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
    *,
    legacy_through=0,
):
    if not tables:
        return ()
    plan = scale.plan(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    files = scale.milestones(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    extended = long_arena(matches, eval_through)
    rows = []
    matches = 0
    threshold = 81920
    for step, job in enumerate(plan, 1):
        before = matches
        if job.task == "normal":
            matches += job.size
        end = step == len(plan) or plan[step].phase != job.phase
        regular = extended and step > legacy_through and matches >= INTERIM_INTERVAL
        if regular:
            # Take the first complete PPO update crossing each target. Starting
            # the next interval at that update would accumulate rounding drift.
            if not end and before // INTERIM_INTERVAL == matches // INTERIM_INTERVAL:
                continue
            milestone = before // LARGE_INTERVAL < matches // LARGE_INTERVAL
        else:
            # Short runs, early curriculum and already committed old snapshots.
            milestone = extended and any(
                before < goal <= matches for goal in LEGACY_GOALS
            )
            interim = (
                eval_through is not None
                and job.task == "normal"
                and matches <= eval_through
                and (matches == eval_through or matches % scale.MATCHES == 0)
            )
            if not end and not interim and not milestone and matches < threshold:
                continue
            if matches >= threshold:
                threshold += 20480 if threshold < scale.MATCHES else 1_024_000
        pairs = {}
        if suite == "core":
            if (step in files or milestone or regular) and step != len(plan):
                pairs = dict.fromkeys(CORE, 16)
        elif (
            extended
            and suite == "standard"
            and scale.MATCHES < matches
            and step != len(plan)
        ):
            # Preserve the 204,800 baseline, including its seed block. Use
            # the previous arena snapshot and three fixed opponents thereafter.
            pairs = dict.fromkeys(("previous", *CORE, "miai-c"), 32)
        elif step != len(plan):
            large = step in files or matches >= scale.MATCHES
            pairs["wh"] = 32 if large else 16
            if rows:
                pairs["previous"] = 32 if large else 16
            if large:
                pairs.update(wt=32, mahjax=32, epsilon=32)
                if suite == "all":
                    pairs["miai-c"] = 32
        if extended:
            games = INTERIM_GAMES if milestone else SMALL_GAMES
            pairs = dict.fromkeys(pairs, games // 2)
        rows.append(
            Stage(
                step,
                matches,
                files.get(step, f"arena-{step:04}.pt"),
                tuple(pairs.items()),
            )
        )
    return tuple(rows)


def checkpoint_name(
    tables,
    multiplier,
    step,
    packing="",
    matches=scale.MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
):
    return next(
        (
            s.model
            for s in stages(
                tables,
                multiplier,
                packing=packing,
                matches=matches,
                curriculum=curriculum,
                eval_through=eval_through,
                riichi_drill=riichi_drill,
                align_from=align_from,
            )
            if s.step == step
        ),
        None,
    )


@lru_cache(maxsize=8)
def trio_checkpoints(tables, multiplier, **options):
    """First normal update crossing each trio boundary. Arena files take precedence."""
    if not long_arena(options.get("matches"), options.get("eval_through")):
        return {}
    counts = scale.match_counts(tables, multiplier, **options)
    return {
        step: Stage(step, count, f"trio-{step:04}-{count}.pt", ())
        for step, (before, count) in enumerate(pairwise((0, *counts)), 1)
        if before // scale.TRIO_INTERVAL < count // scale.TRIO_INTERVAL
    }


def suite_for(out):
    path = out / "arena-options.json"
    return review.read(path)["suite"] if path.is_file() else "standard"


def plan_for_run(run, out=None):
    legacy_through = run.get("arena_legacy_through", 0)
    if (
        "arena_legacy_through" not in run
        and out is not None
        and long_arena(run.get("wu_matches"), run.get("wu_eval_through"))
    ):
        # A monitor or the arena worker can start before the first new learner.
        pointer = review.latest(out)
        if pointer:
            legacy_through = review.read(pointer)["step"]
    plan = stages(
        scale.schedule_tables(run),
        run.get("drill_multiplier") or 1,
        suite_for(out) if out is not None else "standard",
        legacy_through=legacy_through,
        **scale.plan_options(run),
    )
    return fork_plan(plan, run.get("fork"))


def fork_plan(plan, origin):
    """Keep previous rolling, with an optional second, immutable benchmark."""
    if not origin:
        return plan
    # Do not replay the parent's queue. The first previous is the policy
    # immediately before conversion, then it tracks this branch's milestones.
    step = origin["step"]
    rows = [Stage(step, 0, "fork-original.pt", ())]
    for stage in plan:
        if stage.step <= step:
            continue
        if origin.get("placement") and stage.pairs:
            pairs = dict(stage.pairs)
            budget = pairs.get("previous", stage.pairs[0][1])
            split = 1 if stage.pairs[0][0] == "previous" else 0
            stage = replace(
                stage,
                pairs=(
                    *stage.pairs[:split],
                    ("placement", budget),
                    *stage.pairs[split:],
                ),
            )
        rows.append(stage)
    return tuple(rows)


def match_progress(folder, games, *, live=None):
    """Read the current attempt's last complete lines, including pre-finish ticks."""
    from experiments.mahjong_wu_display import duration

    try:
        with (folder / "match.log").open("rb") as stream:
            stat = os.fstat(stream.fileno())
            stream.seek(max(0, stat.st_size - 8192))
            lines = stream.read(8192).decode(errors="replace").split("\n")[:-1]
    except FileNotFoundError:
        return "시작 기록 없음"

    active = lock_state(folder / "compare.lock").startswith("사용 중")
    state = "대결 중" if active else "대결 잠금 없음 · 결과 대기"
    fields = [state]
    for line in reversed(lines):
        # Retries append to the same file. Never reuse the previous attempt's tick.
        if line.startswith("대결 "):
            break
        tick = re.search(r"완료 (\d+)/(\d+)반장 +진행 (\d+)탁 +정산 ([\d,]+)국", line)
        if tick:
            done, total, tables, hands = tick.groups()
            scope = "이번 실행 " if int(total) != games else ""
            fields.append(f"{scope}완료 {done}/{total}반장  정산 {hands}국")
            if active:
                fields.append(f"진행 {tables}탁")
                if live is not None and 0 <= int(done) <= int(total) <= games:
                    # A batch tick only counts games missing at restart.
                    live["done"] = games - int(total) + int(done)
            break
        if line.startswith(f"[{folder.name}] ") and (
            count := re.search(r"(\d+)/(\d+)반장$", line)
        ):
            fields.append(f"완료 {count[0]}")
            if active and live is not None:
                # Individual game lines count all verified games including replays.
                done, total = map(int, count.groups())
                if 0 <= done <= total == games:
                    live["done"] = done
            break
    fields.append(f"로그 {duration(time.time() - stat.st_mtime)} 전")
    return "  ".join(fields)


def requested_pairs(report):
    return report.get(
        "requested_pairs", report["pairs"] + report.get("excluded_pairs", 0)
    )


def arena_status(out, manifest, step, *, details=False, live=None, sources=None):

    journal = out / "arena.jsonl"
    matches = {}
    requested = {}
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
                # A failed retry doesn't invalidate a completed set of pairs.
                if row["type"] == "arena_error" and matches.get(key, {}).get("pairs"):
                    continue
                result = row.get("result", {})
                if result.get("pairs"):
                    requested[key] = requested_pairs(result)
                matches[key] = {
                    "step": row["step"],
                    "opponent": row["opponent"],
                    "pairs": result.get("pairs"),
                    "wu_rank": result.get("A", {}).get("avg_rank"),
                    "rival_rank": result.get("B", {}).get("avg_rank"),
                    "excluded": result.get("excluded_pairs", 0),
                    "gap": result.get("rank_gap"),
                    "ci": result.get("rank_gap_95"),
                    "error": row.get("error"),
                }
                if live is not None:
                    matches[key]["timing"] = row.get("timing") or {}
                    matches[key]["requested"] = requested.get(key, 0) * 2
                if details and result.get("pairs"):
                    if result.get("excluded_pairs"):
                        matches[key]["exclusions"] = row.get("excluded", {})
                    # A retry, larger seed block or different model must never
                    # inherit statistics from a different journal entry.
                    matches[key]["forecast_key"] = hashlib.sha256(line).hexdigest()
                    if sources is not None:
                        sources[key] = row
                    config = row.get("config", {})
                    behavior = row.get("behavior", {})
                    # WH, WT and previous are loaded through the "past" adapter.
                    a = config.get("candidate", "ppo")
                    b = config.get("opponent", row["opponent"])
                    if (
                        "opponent" not in config
                        and b not in behavior
                        and "past" in behavior
                    ):
                        b = "past"
                    matches[key]["rates"] = {
                        "WU": arena_rates(result.get("A", {}), behavior.get(a, {})),
                        "상대": arena_rates(result.get("B", {}), behavior.get(b, {})),
                    }
                    matches[key]["matches"] = row.get("matches")
                    matches[key]["dan_ci"] = (
                        row.get("paired", {})
                        .get("bootstrap_95", {})
                        .get("candidate_dan")
                    )
                    matches[key]["breakdown"] = report_view.breakdown(row, a, b)
    stages = plan_for_run(manifest, out)
    expanded = long_arena(manifest.get("wu_matches"), manifest.get("wu_eval_through"))
    pending = next(
        (
            (s.step, s.matches, name, 2 * pairs)
            for s in stages
            for name, pairs in s.pairs
            if (s.step, name) not in matches
            or (
                expanded
                and requested.get((s.step, name), pairs) < pairs
                and (out / "models" / s.model).is_file()
            )
        ),
        None,
    )
    state = None
    if pending:
        stage, _, name, games = pending
        folder = out / "arena-progress" / f"{stage:04}" / name
        if stage > step:
            state = "저장 전"
        elif (stage, name) in requested:
            state = f"기존 {2 * requested[stage, name]}반장  추가 평가  {match_progress(folder, games, live=live)}"
        elif (folder / "comparison.json").exists():
            state = "결과 기록 중"
        else:
            state = match_progress(folder, games, live=live)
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
        yield next_match(status)


def next_match(status):
    stage, normal, name, n = status["next"]
    return f"다음 {stage}회  일반 {normal:,}반장  {name} {n}반장  {status['state']}"


def _show_timing(stages, status, live, step, only_step, opponent, last):
    from experiments.mahjong_wu_display import duration

    rows = {(r["step"], r["opponent"]): r for r in status["results"]}
    pending = status["next"]
    plan = [
        s for s in stages if s.pairs and (not opponent or opponent in dict(s.pairs))
    ]
    if only_step:
        plan = [s for s in plan if s.step == only_step]
    elif last:
        plan = [s for s in plan if s.step <= step][-last:]
    elif pending:
        plan = [s for s in plan if s.step >= pending[0]][:2]
    else:
        plan = plan[-1:]
    if not plan:
        print("조건에 맞는 중간 아레나 일정 없음")
        return
    if (
        pending
        and (not opponent or opponent == pending[2])
        and any(s.step == pending[0] for s in plan)
    ):
        print(next_match(status))
    print(
        "상대별 예상은 이전 CPU 32탁 대결 최대 3회의 반장당 시간 중앙값 기준. 준비·재검증 시간 제외."
    )
    for stage in plan:
        total = done = 0
        remaining = 0.0
        incomplete = False
        lines = []
        for name, pairs in stage.pairs:
            if opponent and opponent != name:
                continue
            key = stage.step, name
            row = rows.get(key, {})
            # A completed match may predate a reduction in the planned budget.
            completed = row.get("requested", 0)
            games = max(2 * pairs, completed)
            if pending and key == (pending[0], pending[2]):
                completed = max(completed, live.get("done", 0))
            total += games
            done += completed
            timing = row.get("timing", {})
            if completed == games:
                cost = "완료"
                if timing.get("games") == games and timing.get("elapsed"):
                    cost += f"  실측 {duration(timing['elapsed'])}"
            elif row.get("error"):
                cost = "실패"
                incomplete = True
            else:
                rates = [
                    t["elapsed"] / t["games"]
                    for (i, rival), r in sorted(rows.items())
                    if i < stage.step
                    and rival == name
                    and (t := r["timing"])
                    and t.get("device") == "cpu"
                    and t.get("tables") == 32
                    and t.get("games", 0) >= 32
                    and t.get("elapsed", 0) > 0
                ]
                if rates:
                    estimate = median(rates[-3:]) * (games - completed)
                    cost = f"남은 시간 약 {duration(estimate)}"
                    remaining += estimate
                else:
                    cost = "시간 미측정"
                    incomplete = True
            lines.append(f"  {name:<9} {completed:,}/{games:,}반장  {cost}")
        suffix = ""
        if remaining:
            scope = "측정 가능한 상대만" if incomplete else "남은 대결"
            suffix = f"  {scope} 약 {duration(remaining)}"
        print(
            f"{stage.step}회  일반 {stage.matches:,}반장  처리 {done:,}/{total:,}반장{suffix}"
        )
        print("\n".join(lines))


def show_exclusions(out, game, *, detail):
    step, name = game["step"], game["opponent"]
    prefix = f"{step}회 {name}  제외"
    reasons = game.get("exclusions")
    if not reasons:
        path = out / "arena-progress" / f"{step:04}" / name / "excluded.json"
        print(f"{prefix} 사유 확인  {path}")
        return
    for i, (seed, lineups) in enumerate(reasons.items()):
        if i and not detail:
            print(f"{prefix} {len(reasons) - 1}쌍 더 있음  --detail로 확인")
            break
        for focus, reason in lineups.items():
            message = " ".join(str(reason).split())
            if not detail and len(message) > 100:
                message = message[:99] + "…"
            print(f"{prefix}  시드 {seed}  {focus} 단독  {message}")


def show_results(
    out,
    *,
    brief=False,
    summary=False,
    timing=False,
    predictor=False,
    detail=False,
    only_step=None,
    opponent=None,
    last=None,
    watch_section=None,
):
    """Read the committed interim and final journal without starting a game."""
    if any(n is not None and n < 1 for n in (only_step, last)):
        raise SystemExit("--step과 --last는 양수로 지정하세요.")
    pointer = review.latest(out)
    if not pointer or not (out / "run.json").is_file():
        raise SystemExit(f"저장된 WU 실행을 찾을 수 없습니다. {out}")
    step = review.read(pointer)["step"]
    run = review.read(out / "run.json")
    if timing:
        live = {}
        status = arena_status(out, run, step, live=live)
        return _show_timing(
            plan_for_run(run, out), status, live, step, only_step, opponent, last
        )
    status = arena_status(out, run, step, details=predictor or not brief)
    games = sorted(
        (
            r
            for r in status["results"]
            if (only_step is None or r["step"] == only_step)
            and (not opponent or r["opponent"] == opponent)
        ),
        key=lambda r: r["step"],
    )
    if predictor:
        if only_step and only_step > step:
            raise SystemExit("--step requires a saved update")
        report_view.predictor_tables(
            out, run, step, games, only_step, last or 1, watch_section=watch_section
        )
        if not watch_section and not only_step and status["next"]:
            watch_line(next_match(status))
        return
    compact = watch_section == "match"
    if compact and last is None:
        groups = report_view.predictor_groups(games, 1)
        games = sorted(groups[0] if groups else (), key=lambda g: -g["step"])
    elif last:
        kept = set(sorted({g["step"] for g in games})[-last:])
        games = [g for g in games if g["step"] in kept]
    pair_note = "  순위율 WU/상대(%)" if compact else ""
    print(f"저장 {step}회  평균순위 차이 WU−상대  음수면 WU 우세{pair_note}")
    if (summary or detail) and not compact:
        watch_line(
            "단독은 한 자리, 세 자리는 나머지 세 좌석의 평균  7단 배점은 1~4위 +90/+45/0/−135 pt  순증감은 25,000점 기준"
        )
    rows = {}
    if summary and not compact:
        watch_line(
            "유효는 집계 반장 수  1~4위율은 전체 좌석 기준  화료·방총·리치·부로율은 좌석·국 기준  쌍으로 표시한 값은 WU/상대(%)  선언율은 리치 기회 기준 (같은 국 반복 포함)"
        )
    played = False
    for game in games:
        prefix = f"{game['step']:>4}회  {game['opponent']:<9}"
        if game["error"]:
            print(prefix, "실패 ", game["error"].strip().split("\n")[-1][:110])
            continue
        if not game["pairs"] or game["gap"] is None:
            continue
        played = True
        if summary:
            rows[f"{game['step']:>4} {game['opponent']}"] = report_view.summary_row(
                game
            )
            continue
        if detail:
            print()
            if game["matches"] is not None:
                print(f"일반 {game['matches']:,}반장  유효 {game['pairs']:,}쌍")
        ranks = ""
        if game["wu_rank"] is not None and game["rival_rank"] is not None:
            ranks = f"WU {game['wu_rank']:.3f}  상대 {game['rival_rank']:.3f}  "
        ci = game["ci"]
        interval = f"  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
        excluded = f"  제외 {game['excluded']}쌍" if game["excluded"] else ""
        print(
            f"{prefix} {2 * game['pairs']:3}반장  {ranks}"
            f"차이 {game['gap']:+.3f}{interval}{excluded}"
        )
        if not brief:
            print_rates(game["rates"])
        if detail:
            report_view.detail_rows(game)
    if rows:
        if compact:
            report_view.match_tables(rows)
        else:
            print_table("회차 상대", rows)
    if (summary or detail) and not compact:
        for game in games:
            if game["excluded"]:
                show_exclusions(out, game, detail=detail)
    if not played:
        print("집계된 대결 결과 없음")
    if status["next"]:
        watch_line(next_match(status))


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
                return False
        stream.write(
            json.dumps(
                row | {"time": time.time()}, ensure_ascii=False, allow_nan=False
            ).encode()
            + b"\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
        return True


def record(out, folder, stage, name):
    report = review.read(folder / "comparison.json")
    if name == "placement":
        baseline = review.read(out / "run.json")["fork"]["placement"]
        if report["B"]["sha256"] != baseline["sha256"]:
            raise ValueError("대결 상대가 고정 placement 모델과 다릅니다")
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
    # A larger block can have the same valid count if new pairs were excluded.
    if requested_pairs(report) != report["pairs"]:
        key.append(requested_pairs(report))
    return journal(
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
    if name == "placement":
        opponent = out / "models" / "placement.pt"
        baseline = review.read(out / "run.json")["fork"]["placement"]
        if digest(opponent) != baseline["sha256"]:
            raise ValueError("고정 placement 모델의 SHA-256 불일치")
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
    env = dict(os.environ, WU_ARENA_OFFLINE="1")
    if not devices:
        env["CUDA_VISIBLE_DEVICES"] = ""
        if nice := shutil.which("nice"):
            cmd = [nice, "-n", "5", *cmd]
    with (
        log.open("ab") as f,
        subprocess.Popen(
            cmd,
            env=env,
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
        # The watcher considers excluded seeds finished. An explicit retry can
        # fill the missing games after an adapter fix, at the original budget.
        completed = review.read(result) if result.exists() else None
        if completed and (
            completed["pairs"] >= pairs or requested_pairs(completed) > pairs
        ):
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
            f"{step}회 {opponent} 유효 {report['pairs']}/{requested_pairs(report)}쌍  평균순위 WU {report['A']['avg_rank']:.3f}  상대 {report['B']['avg_rank']:.3f}  차이 {report['rank_gap']:+.3f}"
        )
        print(result)


def watch(
    out, *, workers=2, tables=32, devices=0, follow=False, stop=None, finish=None
):
    # train-arena starts its watcher before the resumed child clears the
    # last run's failed.json. Its lifetime is controlled by alongside().
    managed = stop is not None
    stop = stop or Event()
    out.mkdir(exist_ok=True, parents=True)
    tried = set()
    failures = 0
    with lock(out / "arena-progress.lock", wait=False):
        while True:
            # Read the final pointer *after* observing the pause signal.
            last_scan = finish is not None and finish.is_set()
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
                            report = folder / "comparison.json"
                            completed = review.read(report) if report.exists() else None
                            if completed and (
                                requested_pairs(completed) >= pairs
                                or not long_arena(
                                    run.get("wu_matches"), run.get("wu_eval_through")
                                )
                                or not (out / "models" / stage.model).is_file()
                            ):
                                # A restart can see hundreds of completed opponents.
                                # Avoid rebuilding the full archive for every duplicate.
                                if record(out, folder, stage, name) is False:
                                    continue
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
                    or (
                        not managed
                        and (out / "failed.json").exists()
                        and not lock_state(out / "learner.lock").startswith("사용 중")
                    )
                ):
                    break
            if last_scan or not follow or stop.wait(10):
                break
    return failures


@contextmanager
def alongside(out, enabled, workers, suite="standard"):
    """Keep interim matches off learner GPUs and outside the commit transaction."""
    write_json(out / "arena-options.json", {"suite": suite})
    if not enabled:
        yield
        return
    stop = Event()
    finish = Event()

    def runner():
        try:
            watch(out, workers=workers, follow=True, stop=stop, finish=finish)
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
        yield finish
        if finish.is_set():
            thread.join()
    finally:
        stop.set()
        thread.join(timeout=12)
