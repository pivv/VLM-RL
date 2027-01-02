"""WU's large, seed-stable curriculum. Budgets count hands and matches, not updates."""

import os
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby
from math import ceil, isfinite

MATCH_BATCH = 2048
MATCHES = 204_800
TRIO_INTERVAL = MATCHES // 5
MAHJAX_MATCHES = 18_000_000
FTT_FIRST_GOAL = 2_000_000
FTT_LR = 2e-4
FTT_CLIP = 0.2
# Match the 7-dan placement ratios while retaining WU's 75,000-point spread.
WU_UTILITY = [30000, 15000, 0, -45000]
WINDOW = 256
PPO_BATCH = 2048
PRACTICE_BATCHES = (PPO_BATCH, 4096, 8192)
MICRO_BATCH = 256
PRISM_BATCH = 1024
RIICHI_EXTRA = {"mixed": 0, "1.5x": 24_000, "2x": 48_000}
PHASES = (
    "역·텐파이",
    "조패·다면대기",
    "울기·구종구패",
    "점수·연장",
    "공수·도라",
    "일반 전환",
    "추가 자기대국",
)

SCHEDULE_KEYS = (
    "wu_lr",
    "wu_lr_horizon",
    "wu_matches",
    "wu_eval_through",
    "wu_arena_align_from",
    "wu_curriculum",
    "wu_riichi_drill",
    "wu_predictor_lr_factor",
    "wu_ron_pair_weight",
    "wu_defense_weight",
)


def rank_points(utility):
    """Display first through fourth in thousands of reward points."""
    return "/".join(f"{v / 1000:+g}" if v else "0" for v in utility) if utility else "-"


def schedule_options(parser):
    parser.add_argument(
        "--wu-arena-align-from",
        type=int,
        help="first exact arena boundary after the original schedule",
    )
    parser.add_argument(
        "--wu-predictor-lr-factor",
        type=float,
        help="multiply the Actor LR for the opponent predictor only (0 freezes the predictor, new FTT preset 0.5, otherwise 1)",
    )
    parser.add_argument(
        "--wu-defense-weight",
        type=float,
        help="relative BCE weight for unknown non-riichi waits and unknown ron candidates",
    )
    parser.add_argument(
        "--wu-ron-pair-weight",
        type=float,
        help="auxiliary within-hand pairwise ron loss (FTT preset 0.2, otherwise 0)",
    )
    parser.add_argument(
        "--wu-lr",
        choices=("ftt", "matches", "updates"),
        help="new large VRPO runs default to FTT",
    )
    parser.add_argument(
        "--wu-lr-horizon",
        type=int,
        help="FTT reference hanchans (default 18000000), independent of run length",
    )
    parser.add_argument(
        "--wu-matches", type=int, help="actual hanchans (default 204800)"
    )
    parser.add_argument(
        "--wu-eval-through",
        type=int,
        help="reserve evaluation boundaries every 204800 matches and at this count (elastic runs)",
    )
    parser.add_argument(
        "--wu-curriculum",
        choices=("spiral", "phased", "none"),
        help="mixed passes, legacy themed phases, or only the spiral schedule's normal games",
    )
    parser.add_argument(
        "--wu-riichi-drill",
        choices=("wide", *RIICHI_EXTRA),
        help="legacy wide waits, matched opponents (mixed), or 1.5x/2x declaration comparisons (new FTT default 2x)",
    )


def schedule_flags(cfg):
    return [
        x
        for key in SCHEDULE_KEYS
        if cfg.get(key) is not None
        for x in ("--" + key.replace("_", "-"), str(cfg[key]))
    ]


def schedule_config(args, mode, saved=None, completed=0):
    """Existing runs keep even the pre-match-clock defaults on resume."""
    previous = saved or {}
    default_lr = (
        ("updates" if completed else "matches")
        if previous
        else ("ftt" if mode == "vrpo" else "matches")
    )

    def setting(key, default):
        original = previous.get(key, default)
        value = getattr(args, key, None)
        if previous and value is not None and value != original:
            raise ValueError(f"changing {key} requires a new WU output directory")
        return original if value is None else value

    factor = setting("wu_predictor_lr_factor", 1.0)
    pairs = setting("wu_ron_pair_weight", 0.0)
    if not isfinite(factor) or factor < 0:
        raise ValueError("--wu-predictor-lr-factor must be finite and nonnegative")
    if not isfinite(pairs) or pairs < 0:
        raise ValueError("--wu-ron-pair-weight must be finite and nonnegative")
    defense = setting("wu_defense_weight", 1.0)
    if not isfinite(defense) or defense < 1:
        raise ValueError("--wu-defense-weight must be finite and at least 1")
    if (factor != 1 or pairs or defense != 1) and mode != "vrpo":
        raise ValueError("WU predictor training overrides require VRPO")
    lr = setting("wu_lr", default_lr)
    matches = setting("wu_matches", MATCHES)
    curriculum = setting(
        "wu_curriculum", "spiral" if lr == "ftt" and not previous else "phased"
    )
    # Opting in mid-run changes only the remaining wait exercises. Never
    # silently replace the curriculum of a checkpoint predating the switch.
    drill = getattr(args, "wu_riichi_drill", None)
    if not (drill == "mixed" and previous.get("wu_riichi_drill", "wide") == "wide"):
        drill = setting(
            "wu_riichi_drill",
            "2x" if not previous and getattr(args, "ftt_model", False) else "wide",
        )
    horizon = setting("wu_lr_horizon", MAHJAX_MATCHES if lr == "ftt" else None)
    if horizon is not None and (lr != "ftt" or horizon <= 0):
        raise ValueError("--wu-lr-horizon requires FTT and a positive match count")
    return {
        "wu_predictor_lr_factor": factor,
        "wu_ron_pair_weight": pairs,
        "wu_defense_weight": defense,
        "wu_lr": lr,
        "wu_matches": matches,
        "wu_eval_through": setting("wu_eval_through", None),
        "wu_arena_align_from": setting("wu_arena_align_from", None),
        "wu_curriculum": curriculum,
        "wu_riichi_drill": drill,
        "wu_lr_horizon": horizon,
    }


@dataclass(frozen=True)
class Update:
    phase: int
    task: str
    size: int
    offset: int
    extra: int = 0
    # Original one-based schedule position. Reserve a whole seed stride per
    # source block, including unused seeds in the last partial block.
    clock: int = 0
    seed_offset: int = 0


def elastic_workers(packing):
    """A third field records the active GPU count for each collection period."""
    last = packing.rsplit(",", 1)[-1].split("x")
    return int(last[2]) if len(last) == 3 else None


def schedule_tables(run):
    # Reserve seeds for a full node, independent of the currently active ranks.
    return (run.get("tables_per_gpu") or 0) * (
        8 if elastic_workers(run.get("wu_packing", "")) else run.get("shards", 1)
    )


def _aligned_blocks(blocks, tables, matches, target):
    """Repack only the uninterrupted normal tail. Keep absolute seed positions."""
    for base in blocks:
        if base.task != "normal" or base.offset + base.size < target:
            yield base
            continue
        yield replace(base, size=target - base.offset)
        for start in range(target, matches, MATCHES):
            end = min(start + MATCHES, matches)
            for offset in range(start, end, tables):
                advance, skip = divmod(offset - base.offset, tables)
                yield replace(
                    base,
                    size=min(tables, end - offset),
                    offset=offset,
                    clock=base.clock + advance,
                    seed_offset=skip,
                )
        return


def _elastic_plan(
    tables,
    multiplier,
    packing,
    matches,
    curriculum,
    eval_through,
    riichi_drill,
    align_from,
):
    """Split immutable full-node jobs only at uncommitted collection boundaries."""
    changes = {}
    for entry in packing.split(","):
        after, factor, workers = map(int, entry.split("x"))
        if (
            after <= max(changes, default=-1)
            or factor not in (1, 2, 4)
            or not 1 <= workers <= 8
        ):
            raise ValueError("invalid WU GPU history")
        changes[after] = factor, workers
    if 0 not in changes or tables % 2048:
        raise ValueError("expected a full-node WU schedule and an initial GPU count")
    jobs = []
    blocks = plan(
        tables, multiplier, "0x4", matches, curriculum, riichi_drill=riichi_drill
    )
    if align_from is not None:
        blocks = _aligned_blocks(blocks, tables, matches, align_from)
    for base in blocks:
        used = 0
        while used < base.size:
            if len(jobs) in changes:
                factor, workers = changes.pop(len(jobs))
            limit = tables // 8 * workers
            offset = base.offset + used
            if base.task == "normal":
                # Keep evaluation counts and seed ranges identical across GPU
                # changes. Session stop requests never alter this split.
                end = eval_through or MATCHES
                if offset < end:
                    boundary = min((offset // MATCHES + 1) * MATCHES, end)
                    limit = min(limit, boundary - offset)
            elif base.extra:
                limit = limit * factor * 5 // 16
            else:
                limit = limit * factor // 2
                if base.task == "riichi_drill":
                    limit -= limit % 24
            size = min(base.size - used, limit)
            seed_offset = base.seed_offset + used
            if base.extra:
                seed_offset += used // 2
            clock = base.clock
            if base.task == "normal":
                advance, seed_offset = divmod(seed_offset, tables)
                clock += advance
            jobs.append(
                replace(
                    base,
                    offset=offset,
                    size=size,
                    extra=size // 2 if base.extra else 0,
                    clock=clock,
                    seed_offset=seed_offset,
                )
            )
            used += size
    if changes:
        raise ValueError("WU GPU change past the end of training")
    return tuple(jobs)


@lru_cache(maxsize=8)
def plan(
    tables=MATCH_BATCH,
    multiplier=1,
    packing="",
    matches=MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
):
    """Interleave drills in proportion to their old frequency within each phase.

    Preserve 8-case pairs, pressure blocks of 32 and the 2:1 yaku split.
    Each offset counts actual examples, including smaller last batches.
    """
    from experiments.mahjong_curriculum import WC_PHASES

    if tables % 256 or not 256 <= tables <= 8192 or multiplier not in (1, 10):
        raise ValueError("invalid WU table count or drill multiplier")
    if matches < 102_400 or matches % 8:
        raise ValueError("--wu-matches must be a multiple of 8, at least 102400")
    if curriculum not in ("phased", "spiral", "none"):
        raise ValueError("unknown WU curriculum")
    elastic = elastic_workers(packing) is not None
    if eval_through is not None and (
        not elastic or not MATCHES <= eval_through <= matches or eval_through % 8
    ):
        raise ValueError(
            "--wu-eval-through requires elastic GPUs and a multiple of 8 from 204800 to --wu-matches"
        )
    if align_from is not None and not (
        elastic
        and eval_through == FTT_FIRST_GOAL
        and matches == MAHJAX_MATCHES
        and eval_through < align_from < matches
        and align_from % MATCHES == 0
    ):
        raise ValueError("invalid WU arena alignment boundary")
    if elastic:
        return _elastic_plan(
            tables,
            multiplier,
            packing,
            matches,
            curriculum,
            eval_through,
            riichi_drill,
            align_from,
        )
    if curriculum == "none":
        # Preserve each shared normal job's seed clock, batch size, phase and
        # offset. Elastic worker changes apply above, on the filtered timeline.
        mixed = plan(
            tables, multiplier, "", matches, "spiral", riichi_drill=riichi_drill
        )
        return tuple(job for job in mixed if job.task == "normal")
    # Each spiral pass gets one fifth of every exercise. Keep the original
    # normal budgets so checkpoints are comparable by actual matches played.
    drills = Counter(t for tasks in WC_PHASES[:-1] for t in tasks if t != "normal")
    passes = len(WC_PHASES) - 1
    if any(n % passes for n in drills.values()):
        raise ValueError("cannot evenly distribute WU drills")
    done = Counter()
    result = []
    for phase, tasks in enumerate((*WC_PHASES, ("normal",))):
        jobs = []
        weights = Counter(tasks)
        if curriculum == "spiral" and phase < passes:
            weights = {
                "normal": weights["normal"],
                **{t: n // passes for t, n in drills.items()},
            }
        budgets = {
            task: freq * 100 * (8 if task == "normal" else 32 * multiplier)
            for task, freq in weights.items()
        }
        extra = RIICHI_EXTRA.get(riichi_drill, 0)
        if extra and phase < passes:
            budgets["riichi_drill"] = extra * multiplier // passes
        for order, (task, total) in enumerate(budgets.items()):
            if phase == len(WC_PHASES):
                total = matches - done["normal"]
            batch = {"normal": tables, "yaku": tables * 5 // 16}.get(task, tables // 2)
            if task == "riichi_drill":
                # Keep triples together even when changing the worker count.
                batch -= batch % 24
            rounds = ceil(total / batch)
            for k in range(rounds):
                # Start each block with a league sample. Keep the same network
                # for an entire collection, including the paired comparisons.
                pos = (k + (0 if task == "normal" else 0.5)) / rounds
                if curriculum == "spiral" and task != "normal":
                    # Keep up to four blocks together for practice packing.
                    pos = (k // 4 + 0.5) / ceil(rounds / 4)
                size = min(batch, total - k * batch)
                jobs.append(
                    (
                        pos,
                        order,
                        Update(
                            phase,
                            task,
                            size,
                            done[task],
                            size // 2 if task == "yaku" else 0,
                        ),
                    )
                )
                done[task] += size
        result.extend(row for _, _, row in sorted(jobs, key=lambda x: x[:2]))
    changes = {}
    for entry in packing.split(",") if packing else ():
        after, factor = map(int, entry.split("x"))
        if after <= max(changes, default=-1) or factor not in (1, 2, 4):
            raise ValueError("invalid WU practice packing history")
        changes[after] = factor
    packed = []
    clock = factor = 1
    # Never move a drill across a real game collection or a phase boundary.
    # Pull from the oldest remaining task in each interval. Decisions depend
    # only on the packing in effect for this update, never a future restart.
    for (_, normal), interval in groupby(
        result, lambda j: (j.phase, j.task == "normal")
    ):
        queues = defaultdict(deque)
        for pos, job in enumerate(interval):
            queues[job.task].append((pos, job))
        while queues:
            factor = changes.pop(len(packed), factor)
            task = min(queues, key=lambda k: queues[k][0][0])
            queue = queues[task]
            n = 1 if normal else min(factor, len(queue))
            parts = [queue.popleft()[1] for _ in range(n)]
            if not queue:
                del queues[task]
            packed.append(
                replace(
                    parts[0],
                    size=sum(x.size for x in parts),
                    extra=sum(x.extra for x in parts),
                    clock=clock,
                )
            )
            clock += n
    if changes:
        raise ValueError("WU packing change past the end of training")
    return tuple(packed)


def repack(packing, completed, factor, workers=None):
    """Replace a still-uncommitted override, retaining all earlier sessions."""
    entries = [e for e in packing.split(",") if e and int(e.split("x")[0]) < completed]
    prior = entries[-1].split("x", 1)[1] if entries else "1"
    layout = str(factor) if workers is None else f"{factor}x{workers}"
    if prior != layout:
        entries.append(f"{completed}x{layout}")
    return ",".join(entries)


def collection_changed(old, new):
    return old.get("wu_packing", "") != new.get("wu_packing", "") or old.get(
        "wu_arena_align_from"
    ) != new.get("wu_arena_align_from")


def plan_options(cfg):
    return {
        "packing": cfg.get("wu_packing", ""),
        "matches": cfg.get("wu_matches", MATCHES),
        "curriculum": cfg.get("wu_curriculum", "phased"),
        "eval_through": cfg.get("wu_eval_through"),
        "align_from": cfg.get("wu_arena_align_from"),
        "riichi_drill": cfg.get("wu_riichi_drill") or "wide",
    }


def from_config(cfg):
    return plan(cfg["wu_tables"], cfg.get("wu_drills", 1), **plan_options(cfg))


def stop_at(jobs, target):
    """Pause at a normal collection boundary, before any subsequent drills."""
    if target <= 0:
        raise ValueError("--until-matches requires a positive cumulative match count")
    for step, job in enumerate(jobs, 1):
        if job.task == "normal" and job.offset + job.size >= target:
            return step, job.offset + job.size
    raise ValueError("--until-matches exceeds the configured --wu-matches")


def job_for(args, index):
    job = from_config(vars(args))[index - 1]
    count = getattr(args, "probe_shards", 0)
    if not count:
        return job
    # Both prefetch and live collection must see exactly the same seeds.
    if index == 1 and job.task == "normal":
        return Update(job.phase, job.task, count, 0)
    if index == 2 and (
        job.task == "yaku" or elastic_workers(getattr(args, "wu_packing", ""))
    ):
        return Update(job.phase, "yaku", 8, 0, 4)
    raise ValueError("unexpected WU probe schedule")


def shape_pass(args, job):
    if job and getattr(args, "wu_curriculum", None) == "spiral":
        from experiments.mahjong_curriculum import SHAPE_DRILLS

        if job.task in SHAPE_DRILLS:
            return job.phase + 1
    return 0


def riichi_offset(args, job):
    if (
        job
        and job.task in ("wait_drill", "riichi_drill")
        and getattr(args, "wu_riichi_drill", None) in RIICHI_EXTRA
    ):
        return job.offset
    return None


def totals(rows):
    return {
        "matches": sum(x.size for x in rows if x.task == "normal"),
        "practice_rounds": sum(x.size + x.extra for x in rows if x.task != "normal"),
    }


@lru_cache(maxsize=8)
def match_counts(
    tables,
    multiplier,
    packing="",
    matches=MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
):
    """Cumulative real games at each update. Drills never advance the LR clock."""
    jobs = plan(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    seen = 0
    progress = []
    for job in jobs:
        if job.task == "normal":
            seen += job.size
        progress.append(seen)
    return tuple(progress)


@lru_cache(maxsize=8)
def match_progress(
    tables,
    multiplier,
    packing="",
    matches=MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
):
    counts = match_counts(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    return tuple(n / matches if n > counts[0] else 0.0 for n in counts)


@dataclass(frozen=True)
class Rates:
    actor: float
    critic: float
    clip: float
    entropy: float


def ftt_rates(seen, horizon, entropy=0.03, final_entropy=0.005):
    """FTT Appendix C.3, using normal hanchans for the iteration clock.

    WU keeps its own entropy bonus on the same long match horizon.
    """
    if horizon <= 0 or seen < 0:
        raise ValueError("invalid FTT match clock")
    f = min(1.0, horizon / (4 * seen)) if seen else 1.0
    t = min(1.0, seen / horizon)
    return Rates(
        FTT_LR * f,
        FTT_LR * f**0.5,
        FTT_CLIP * f,
        entropy if final_entropy is None else (1 - t) * entropy + t * final_entropy,
    )


def ftt_update(args, i):
    seen = match_counts(args.wu_tables, args.wu_drills, **plan_options(vars(args)))[
        i - 1
    ]
    if getattr(args, "probe_shards", 0):
        seen = args.probe_shards
    return ftt_rates(seen, args.wu_lr_horizon, args.entropy_coef, args.final_entropy)


def describe_ftt(matches, horizon, predictor_factor=1.0):
    end = ftt_rates(matches, horizon)
    print(
        f"FTT  일반 {horizon:,}반장 기준  {horizon / 4:,.0f}반장까지 LR {FTT_LR:g}  클립 {FTT_CLIP:g}  연습 중 유지"
    )
    print(
        f"실행 목표 {matches:,}반장 시점  Actor LR {end.actor:.6g}  상대 예측기 LR {end.actor * predictor_factor:.6g}  Critic LR {end.critic:.6g}  클립 {end.clip:.5g}  엔트로피 계수 {end.entropy:.6g}"
    )


def learning_rate(args, i):
    if getattr(args, "wu_lr", None) == "ftt":
        return ftt_update(args, i).actor
    if args.final_lr is None:
        return args.lr
    t = match_progress(args.wu_tables, args.wu_drills, **plan_options(vars(args)))[
        i - 1
    ]
    return (1 - t) * args.lr + t * args.final_lr


def use_ddp(devices, start, critic_mode):
    """VRPO's DDP wrapper handles the heads unused by single-seat drills."""
    return (
        devices > 1
        and os.getenv("WU_DDP") == "1"
        and (
            start == "normal"
            or (critic_mode == "vrpo" and os.getenv("WU_PRACTICE_DDP", "1") == "1")
        )
    )


def review_batch(microbatch, devices):
    """Use at most one GPU's usual PPO forward budget for PRISM review."""
    sizes = (128, 256, 512, 1024)
    default = max((n for n in sizes if n * devices <= microbatch), default=128)
    size = int(os.getenv("WU_REVIEW_BATCH", default))
    if size not in sizes:
        raise ValueError("WU_REVIEW_BATCH must be 128, 256, 512 or 1024")
    return size


def optimizer_batch(mode, start, epochs, minibatch, practice_minibatch=None):
    """Keep practice optimizer steps independent of the per-forward limit."""
    if start != "normal":
        return epochs, practice_minibatch or minibatch
    if mode == "mahjax":
        return 1, 8192
    return epochs, minibatch


def plan_fields(jobs):
    normal = [i for i, job in enumerate(jobs, 1) if job.task == "normal"]
    return {
        "updates": len(jobs),
        "paired_wall_from": normal[1],
        "tempo_from": normal[1],
        "tactics_prism_from": normal[1],
        "rare_prism_from": normal[1],
        "defense_prism_from": normal[4],
    }


def configure(args):
    if not (
        args.decision_tokens
        and args.practice_from_matches
        and args.expanded_drills
        and args.review_contrasts
        and not args.practice_updates
        and not args.schedule_updates
    ):
        raise ValueError("--wu-tables requires the complete WU training recipe")
    jobs = from_config(vars(args))
    if getattr(args, "wu_lr", None) == "ftt":
        args.lr, args.final_lr = FTT_LR, None
    vars(args).update(plan_fields(jobs))
    args.batch, args.drill_batch, args.yaku_extra = (
        args.wu_tables,
        args.wu_tables // 2,
        args.wu_tables * 5 // 32,
    )
    args.minibatch = PPO_BATCH
    # Bound persistent league storage for extended practice.
    args.save_every = max(args.save_every, ceil(jobs[-1].clock / 128))


def describe_riichi(jobs):
    if not totals(jobs)["practice_rounds"]:
        print("커리큘럼 대조군  연습 없음  일반 대국만 진행")
        return
    wide = sum(j.size for j in jobs if j.task == "wait_drill") // 8
    per = wide + sum(j.size for j in jobs if j.task == "riichi_drill") // 3
    n = wide + 3 * per
    gaps = "/".join(f"{(per + 2 - i) // 3:,}" for i in range(3))
    print(
        f"리치 판단 {n:,}국 (연습의 {n / totals(jobs)['practice_rounds']:.1%})  "
        f"친 2순 다면대기 {wide:,}국  상대 노텐·다마텐·리치 각 {per:,}국  노텐 1·2·3샨텐 {gaps}국"
    )


def describe(
    tables,
    multiplier,
    suite="standard",
    packing="",
    matches=MATCHES,
    curriculum="phased",
    until_matches=None,
    eval_through=None,
    riichi_drill="wide",
    origin=None,
    legacy_through=0,
    align_from=None,
):
    from experiments.mahjong_wu_evaluation import (
        FINAL_GAMES,
        fork_plan,
        long_arena,
        stages,
    )

    jobs = plan(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    until = len(jobs)
    if until_matches is not None:
        until, pause = stop_at(jobs, until_matches)
        print(f"이번 실행  일반 누적 {pause:,}반장  {until:,}회 저장 후 정지")
    for phase, name in enumerate(PHASES):
        if curriculum == "none":
            name = "일반 대국만"
        elif curriculum == "spiral" and phase < 5:
            name = f"순환 {phase + 1}차"
        rows = [x for x in jobs if x.phase == phase]
        budget = totals(rows)
        print(
            f"{phase + 1}. {name}  {len(rows)}회 갱신  연습 {budget['practice_rounds']:,}국  일반 {budget['matches']:,}반장"
        )
    print(f"총 {len(jobs)}회 갱신  {totals(jobs)}")
    if riichi_drill in RIICHI_EXTRA:
        describe_riichi(jobs)
    schedule = stages(
        tables,
        multiplier,
        suite,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
        legacy_through=legacy_through,
    )
    for stage in fork_plan(schedule, origin):
        if stage.pairs and stage.step <= until:
            print(
                f"중간 아레나 {stage.step}회  일반 {stage.matches:,}반장 ",
                ", ".join(f"{n} {p * 2}반장" for n, p in stage.pairs),
            )
    if long_arena(matches, eval_through):
        print(
            f"최종 아레나  일반 {matches:,}반장  상대당 기본 {FINAL_GAMES:,}반장  별도 시드"
        )
    for step, filename in milestones(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    ).items():
        print(f"저장 {step}회  일반 {totals(jobs[:step])['matches']:,}반장  {filename}")


@lru_cache(maxsize=8)
def milestones(
    tables,
    multiplier=1,
    packing="",
    matches=MATCHES,
    curriculum="phased",
    eval_through=None,
    riichi_drill="wide",
    align_from=None,
):
    jobs = plan(
        tables,
        multiplier,
        packing,
        matches,
        curriculum,
        eval_through,
        riichi_drill,
        align_from,
    )
    return {
        sum(x.phase <= end for x in jobs): name
        for end, name in (
            (4, "curriculum.pt"),
            (5, "hanchan-102400.pt"),
            (6, "model.pt"),
        )
    }
