"""WU's large, seed-stable curriculum. Budgets count hands and matches, not updates."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

MATCH_BATCH = 2048
WINDOW = 256
PPO_BATCH = 2048
MICRO_BATCH = 256
PRISM_BATCH = 1024
PHASES = (
    "역·텐파이",
    "조패·다면대기",
    "울기·구종구패",
    "점수·연장",
    "공수·도라",
    "일반 전환",
    "추가 자기대국",
)


@dataclass(frozen=True)
class Update:
    phase: int
    task: str
    size: int
    offset: int
    extra: int = 0


@lru_cache(maxsize=8)
def plan(tables=MATCH_BATCH, multiplier=1):
    """Interleave drills in proportion to their old frequency within each phase.

    Preserve 8-case pairs, pressure blocks of 32 and the 2:1 yaku split.
    Each offset counts actual examples, including smaller last batches.
    """
    from experiments.mahjong_curriculum import WC_PHASES

    if tables % 256 or not 256 <= tables <= 8192 or multiplier not in (1, 10):
        raise ValueError("invalid WU table count or drill multiplier")
    done = Counter()
    result = []
    for phase, tasks in enumerate((*WC_PHASES, ("normal",) * 128)):
        jobs = []
        for order, (task, freq) in enumerate(Counter(tasks).items()):
            total = freq * 100 * (8 if task == "normal" else 32 * multiplier)
            batch = {"normal": tables, "yaku": tables * 5 // 16}.get(task, tables // 2)
            rounds = ceil(total / batch)
            for k in range(rounds):
                # Start each block with a league sample. Keep the same network
                # for an entire collection, including the paired comparisons.
                pos = (k + (0 if task == "normal" else 0.5)) / rounds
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
        result.extend(row for _, _, row in sorted(jobs))
    return tuple(result)


def job_for(args, index):
    job = plan(args.wu_tables, args.wu_drills)[index - 1]
    count = getattr(args, "probe_shards", 0)
    if not count:
        return job
    # Both prefetch and live collection must see exactly the same seeds.
    if index == 1 and job.task == "normal":
        return Update(job.phase, job.task, count, 0)
    if index == 2 and job.task == "yaku":
        return Update(job.phase, job.task, 8, 0, 4)
    raise ValueError("unexpected WU probe schedule")


def totals(rows):
    return {
        "matches": sum(x.size for x in rows if x.task == "normal"),
        "practice_rounds": sum(x.size + x.extra for x in rows if x.task != "normal"),
    }


@lru_cache(maxsize=8)
def match_progress(tables, multiplier):
    """Cumulative real games at each update. Drills never advance the LR clock."""
    jobs = plan(tables, multiplier)
    target = totals(jobs)["matches"]
    seen = 0
    progress = []
    for job in jobs:
        if job.task == "normal":
            seen += job.size
        # Start at the specified peak, then use the cumulative match count
        # including the batch being optimized, through the final update.
        progress.append(seen / target if seen > jobs[0].size else 0.0)
    return tuple(progress)


def learning_rate(args, i):
    if args.final_lr is None:
        return args.lr
    t = match_progress(args.wu_tables, args.wu_drills)[i - 1]
    return (1 - t) * args.lr + t * args.final_lr


def optimizer_batch(mode, start, epochs, minibatch):
    """Only adopt MahJax's PPO pass count and global batch for autonomous games."""
    if mode == "mahjax" and start == "normal":
        return 1, 8192
    return epochs, minibatch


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
    jobs = plan(args.wu_tables, args.wu_drills)
    args.updates = len(jobs)
    args.batch, args.drill_batch, args.yaku_extra = (
        args.wu_tables,
        args.wu_tables // 2,
        args.wu_tables * 5 // 32,
    )
    args.minibatch = PPO_BATCH
    # Bound persistent league storage for extended practice.
    args.save_every = max(args.save_every, ceil(len(jobs) / 128))
    # The first four normal collections already provide thousands of real
    # games. Keep learner feedback active during the subsequent drills.
    normal = [i for i, job in enumerate(jobs, 1) if job.task == "normal"]
    args.paired_wall_from = args.tempo_from = normal[1]
    args.tactics_prism_from = args.rare_prism_from = normal[1]
    args.defense_prism_from = normal[4]


def describe(tables, multiplier, suite="all"):
    from experiments.mahjong_wu_evaluation import stages

    jobs = plan(tables, multiplier)
    for phase, name in enumerate(PHASES):
        rows = [x for x in jobs if x.phase == phase]
        budget = totals(rows)
        print(
            f"{phase + 1}. {name}  {len(rows)}회 갱신  연습 {budget['practice_rounds']:,}국  일반 {budget['matches']:,}반장"
        )
    print(f"총 {len(jobs)}회 갱신  {totals(jobs)}")
    for stage in stages(tables, multiplier, suite):
        if stage.pairs:
            print(
                f"중간 아레나 {stage.step}회  일반 {stage.matches:,}반장 ",
                ", ".join(f"{n} {p * 2}반장" for n, p in stage.pairs),
            )
    for step, filename in milestones(tables, multiplier).items():
        print(f"저장 {step}회  일반 {totals(jobs[:step])['matches']:,}반장  {filename}")


@lru_cache(maxsize=8)
def milestones(tables, multiplier=1):
    jobs = plan(tables, multiplier)
    return {
        sum(x.phase <= end for x in jobs): name
        for end, name in (
            (4, "curriculum.pt"),
            (5, "hanchan-102400.pt"),
            (6, "model.pt"),
        )
    }
