"""Compact terminal views of WU records. No training dependencies or file writes."""

import re
import shutil
import time
from collections import Counter
from statistics import median
from unicodedata import east_asian_width

from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_progress import STAGES, STALE_SECONDS

TASKS = {
    "normal": "일반 대국",
    "yaku": "역",
    "tenpai": "텐파이",
    "one_away": "1샨텐",
    "mixed": "혼합",
    "wait_drill": "다면대기",
    "kokushi_drill": "국사무쌍",
    "yao9_drill": "구종구패",
    "call_drill": "울기",
    "endgame": "종반",
    "extension_drill": "연장",
    "pressure_drill": "점수차",
    "defense": "수비",
    "dora_drill": "도라",
    "tsumo_drill": "쯔모",
}


def cells(text):
    return sum(2 if east_asian_width(c) in ("W", "F") else 1 for c in text)


def duration(seconds):
    m, s = divmod(max(0, round(seconds)), 60)
    if m >= 60:
        return f"{m // 60}시간 {m % 60}분"
    return f"{m}분 {s}초" if m else f"{s}초"


class Panel:
    """Wrap at metric boundaries, including on terminals with double-width Hangul."""

    def __init__(self, columns=None):
        self.width = min(100, (columns or shutil.get_terminal_size().columns) - 1)
        self.lines = []

    def add(self, label, *fields):
        prefix = label + " " * max(2, 9 - cells(label))
        line = prefix
        for field in fields:
            if not field:
                continue
            parts = [field] if cells(field) <= self.width - 9 else field.split()
            for j, part in enumerate(parts):
                if cells(line + part) > self.width and line != prefix:
                    self.lines.append(line.rstrip())
                    line = " " * 9
                line += part + ("  " if j == len(parts) - 1 else " ")
        self.lines.append(line.rstrip())

    def header(self, stamp, step, schedule, state):
        name = ""
        if step < len(schedule):
            task = schedule[step]
            name = TASKS.get(task, task)
            if task != "normal":
                name = f"연습 · {name}"
        self.lines.append("-" * self.width)
        self.add("WU", stamp, f"저장 {step:,}/{len(schedule):,}", name, state)

    def elapsed(self, started, modified):
        # A resumed session may start much later than its last checkpoint.
        # Keep downtime out of the session timer.
        now = time.time()
        fields = []
        if started is not None:
            fields.append(f"이번 실행 {duration(now - started)}")
        if modified is not None:
            fields.append(f"마지막 저장 후 {duration(now - modified)}")
        if fields:
            self.add("경과", *fields)

    def live(self, records):
        groups = {}
        for i, row in records:
            age = max(0, round(time.time() - row["time"]))
            stale = age >= STALE_SECONDS
            last = f"보고 지연 {duration(age)}" if stale else f"{age}초 전"
            phase = row["phase"]
            stats = row.get("latency", {})
            parts = []
            if "total" in row:
                unit = (
                    "지점" if phase.startswith("PRISM") else "행" if i is None else ""
                )
                parts.append(
                    f"{row['current']:,}/{row['total']:,}{unit} ({row['current'] / max(row['total'], 1):.1%})"
                )
            elif "tables" in row:
                parts.extend(
                    (
                        f"{row['done']:,}/{row['tables']:,}{row['unit']}",
                        f"정산 {row['rounds']:,}국",
                        f"{row['steps']:,}스텝",
                    )
                )
            if row.get("prism_rollouts"):
                parts.append(f"{row['prism_rollouts']:,}분기")
            if not stale and stats.get("batches") and stats["seconds"] > 0:
                groups.setdefault(phase, []).append(stats)
                parts.append(f"{stats['steps'] / stats['seconds']:,.0f}/s")
            label = "학습" if i is None else f"수집 {i + 1}"
            self.add(label, phase.replace(" epoch", ""), *parts, last)
            if not stale and (ppo := row.get("ppo")):
                speed = ppo.get("rows_per_second", 0)
                if speed:
                    left = (row["total"] - row["current"]) / speed
                    batch = f"배치 상한 {ppo['microbatch']:,}행"
                    if bounds := ppo.get("batch_range"):
                        lo, hi = bounds
                        rows = f"{hi:,}" if lo == hi else f"{lo:,}~{hi:,}"
                        batch = f"순전파 {rows}행"
                    self.add(
                        "속도",
                        f"{speed:,.0f}행/s",
                        f"PPO 잔여 약 {duration(left)}",
                        batch,
                        ("예측기 학습" if ppo["predictor_training"] else "예측기 고정")
                        if "predictor_training" in ppo
                        else "",
                    )
                timings = ppo.get("ms_per_step", {})
                costs = [
                    f"{name} {timings[k]:.0f}ms"
                    for k, name in (
                        ("forward", "순전파"),
                        (
                            "backward",
                            "역전파·DDP" if ppo.get("backend") == "ddp" else "역전파",
                        ),
                        ("rollin", "롤인"),
                    )
                    if k in timings
                ]
                if costs:
                    self.add("최적화", *costs)
            if mix := row.get("prism_data"):
                n = mix["original"] + mix["rollin"]
                share = (mix["roots"] + mix["rollin"]) / max(1, n)
                self.add(
                    "PRISM",
                    f"비교 {mix['roots']:,}행",
                    f"롤인 +{mix['rollin']:,}행",
                    f"학습행 비중 {share:.2%}",
                )
        for phase, group in groups.items():
            self.timing(phase if len(groups) > 1 else "속도", group)

    def timing(self, label, group):
        batches = sum(s["batches"] for s in group)
        elapsed = sum(s["seconds"] for s in group)
        speed = sum(s["steps"] / s["seconds"] for s in group)
        p95 = max(s["p95_ms"] for s in group)
        self.add(
            label,
            f"합계 {speed:,.0f}스텝/s",
            f"배치 평균 {elapsed * 1000 / batches:.0f}ms",
            f"p95 최대 {p95:.0f}ms",
        )
        names = STAGES | {"inference": "추론", "review_mirror": "검토 복사"}
        totals = Counter()
        for s in group:
            totals.update(s.get("wall", {}))
        gc = sum(s.get("gc_seconds", 0) for s in group)
        if totals:
            self.add(
                "시간",
                *(
                    f"{names.get(k, k)} {v / elapsed:.0%}"
                    for k, v in totals.most_common(3)
                ),
                f"(GC 포함 {gc / elapsed:.0%})" if gc / elapsed >= 0.01 else "",
            )

    def devices(self, line):
        # Preserve the full nvidia-smi sample in devices.jsonl.
        entries = []
        for item in line.split("  "):
            match = re.fullmatch(r"GPU(\d+) (\d+)% (\d+)/(\d+) MiB ([\d.]+) W", item)
            if match:
                i, util, used, total, power = match.groups()
                item = f"GPU{i} {util}%  {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GiB  {float(power):.0f}W"
            entries.append(item)
        self.add("장치", *entries)

    def saved(self, rows, info):
        stats = review.summary(rows, len(info["schedule"]))
        a = stats["all"]
        goals = info["goals"]
        self.add(
            "누적",
            f"일반 {a['matches']:,}/{goals['matches']:,}반장",
            f"연습 {a['practice_rounds']:,}/{goals['practice_rounds']:,}국",
        )
        if not rows:
            return
        if rows[0].get("metrics_incomplete"):
            self.add("참고", "첫 갱신 상세 통계 누락")
        for label, key in (("최근 일반", "recent_normal"), ("연습", "practice")):
            s = stats[key]
            if s["seat_rounds"]:
                self.add(
                    label,
                    f"{s['rounds']:,}국",
                    f"화료 {s['win_rate']:.2%}",
                    f"방총 {s['deal_in_rate']:.2%}",
                    f"유국 텐파이 {s['draw_tenpai_rate']:.2%}"
                    if s["draw_tenpai_rate"] is not None
                    else "",
                )
        r = rows[-1]
        fields = [
            f"{name} {r[k]:.3g}"
            for k, name in (
                ("lr", "LR"),
                ("actor", "Actor"),
                ("critic", "Critic"),
                ("approx_kl", "KL"),
            )
            if r.get(k) is not None
        ]
        if "prism_training_share" in r:
            fields.append(f"PRISM {r['prism_training_share']:.1%}")
        if fields:
            self.add("직전", *fields)
        if (eta := remaining(rows, info["schedule"])) is not None:
            self.add("예상", f"전체 잔여 약 {duration(eta)}")

    def __str__(self):
        return "\n".join(self.lines)


def remaining(rows, schedule):
    # A normal update and a practice update have very different wall times.
    samples = {True: [], False: []}
    prev = 0
    for row in rows:
        samples[row["start"] == "normal"].append(row["seconds"] - prev)
        prev = row["seconds"]
    upcoming = [stage == "normal" for stage in schedule[len(rows) :]]
    if upcoming and all(len(samples[k]) >= 2 for k in set(upcoming)):
        return sum(median(samples[k][-8:]) for k in upcoming)
