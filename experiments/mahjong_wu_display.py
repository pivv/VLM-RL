"""Compact terminal views of WU records. No training dependencies or file writes."""

import re
import shutil
import time
from collections import Counter
from itertools import islice
from statistics import median
from unicodedata import east_asian_width

from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_profile import (
    acceleration,
    acceleration_text,
    learner_detail,
    tower_ms,
    tower_text,
)
from experiments.mahjong_wu_progress import STAGES, STALE_SECONDS
from experiments.mahjong_wu_push_fold import DECISIONS

TASKS = {
    "normal": "일반 대국",
    "yaku": "역",
    "tenpai": "텐파이",
    "one_away": "1샨텐",
    "mixed": "혼합",
    "wait_drill": "다면대기",
    "riichi_drill": "리치 판단",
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


def watch_width():
    # Leave the last cell free. Some watch/terminal combinations wrap there.
    return shutil.get_terminal_size().columns - 1


def watch_line(text):
    width = watch_width()
    line = ""
    for word in text.split():
        if line and cells(line) + cells(word) + 1 > width:
            print(line)
            line = ""
        line = f"{line} {word}" if line else word
    if line:
        print(line)


def _align_values(values):
    """Keep both sides of a probability pair or AUC/count aligned."""
    right = max((cells(v.split("/")[1]) for v in values if "/" in v), default=0)
    if not right:
        return values
    aligned = []
    for value in values:
        left, sep, tail = value.partition("/")
        aligned.append(
            left + sep + " " * (right - cells(tail)) + tail if sep else value
        )
    return aligned


def print_table(title, rows, *, label_width=0):
    """Drop unmeasured rows/columns and break wide tables between fields."""
    rows = {k: v for k, v in rows.items() if any(x != "-" for x in v.values())}
    if not rows:
        return
    width = watch_width()
    label_width = max(label_width, cells(title), *map(cells, rows))
    labels = [title, *rows]
    fields = []
    for field in next(iter(rows.values())):
        values = [r[field] for r in rows.values()]
        if all(x == "-" for x in values):
            continue
        items = [field, *_align_values(values)]
        size = max(map(cells, items))
        fields.append((size, [" " * (size - cells(v)) + v for v in items]))
    while fields:
        # Reserve a visible separator after the label even in a narrow pane.
        available = width - label_width - 3
        count, used = 1, fields[0][0]
        for size, _ in fields[1:]:
            if used + count + size > available:
                break
            count += 1
            used += size
        gap = "  " if used + 2 * (count - 1) <= available else " "
        group, fields = fields[:count], fields[count:]
        for i, label in enumerate(labels):
            if i and all(values[i].strip() == "-" for _, values in group):
                continue
            prefix = label + " " * (label_width - cells(label))
            print(prefix + " | " + gap.join(values[i] for _, values in group))


def duration(seconds):
    m, s = divmod(max(0, round(seconds)), 60)
    if m >= 60:
        return f"{m // 60}시간 {m % 60}분"
    return f"{m}분 {s}초" if m else f"{s}초"


def phase_name(phase):
    if phase in ("PRISM 후보 평가", "PRISM 정산"):
        return "PRISM"
    if phase.startswith("PPO"):
        return "PPO"
    return {"자기대국": "일반", "수집 결과 압축": "압축"}.get(phase, phase)


def peak_memory(row):
    """Per-process allocator peaks. DDP ranks and collectors own different pools."""
    peaks = {}
    for i, phases in enumerate(row.get("collector_latency", [])):
        for phase, data in phases.items():
            if data.get("peak_mib") is not None:
                name = {"practice": "연습", "normal": "일반", "prism": "PRISM"}.get(
                    phase, phase
                )
                peaks.setdefault(name, {})[data.get("device", i)] = data["peak_mib"]
    if learner := row.get("ppo_timing", {}).get("peak_mib"):
        peaks["PPO"] = dict(enumerate(learner))
    return peaks


def predictor_rows(rows):
    """Practice keeps the predictor fixed. Only include measured normal updates."""
    for row in reversed(rows):
        if row.get("start") == "normal" and row.get("predictor_metrics"):
            yield row["iteration"], row["predictor_metrics"]


def predictor_summary(rows):
    sample = next(predictor_rows(rows), None)
    if sample is None:
        return ()
    step, metrics = sample
    fields = []
    for key, name in (
        ("tenpai", "텐파이"),
        ("wait_ready", "대기"),
        ("ron_ready", "론"),
    ):
        value = metrics.get(key, {}).get("auc")
        if value is not None:
            fields.append(f"{name} {value:.3f}")
    if fields:
        fields.insert(0, f"{step}회 AUC")
    mae = metrics.get("win_points", {}).get("mae")
    if mae is not None:
        if not fields:
            fields.append(f"{step}회")
        fields.append(f"타점 MAE {mae:,.0f}점")
    return fields


def _brief_updates(rows):
    """Latest match and practice, plus a like-sized wait drill before/after."""
    latest = {}
    waits = []
    for r in rows:
        if r.get("metrics_incomplete"):
            continue
        latest["normal" if r["start"] == "normal" else "practice"] = r
        if r["start"] == "wait_drill" and r.get("practice_rounds"):
            waits.append(r)
    if waits:
        size = max(r["practice_rounds"] for r in waits)
        same = [r for r in waits if r["practice_rounds"] == size]
        latest["wait"] = same[-1]
        if len(same) > 1:
            latest["prior"] = same[-2]
    return sorted({r["iteration"]: r for r in latest.values()}.items())


def review_times(row):
    before = row.get("prism_before_seconds")
    after = row.get("prism_after_seconds")
    if before is None or after is None:
        return []
    fields = [f"PRISM 사전 {before:.1f}초", f"사후 {after:.1f}초"]
    if size := row.get("prism_review_batch"):
        fields.append(f"최대 {size:,}행")
    if row.get("checkpoint_seconds") is not None:
        fields.append(f"저장 {row['checkpoint_seconds']:.2f}초")
    return fields


def show_brief(out, rows, last):
    """One screen for sharing results, without device samples or training imports."""
    from experiments.mahjong_wu_evaluation import arena_lines, arena_status

    if not rows:
        print("저장 완료된 갱신이 없습니다.")
        return
    step = rows[-1]["iteration"]
    panel = Panel(columns=80)
    panel.add(
        "WU",
        f"저장 {step:,}회",
        f"일반 {sum(r.get('matches', 0) for r in rows):,}반장",
        f"연습 {sum(r.get('practice_rounds', 0) for r in rows):,}국",
    )
    window = rows[-last:]
    for i, r in _brief_updates(window):
        normal = r["start"] == "normal"
        name = "일반" if normal else TASKS.get(r["start"], r["start"])
        count = (
            f"{r.get('matches', 0):,}반장"
            if normal
            else f"{r.get('practice_rounds', 0):,}국"
        )
        times = [
            f"{label}{r[key]:.1f}초"
            for key, label in (
                ("update_seconds", ""),
                ("collect_seconds", "수집 "),
                ("ppo_update_seconds", "PPO "),
                ("collector_finish_spread_seconds", "시차 "),
            )
            if r.get(key) is not None
        ]
        panel.add(f"{i}회", f"{name} {count}", *times)
        t = r.get("ppo_timing") or {}
        detail = []
        if t:
            mode = "DDP" if t.get("backend") == "ddp" else "기본"
            size = r.get("ppo_minibatch") or t.get("optimizer_minibatch")
            detail.append(f"{mode} 최대 {size:,}행" if size else mode)
            if speed := t.get("rows_per_second"):
                detail.append(f"{speed:,.0f}행/s")
            if bounds := t.get("rank_batch_range"):
                detail.append(f"GPU당 {bounds[0]:,}~{bounds[1]:,}행")
        if r.get("prism_after_play_seconds") is not None:
            detail.append(f"잔여분기 {r['prism_after_play_seconds']:.1f}초")
        if detail:
            panel.add("", *detail)
        if normal and (fields := review_times(r)):
            if r.get("matches") and r.get("update_seconds", 0) > 0:
                fields.append(f"{r['matches'] / r['update_seconds']:.2f}반장/s")
            panel.add("", *fields)
    if summary := predictor_summary(window):
        panel.add("예측기", *summary)
        _, metrics = next(predictor_rows(window))
        fields = []
        for key, label in (("ron_quiet", "비리치"), ("ron_riichi", "리치")):
            item = metrics.get(key, {})
            if item.get("auc") is not None:
                fields.append(
                    f"{label} {item['auc']:.3f} ({item['positive']:,}/{item['n']:,})"
                )
        if fields:
            panel.add("미확인", "론 AUC", *fields)
        for key, label in (
            ("hand_ron", "텐파이 상대"),
            ("no_safe_riichi", "안전패 없는 리치"),
        ):
            item = metrics.get(key, {})
            if item.get("n"):
                panel.add(
                    "손패",
                    label,
                    f"대기 AUC {item['wait_auc']:.3f}",
                    f"론 AUC {item['ron_auc']:.3f}",
                    f"{item['n']:,}건",
                )
    else:
        panel.add("예측기", "구간 내 측정값 없음")
    manifest = out / "run.json"
    status = arena_status(
        out, review.read(manifest) if manifest.is_file() else {}, step
    )
    for line in arena_lines(status, 2):
        panel.add("아레나", line)
    if not status["results"] and not status["next"]:
        panel.add("아레나", "결과 없음")
    print(panel)


RESPONSE_ARMS = (
    ("hold", "보류"),
    ("reach", "선언"),
    ("pass", "울기 패스"),
    ("chi", "치"),
    ("pon", "퐁"),
    ("open", "대명깡"),
    ("push", "밀기"),
    ("fold", "내리기"),
)


def _percent(n, d):
    return f"{n / d:.1%}" if d else "-"


def decision_rates(r, *, detail=False, selfplay=False):
    """Use identical offer denominators for arena and training decisions."""

    def counts(groups):
        return [
            sum(r.get(f"riichi.choice.{g}.{arm}.offers", 0) for g in groups)
            for arm in ("declare", "hold", "other")
        ]

    n = r.get("offers.riichi")
    quiet = counts(("closed", "open"))
    reach = counts(("reach",))
    declared, held, other = (a + b for a, b in zip(quiet, reach, strict=True))
    # A window can straddle the introduction of the choice counters.
    known = declared + held + other == n
    values = {
        "리치 기회": f"{n:,}" if n is not None else "-",
        "선언율": _percent(r.get("actions.riichi", 0), n),
        "같은 패 보류율": _percent(held, n) if known else "-",
        "기타율": _percent(other, n) if known else "-",
    }
    if detail:
        values["선언/(선언+보류)"] = (
            _percent(declared, declared + held) if known else "-"
        )
    values["첫 기회 선언율"] = _percent(
        r.get("riichi.first_declared", 0), r.get("riichi.first")
    )

    def first_hold(field):
        return sum(
            r.get(f"riichi.choice.{g}.hold.{field}", 0)
            for g in ("closed", "open", "reach")
        )

    holds = first_hold("first") if known else None
    values["첫 보류 후 선언율"] = _percent(first_hold("redeclaration"), holds)
    if selfplay:
        for field, label in (
            ("same_hand", "보류 후 같은 손패 리치"),
            ("same_discard", "보류 후 같은 타패 리치"),
            ("same_wait", "보류 후 같은 대기 리치"),
        ):
            if detail or field != "same_wait":
                value = r.get("riichi.hold." + field)
                values[label] = _percent(value, holds) if value is not None else "-"
        if detail:
            values["첫 기회 보류 건수"] = f"{holds:,}" if holds is not None else "-"
    for label, choices in (("상대 리치 없음", quiet), ("상대 리치 있음", reach)):
        total = sum(choices) if known else 0
        values[label + " 선언율"] = _percent(choices[0], total)
        if detail:
            values[label + " 보류율"] = _percent(choices[1], total)
    return values


def _selfplay_column(r, *, compact=False):
    seats = r.get("seat_rounds")
    declared = r.get("riichi.declared", 0)
    direct = r.get("riichi.direct", 0)
    moves = [r.get("riichi.facing." + k, 0) for k in DECISIONS[2:]]
    offers = r.get("riichi.ankan.offers")
    taken = r.get("riichi.ankan.taken", 0)
    ankan = (
        "미기록"
        if offers is None
        else "기회 0"
        if offers == 0
        else _percent(taken, offers)
    )
    values = {
        "화료율": _percent(r.get("wins", 0), seats),
        "방총률": _percent(r.get("dealt_in", 0), seats),
        "리치율(좌석·국)": _percent(r.get("actions.riichi", 0), seats),
        "리치 후 안깡 선택률": ankan,
        "유국 텐파이율": _percent(r.get("tenpai", 0), r.get("draw_seats")),
        "치 선택률": _percent(r.get("actions.chi", 0), r.get("offers.chi")),
        "퐁 선택률": _percent(r.get("actions.pon", 0), r.get("offers.pon")),
        **decision_rates(r, detail=not compact, selfplay=True),
        "선언패 방총률": _percent(direct, declared),
        "선언 통과 후 방총률": _percent(r.get("riichi.later", 0), declared - direct),
        "상대 리치 안전패 선택": _percent(sum(moves[2:]), sum(moves)),
    }
    if not compact:
        values["구종구패 선언율"] = _percent(
            r.get("actions.yao9", 0), r.get("offers.yao9")
        )
        values["리치 후 안깡 기회"] = f"{offers:,}" if offers is not None else "-"
        values["리치 후 안깡 실행"] = f"{taken:,}" if offers is not None else "-"
    return values


def _show_yao9(rows, totals, compact):
    offers = totals.get("offers.yao9", 0)
    taken = totals.get("actions.yao9", 0)
    measured = sum("offers.yao9.9" in r for r in rows)
    rates = {}
    table = {}
    for n in range(9, 14):
        count = totals.get(f"offers.yao9.{n}", 0)
        declared = totals.get(f"actions.yao9.{n}", 0)
        rates[n] = _percent(declared, count)
        table[f"{n}종"] = {
            "기회": f"{count:,}",
            "선언": f"{declared:,}",
            "속행": f"{count - declared:,}",
            "선언율": rates[n],
        }
    rate = _percent(taken, offers)
    if compact:
        if not measured:
            watch_line(f"구종구패 선언 {taken:,}/{offers:,} ({rate})  종별 미기록")
            return
        scope = f"종별 {measured}/{len(rows)}회 " if measured < len(rows) else ""
        values = " ".join(f"{n}종 {rates[n]}" for n in rates)
        watch_line(f"구종구패 {rate}  {scope}{values}")
        return
    print(
        f"구종구패 선언 {taken:,}/{offers:,} ({rate})  종별 기록 {measured}/{len(rows)}갱신"
    )
    if measured:
        print_table("요구패 종류", table)
    else:
        print("요구패 종류별 집계는 새 수집기의 일반 갱신부터 표시")


def _show_south4(rows, c, compact):
    measured = sum("south4.hands" in r for r in rows)
    if not measured:
        if not compact:
            print("남4국 화료 거부·방총 후 순위는 새 수집기의 일반 갱신부터 집계")
        return

    def report(ranks):
        row = {}
        for kind, label in (("ron", "론"), ("tsumo", "쯔모")):
            keys = [f"south4.{kind}.{rank}." for rank in ranks]
            totals = []
            for phase in ("end", "continue"):
                n = sum(c[k + phase] for k in keys)
                passed = sum(c[k + phase + ".pass"] for k in keys)
                totals.append((passed, n))
            passed, n = map(sum, zip(*totals, strict=True))
            row[label + " 거부/기회"] = f"{passed:,}/{n:,}"
            row[label + " 거부율"] = _percent(passed, n)
            row[label + " 종국 거부/기회"] = f"{totals[0][0]:,}/{totals[0][1]:,}"
        keys = [f"south4.deal_in.{rank}" for rank in ranks]
        n = sum(c[k] for k in keys)
        stay = sum(c[k + ".stay"] for k in keys)
        ended = sum(c[k + ".stay_end"] for k in keys)
        row["유지/방총"] = f"{stay:,}/{n:,}"
        row["유지율"] = _percent(stay, n)
        row["유지·종국"] = f"{ended:,}"
        return row

    total = report(range(1, 5))
    if compact:
        scope = f" {measured}/{len(rows)}회" if measured < len(rows) else ""
        watch_line(
            f"남4{scope} 순위 유지 시 거부  론 {total['론 거부율']} 쯔모 {total['쯔모 거부율']}"
            f"  방총 후 유지 {total['유지/방총']}"
        )
        return
    print(
        f"남4국 {c['south4.hands']:,}국  기록 {measured}/{len(rows)}갱신  선택 직전 본인 순위별"
    )
    print(
        "화료는 우라 제외 단독 정산 예상 순위가 그대로인 기회. 종국은 그중 반장 종료 예상."
    )
    print(
        "방총은 실제 정산 기준으로 복수 론도 한 건. 유지·종국은 방총 후 같은 순위로 반장 종료. 의도 미판정."
    )
    table = {f"{i}위": report([i]) for i in range(1, 5)}
    print_table("남4국", {**table, "전체": total})


def _show_actor_yaku(rows, compact):
    measured = [r for r in rows if "actor_yaku.wins" in r]
    kan = _kan_summary(rows) if compact else ""
    if not measured:
        if kan:
            watch_line(kan)
        return
    c = Counter()
    for r in measured:
        c.update(
            {
                k.removeprefix("actor_yaku."): v
                for k, v in r.items()
                if k.startswith("actor_yaku.")
            }
        )
    n = c["wins"]
    scope = f"{len(measured)}/{len(rows)}회 " if len(measured) < len(rows) else ""
    if compact:
        tags = f"찬타 {c['chanta']:,} 준짱 {c['junchan']:,} 혼·청노두 {c['honroutou'] + c['chinroutou']:,} 역만 {c['yakuman']:,}"
        line = f"{scope}화료 {n:,}건 {tags} {kan}"
        if kan and cells(line) > watch_width():
            line = f"{scope}{tags} {kan}"
        watch_line(line)
        return
    print(
        f"{scope}학습 좌석 실제 화료 {n:,}건  역만은 카조에 포함, 복합역은 유형별 중복 집계"
    )
    table = {}
    for label, keys in (
        ("핑후", "pinfu"),
        ("탕야오", "tanyao"),
        ("또이또이", "toitoi"),
        ("치또이츠", "chiitoitsu"),
        ("산안커", "sanankou"),
        ("산깡쯔", "sankantsu"),
        ("이페코 계열", "iipeiko ryanpeikou"),
        ("이페코", "iipeiko"),
        ("량페코", "ryanpeikou"),
        ("삼색동순", "sanshoku_doujun"),
        ("삼색동각", "sanshoku_doukou"),
        ("일기통관", "ittsu"),
        ("혼·청일색", "honitsu chinitsu chuuren_pouto chuuren_pouto_9-wait"),
        ("청일 계열", "chinitsu chuuren_pouto chuuren_pouto_9-wait"),
        ("혼일색", "honitsu"),
        ("청일색", "chinitsu"),
        ("찬타 계열", "chanta junchan honroutou chinroutou"),
        ("혼·청노두", "honroutou chinroutou"),
        ("찬타", "chanta"),
        ("준짱", "junchan"),
        ("혼노두", "honroutou"),
        ("삼원 계열", "shousangen daisangen"),
        ("소삼원", "shousangen"),
        ("대삼원", "daisangen"),
        ("사희 계열", "shousuushi daisuushi"),
        ("소사희", "shousuushi"),
        ("대사희", "daisuushi"),
        ("역만 합계", "yakuman"),
        ("카조에", "counted"),
        ("자일색", "tsuuiisou"),
        ("녹일색", "ryuuiisou"),
        ("청노두", "chinroutou"),
        ("사깡쯔", "suukantsu"),
        ("사암각", "suuankou suuankou_tanki"),
        ("국사무쌍", "kokushi_musou kokushi_musou_13-wait"),
        ("구련보등", "chuuren_pouto chuuren_pouto_9-wait"),
        ("천화", "tenhou"),
        ("지화", "chihou"),
    ):
        count = sum(c[key] for key in keys.split())
        table[label] = {
            "화료 건수": f"{count:,}",
            "화료 중 비율": f"{count / n:.4%}" if n else "-",
        }
    print_table("실제 정산", table)


def _kan_summary(rows):
    measured = [r for r in rows if "kan.hands" in r]
    if not measured:
        return ""
    span = f"{len(measured)}/{len(rows)}회 " if len(measured) < len(rows) else ""
    n, covered, eligible = (
        sum(r.get(f"kan.multi.{key}", 0) for r in measured)
        for key in ("hands", "covered", "eligible")
    )
    return f"깡2+ {span}{n:,}국 PRISM {covered:,}/{eligible:,}국"


def show_kan(rows, *, detail=False):
    measured = [r for r in rows if "kan.hands" in r]
    if not measured:
        print("깡 통계 미기록  새 수집기로 일반 갱신 저장 후 표시")
        return
    counts = Counter()
    for r in measured:
        counts.update({k: v for k, v in r.items() if k.startswith("kan.")})
    total = counts["kan.hands"]

    def mean(points, n):
        return f"{points / n:,.0f}" if n else "-"

    first, last = measured[0]["iteration"], measured[-1]["iteration"]
    print(
        f"일반 자기대국 {first}~{last}회  {total:,}국  기록 {len(measured)}/{len(rows)}갱신"
    )
    table, decisions = {}, {}
    groups = [(i, f"{i}회") for i in range(5)] + [
        ("multi", "2회 이상"),
        ("riichi", "2장+ 상대 리치"),
        ("stacked", "도라 중복"),
    ]
    for key, label in groups:
        prefix = f"kan.{key}."
        c = Counter(
            {k[len(prefix) :]: v for k, v in counts.items() if k.startswith(prefix)}
        )
        n, wins, dealt = c["hands"], c["wins"], c["dealt"]
        table[label] = {
            "국": f"{n:,}",
            "비중": f"{n / total:.3%}" if total else "-",
            "화료 평균": mean(c["points"], wins),
            "방총 평균": mean(c["paid"], dealt),
            "포착/기회 국": f"{c['covered']:,}/{c['eligible']:,}",
            "포착률": _percent(c["covered"], c["eligible"]),
        }
        decisions[label] = {
            "화료 건": f"{wins:,}",
            "방총 건": f"{dealt:,}",
            "실행/결정": f"{c['roots']:,}/{c['choices']:,}",
            "지점 포착률": _percent(c["roots"], c["choices"]),
            "미포착 국": f"{c['eligible'] - c['covered']:,}",
        }
    print_table("깡", table)
    print(
        "깡 k회 성립 시 깡도라 k장 공개 뒤 선택지가 있던 국 중 그때 PRISM 분기를 실행한 비율이 포착률입니다."
    )
    print(
        "2회 이상은 두 번째 공개부터, 상대 리치와 도라 중복은 해당 조건을 충족한 시점부터 집계. 하단 세 행은 중복 가능."
    )
    if detail:
        print_table("포착 조건", decisions)
        print(
            "정산 시 깡도라 공개  "
            + "  ".join(f"{i}장 {counts[f'kan.open.{i}']:,}국" for i in range(5))
        )
        print(
            "화료는 학습 좌석별 본장·공탁 제외 타점, 방총은 방총자의 본장 포함 실지불액. 복수 론 방총은 합산해 1건."
        )
        print(
            "지점은 강제 수를 제외한 학습 좌석의 결정 기준. PRISM은 반복 패산과 대안 수에 관계없이 원국 지점당 1건."
        )
        print(
            "도라 중복은 최초 표시패를 포함해 같은 패종의 표시패가 2장 이상인 국. 2장+ 상대 리치는 깡도라 2장 이상 공개 후 상대 리치 중 결정이 있었던 국."
        )


def show_selfplay(rows, *, compact=False):
    """Compact, count-weighted monitor of committed main-game decisions."""
    if not rows:
        print("일반 자기대국 측정 대기")
        return
    totals = Counter()
    for r in rows:
        totals.update(
            {
                k: v
                for k, v in r.items()
                if k.startswith(("actions.", "offers.", "riichi.", "south4."))
            }
        )
    south4 = Counter({k: v for k, v in totals.items() if k.startswith("south4.")})
    totals = review.totals(rows) | dict(totals)
    # Do not divide new counters by a window that also includes legacy hands.
    for key in tuple(totals):
        if key.startswith(("riichi.hold.", "riichi.ankan.")) and any(
            key not in r for r in rows
        ):
            del totals[key]
    yao9 = "offers.yao9" in totals
    title = "항목"
    if compact and yao9:
        # Fit the pooled breakdown on the same 24-line page as five updates.
        title = f"일반 {totals['matches']:,}반장"
    else:
        watch_line(
            f"자기대국 일반 {rows[0]['iteration']}~{rows[-1]['iteration']}회 중 {len(rows)}회"
            f"  {totals['matches']:,}반장  연습·PRISM 분기 제외"
        )
    measured = sum("riichi.ankan.offers" in r for r in rows)
    show_wins = any("actor_yaku.wins" in r for r in rows)
    for i in range(0, len(rows), 5):
        columns = {
            f"{r['iteration']}회": _selfplay_column(r, compact=compact)
            for r in rows[i : i + 5]
        }
        if len(rows) > 1 and i + 5 >= len(rows):
            columns["합산"] = _selfplay_column(totals, compact=compact)
            if 0 < measured < len(rows):
                columns["합산"]["리치 후 안깡 선택률"] = "-"
        if compact and yao9:
            for column in columns.values():
                if "south4.hands" in south4:
                    column.pop("기타율")
                if show_wins:
                    column.pop("리치 기회")
            if show_wins:
                title = f"{totals['matches']:,}반장 리치기회 {totals.get('offers.riichi', 0):,}"
        print_table(
            title,
            {
                label: {name: values[label] for name, values in columns.items()}
                for label in next(iter(columns.values()))
            },
        )
    if yao9:
        _show_yao9(rows, totals, compact)
    _show_south4(rows, south4, compact)
    _show_actor_yaku(rows, compact)
    if not measured:
        revision = (rows[-1].get("learner_session") or {}).get("revision")
        if revision:
            watch_line(
                f"마지막 일반 저장 {rows[-1]['iteration']}회  학습 코드 {revision[:8]}"
            )
        watch_line("같은 패 리치·리치 후 안깡은 새 수집기로 첫 일반 갱신 저장 후 표시")
    if compact:
        return
    watch_line(
        "보류는 리치 가능 패로 미선언. 안전패 선택은 공통 안전패·미확인패 동시 보유 시."
    )
    if measured:
        if measured < len(rows):
            watch_line(
                f"새 항목 기록 {measured}/{len(rows)}회. 이전 회차와 섞인 합산은 -로 표시."
            )
        watch_line(
            "보류 후 비율은 좌석별 첫 기회 보류 전체 기준. 이후 선언과 비교하며 항목 간 중복 가능."
        )
        watch_line(
            "첫 보류 직후와 리치 직후를 비교. 같은 손패는 남긴 패 구성(적패 구분), 같은 타패는 버린 패종(적패 통합), 같은 대기는 대기 패종 집합."
        )
        watch_line("리치 후 안깡은 본인 리치 뒤 안깡이 가능했던 차례 중 실행 비율.")
    if summary := predictor_summary(rows):
        watch_line("학습 표본  " + "  ".join(summary))


def show_riichi_choices(rows, limit):
    """Self-play, unfiltered by PRISM admission or settlement."""
    recent = [
        r
        for r in rows
        if r.get("start") == "normal" and not r.get("metrics_incomplete")
    ][-limit:]
    if not recent:
        return

    def rate(x, n):
        return f"{x / n:.1%}" if n else "-"

    print(
        f"자기대국 리치 기회  일반 {recent[0]['iteration']}~{recent[-1]['iteration']}회 중 {len(recent)}회  PRISM 분기 제외"
    )
    print("상대 리치 유무별로 선언/같은 패 보류/기타 건수와 선언율을 표시")
    print("회차  전체 선언/기회  첫 선언율  상대 리치 없음       상대 리치 있음")
    totals = Counter()
    measured = 0
    for r in recent:
        stats = Counter(
            {
                k.removeprefix("riichi.choice."): v
                for k, v in r.items()
                if k.startswith("riichi.choice.")
            }
        )
        totals.update(stats)
        measured += bool(stats)
        n, d = r.get("offers.riichi", 0), r.get("actions.riichi", 0)
        all_offers = f"{d}/{n} ({rate(d, n)})" if n else "-"
        first = rate(r.get("riichi.first_declared", 0), r.get("riichi.first", 0))
        items = []
        for groups in (("closed", "open"), ("reach",)):
            values = [
                sum(stats[f"{g}.{arm}.offers"] for g in groups)
                for arm in ("declare", "hold", "other")
            ]
            items.append(
                "/".join(map(str, values)) + " (" + rate(values[0], sum(values)) + ")"
                if stats
                else "-"
            )
        line = f"{r['iteration']:4}회  {all_offers}  {first}  " + "  ".join(items)
        if cells(line) > 80:
            print(f"{r['iteration']:4}회  {all_offers}  {first}")
            print("       " + "  ".join(items))
        else:
            print(line)
    if not measured:
        print("상대별 리치 선택 기록 없음  새 일반 갱신부터 집계")
        return
    print(
        f"국별 좌석 첫 기회  기록 {measured}회  상대 리치가 없을 때는 부로 유무로 구분"
    )
    print("상대 상태  선택  건수(비중)  늦은 선언  첫 방총  이후 방총/통과  화료")
    for key, title in (
        ("closed", "전원 멘젠"),
        ("open", "부로 있음"),
        ("reach", "상대 리치"),
    ):
        arms = (("declare", "선언"), ("hold", "보류"), ("other", "기타"))
        den = sum(totals[f"{key}.{arm}.first"] for arm, _ in arms)
        for arm, label in arms:
            n, red, d, later, won = (
                totals[f"{key}.{arm}.{field}"]
                for field in ("first", "redeclaration", "direct", "later", "won")
            )
            if not n:
                continue
            print(
                f"{title} {label} {n:,}({rate(n, den)}) "
                f"{rate(red, n) if arm != 'declare' else '-'} {rate(d, n)} "
                f"{later:,}/{n - d:,}({rate(later, n - d)}) {rate(won, n)}"
            )
    print("기타는 다른 타패 등. 실제 선택 집단별 관측치로 행동의 효과는 미측정.")
    facing = [r for r in recent if r.get("defense.response.matches")]
    if not facing:
        return
    print("상대 리치 중 선택 타패  본 대국 전체  선언 포함  내 리치 후 고정 타패 제외")
    print("회차  안전 없음  전부 안전  양쪽 보유  미확인 최선/후퇴  안전 최선/후퇴")
    for r in facing:
        none, all_safe, *moves = (r.get("riichi.facing." + k, 0) for k in DECISIONS)
        n = sum(moves)
        rates = [rate(k, n) for k in moves]
        print(
            f"{r['iteration']:4}회  {none:>9,}  {all_safe:>9,}  {n:>9,}  "
            f"{rates[0]:>6}/{rates[1]:>6}  {rates[2]:>6}/{rates[3]:>6}"
        )
    print("비율은 양쪽 보유 중 최선 샨텐 유지/악화. 안전은 리치자 전원 기준.")


def show_responses(rows, limit, *, choices=True, compact=False):
    """Pool probabilities and outcomes using the valid seat count for each direction."""
    measured = (
        (step, m) for step, m in predictor_rows(rows) if "response_hold_later_hit" in m
    )
    if choices:
        show_riichi_choices(rows, limit)
    samples = list(islice(measured, limit))
    if not samples:
        print("저장된 일반 대국의 상대별 론·방총 예측 기록 없음")
        return

    def pooled(window, key):
        values = [m[key] for _, m in window if m.get(key, {}).get("n")]
        n = sum(v["n"] for v in values)
        if not n:
            return None
        count = sum(v["positive"] for v in values)
        pred = sum(v["mean_p"] * v["n"] for v in values) / n
        return pred, count, n

    def table(window, prefix, title, draw=False):
        print(f"{title}  일반 {window[-1][0]}~{window[0][0]}회 중 {len(window)}회")
        print(
            "선택    내 쯔모 예측/실측      건수/표본  상대 쯔모 예측/실측    건수/표본"
            if draw
            else "선택      내 론 예측/실측      건수/표본   내 방총 예측/실측    건수/표본"
        )
        for arm, label in RESPONSE_ARMS:
            cells_out = []
            for direction in (
                ("self_draw", "rival_draw") if draw else ("later_ron", "later_hit")
            ):
                key = f"response_{arm}_{prefix}{direction}"
                values = pooled(window, key)
                if values is None:
                    cells_out.append(f"{'-':>30}")
                    continue
                pred, count, n = values
                totals = f"{count:,}/{n:,}"
                cells_out.append(f"{pred:6.2%} / {count / n:6.2%} {totals:>14}")
            print(label + " " * (10 - cells(label)) + "   ".join(cells_out))

    print("학습 중 실제 선택 × 상대 한 자리  즉시 방총 제외  국 종료까지")
    draws = [(step, m) for step, m in samples if "response_hold_self_draw" in m]
    if compact:
        print(
            f"일반 {samples[-1][0]}~{samples[0][0]}회  예측/실측(%)  내 쯔모는 선택당 1건"
        )
        rows = {}
        for arm, label in RESPONSE_ARMS:
            row = {}
            for key, title, window in (
                ("later_ron", "내 론", samples),
                ("later_hit", "내 방총", samples),
                ("self_draw", "내 쯔모", draws),
                ("rival_draw", "상대 쯔모", draws),
            ):
                row[title] = "-"
                if values := pooled(window, f"response_{arm}_{key}"):
                    p, count, n = values
                    row[title] = f"{100 * p:.2f}/{100 * count / n:.2f}"
            rows[label] = row
        print_table("선택", rows)
        return
    table(samples, "", "전체")
    if draws:
        table(draws, "", "쯔모  내 표본은 선택당 1건, 상대는 좌석당 1건", draw=True)
    noten = [(step, m) for step, m in samples if "response_hold_noten_later_hit" in m]
    if noten:
        table(noten, "noten_", "선택 후 노텐")
    else:
        print("선택 후 노텐 기록 없음  업데이트 후 새 일반 갱신부터 집계")
    print(
        "보류 후 재선언 가능  같은 패에서 선언과 보류를 비교하려면 rank-audit --riichi"
    )


def show_practice_riichi(rows):
    """Count main-play opportunities separately from paired PRISM evaluations."""
    rows = [r for r in rows if not r.get("metrics_incomplete")]
    practice = [r for r in rows if r.get("practice_rounds")]
    normal = [r for r in rows if r.get("start") == "normal"]
    if not practice and not normal:
        print("저장된 리치 기록 없음")
        return

    def rate(a, b):
        return f"{a / b:.1%}" if b else "-"

    print(
        "학습 좌석  선언/기회(반복 포함)  전체 방총/국  첫 기회 선언율  선언패 방총  통과 후 방총"
    )

    def line(title, records):
        if not records:
            return

        def total(key):
            return sum(r.get(key, 0) for r in records)

        n, d = total("offers.riichi"), total("actions.riichi")
        first = rate(total("riichi.first_declared"), total("riichi.first"))
        count, direct = total("riichi.declared"), total("riichi.direct")
        later = total("riichi.later")
        samples = f"{d:,}/{n:,} ({rate(d, n)})" if n else "-"
        dealt = rate(total("dealt_in"), total("seat_rounds"))
        print(
            f"{title}  {samples}  {dealt}  {first}  {rate(direct, count)}  {rate(later, count - direct)}"
        )

    line("연습 전체", practice)
    for task, name in TASKS.items():
        if task != "normal":
            line("  " + name, [r for r in practice if r["start"] == task])
    if practice:
        last = practice[-1]["iteration"]
        line(f"일반 ~{last}회", [r for r in normal if r["iteration"] <= last])
        line(f"일반 {last + 1}회~", [r for r in normal if r["iteration"] > last])
    line("최근 일반 10회 이내", normal[-10:])
    show_riichi_choices(normal, 10)
    print("첫 기회와 선언 전후 방총은 새 기록만 사용. - 는 기록 또는 해당 표본 없음.")
    print("선언패 방총은 전체 선언 기준. 이후 방총은 선언패 방총을 뺀 선언 기준.")
    for kind, title in (
        ("3", "다면대기 3면"),
        ("5", "다면대기 5면"),
        ("noten_1", "상대 노텐 1샨텐"),
        ("noten_2", "상대 노텐 2샨텐"),
        ("noten_3", "상대 노텐 3샨텐"),
        ("dama", "상대 다마텐"),
        ("chase", "상대 선제 리치"),
    ):
        prefix = f"scenario.riichi_{kind}."

        def count(field, prefix=prefix):
            return sum(
                r.get(prefix + field, 0)
                for r in practice
                if r["start"] in ("wait_drill", "riichi_drill")
            )

        if offers := count("first_opportunities"):
            declared, direct = count("first_declared"), count("direct")
            print(
                f"{title}  첫 선언 {declared:,}/{offers:,} ({rate(declared, offers)})"
                f"  선언패 방총 {rate(direct, declared)}"
                f"  통과 후 방총 {rate(count('later'), declared - direct)}"
            )
        better, worse, tie = (
            count(f) for f in ("second_better", "first_better", "ties")
        )
        n = better + worse + tie
        if n:
            print(
                f"{title} 같은 패 PRISM {n:,}건  선언 우세 {rate(better, n)}  보류 우세 {rate(worse, n)}  동률 {rate(tie, n)}"
            )


def show_tenhou(checks):
    """Read the frozen, pre-PPO comparison without loading either model."""

    def number(value):
        return "-" if value is None else f"{value:.4f}"

    for key, title in (("tenhou", "천봉"), ("selfplay", "원본 WU 자기대국")):
        if key not in checks:
            continue
        entry = checks[key]
        before, after = entry["before"], entry["after"]
        print(f"{title}  고정 검증 {entry['rows']:,}타  천봉 추가 학습 전 → 후")
        rows = {}
        for metric, label in (*predictor_labels(), ("hand_ron", "손패 내 론")):
            a, b = before.get(metric, {}), after.get(metric, {})
            if not a.get("n") or not ("brier" in a or metric == "hand_ron"):
                continue
            field = "ron_auc" if metric == "hand_ron" else "auc"
            rows[label] = {
                "표본": f"{a['n']:,}",
                "AUC ↑": f"{number(a.get(field))} → {number(b.get(field))}",
                "Brier ↓": f"{number(a['brier'])} → {number(b['brier'])}"
                if "brier" in a
                else "-",
            }
        print_table("항목", rows)
        for pool, label in (("all", "34종"), ("held", "실제 보유 2종 이상")):
            metric = f"interaction_top_{pool}"
            if a := before.get(metric):
                print(
                    f"상대 3타 내 방출  {label}  {a['n']:,}건  1위 {a['top']:.2%} → {after[metric]['top']:.2%}  균등 추첨 {a['uniform']:.2%}"
                )
        if c := entry.get("actor"):
            switched = f"{c['switched']}/{c['riichi']}" if c["riichi"] else "기회 없음"
            print(
                f"동일 WU 국면  34패 투영 코사인 유사도 {c['face_cosine']:.6f}  최빈 행동 변경 {c['changed']}/{c['n']}  리치 여부 변경 {switched}"
            )
    print(
        "고정 국면의 예측 비교입니다. 반장 성적은 자기대국 재개 후 아레나에서 확인하세요."
    )


# Training stores metric keys and arena reports store their Korean labels.
# Keep the family totals and their component predictions together in both.
DORA_AMOUNTS = {
    "rival_hidden_dora": "숨은 도라 직접",
    "rival_count_dora": "숨은 도라 34패",
    "rival_hidden_red": "숨은 적도라",
    "rival_win_dora": "화료 도라",
    "rival_win_red": "화료 적도라",
}
YAKU_PROFILES = {
    "rival_red_m": "적5만 보유",
    "rival_red_p": "적5통 보유",
    "rival_red_s": "적5삭 보유",
    "rival_outside": "찬타 계열",
    "rival_chanta": "찬타",
    "rival_junchan": "준짱",
    "rival_honroutou_or_chinroutou": "혼·청노두",
    "rival_sanankou": "산안커",
    "rival_peikou": "이페코 계열",
    "rival_iipeiko": "이페코",
    "rival_ryanpeikou": "량페코",
    "rival_ryan_given_peikou": "계열 중 량페코",
    "rival_pinfu": "핑후",
    "rival_yakuman": "역만·카조에",
    "rival_sangen": "삼원 계열",
    "rival_shousangen": "소삼원",
    "rival_daisangen": "대삼원",
    "rival_big_given_sangen": "삼원 중 대삼원",
    "rival_suushi": "사희 계열",
    "rival_shousuushi": "소사희",
    "rival_daisuushi": "대사희",
    "rival_big_given_suushi": "사희 중 대사희",
}


WAIT_SHAPES = {
    "ryanmen": "양면",
    "shanpon": "샤보",
    "penchan": "변짱",
    "kanchan": "간짱",
    "tanki": "단기",
    "chiitoitsu": "치또이",
    "kokushi": "국사",
}
WAIT_LABELS = {
    **{f"wait_whole_{key}": f"대기 포함·{name}" for key, name in WAIT_SHAPES.items()},
    **{f"wait_face_{key}": f"대기패별·{name}" for key, name in WAIT_SHAPES.items()},
    "wait_pos_river": "버림패 후리텐",
    "wait_pos_full_suji": "대기 위치·완전 스지",
    "wait_pos_half_suji": "대기 위치·반스지",
    "wait_pos_no_suji": "대기 위치·무스지",
    "wait_pos_honor": "대기 위치·자패",
    "wait_pos_riichi_suji": "대기 위치·선언패 스지",
    "wait_pos_adjacent": "대기 위치·옆패",
    "wait_pos_two_away": "대기 위치·옆옆패",
}


def wait_summary(sources):
    table, positions = {}, {}
    for name, metrics in sources.items():
        if not (n := metrics.get("wait_whole_ryanmen", {}).get("n")):
            continue

        def auc(key, metrics=metrics):
            if key not in metrics:
                return "-"
            value = metrics[key].get("auc")
            return "미정" if value is None else f"{value:.3f}"

        table[name] = {
            "좌석": f"{n:,}",
            **{label: auc(f"wait_whole_{k}") for k, label in WAIT_SHAPES.items()},
            "버림패 후리텐": auc("wait_pos_river"),
        }
        positions[name] = {
            label.removeprefix("대기 위치·"): auc(key)
            for key, label in WAIT_LABELS.items()
            if label.startswith("대기 위치·")
        }
    if table:
        print("상대 대기 형태 AUC  실제 텐파이에서 해당 형태 하나 이상  중복 가능")
        print_table("대상", table)
        print_table("대기 위치 AUC", positions)


def predictor_labels():
    return (
        ("tenpai", "텐파이"),
        ("wait_ready", "텐파이 대기"),
        *WAIT_LABELS.items(),
        ("ron_ready", "텐파이 론"),
        ("tenpai_quiet", "비리치 텐파이"),
        ("wait_quiet", "비리치 미확인 대기"),
        ("ron_quiet", "비리치 미확인 론"),
        ("ron_riichi", "리치 미확인 론"),
        ("noten_one", "노텐 1샨텐"),
        ("noten_two_or_less", "노텐 2샨텐 이하"),
        ("noten_upto_8", "노텐 유효패 ≤8장"),
        ("ready_upto_2", "텐파이 대기 ≤2장"),
        ("ready_upto_4", "텐파이 대기 ≤4장"),
        ("ready_in_1", "1타 후 텐파이"),
        ("ready_in_2", "2타 후 텐파이"),
        ("ready_in_3", "3타 후 텐파이"),
        ("held", "보유패"),
        ("called", "울기"),
        ("called_chi", "치"),
        ("called_pon", "퐁"),
        ("called_daiminkan", "대명깡"),
        ("later_calls", "이후 울기"),
        ("interaction_release", "3타 내 보유패 방출"),
        ("interaction_riichi", "다음 타패 리치"),
        ("interaction_dama", "다음 타패 다마"),
        ("interaction_draw", "좌석별 쯔모"),
        ("interaction_push", "좌석 간 밀기"),
        ("interaction_fold", "좌석 간 내리기"),
        ("interaction_switch", "밀기 후 내리기"),
        ("interaction_hit", "좌석 간 방총"),
        ("interaction_reversal", "방총 시 역전당함"),
        ("interaction_call", "상대 다음 타패 울기"),
        *[
            (f"response_{arm}_{key}", f"{label} {title}")
            for arm, label in (("quiet", "리치 없음"), ("pressure", "리치 있음"))
            for key, title in (
                ("push", "상대 공격"),
                ("fold", "상대 수비"),
                ("riichi", "상대 리치"),
                ("dama", "상대 다마"),
            )
        ],
        *[
            (f"response_{arm}_{key}", f"{label} {title}")
            for arm, label in RESPONSE_ARMS
            for key, title in (
                ("push", "내게 공격"),
                ("fold", "내게 수비"),
                ("later_hit", "이후 방총"),
                ("later_ron", "내 론"),
                ("ron_overtake", "내 론 시 역전"),
                ("hit_overtaken", "방총 시 역전당함"),
                ("self_draw", "내 쯔모"),
                ("rival_draw", "상대 쯔모"),
                ("draw_up", "쯔모 시 역전"),
                ("draw_down", "쯔모로 역전당함"),
                ("riichi", "상대 리치"),
                ("dama", "상대 다마"),
                ("triggered", "타패에 상대 부로"),
                ("switch_fold", "직전 밀기 후 수비"),
            )
        ],
        ("rival_win", "상대 화료"),
        *YAKU_PROFILES.items(),
        ("tsumo", "상대 쯔모"),
        ("tsumo_overtaken", "쯔모 역전"),
        ("tsumo_rank_drop", "쯔모 순위하락"),
        ("ron_overtaken", "방총 역전"),
        ("ron_rank_drop", "방총 순위하락"),
        ("river_near_1", "옆패 대기"),
        ("river_near_2", "두 칸 대기"),
        ("rival_tanyao", "탕야오"),
        ("rival_yakuhai", "역패"),
        ("rival_toitoi", "또이또이"),
        ("rival_chiitoitsu", "치또이츠"),
        ("rival_kokushi", "국사무쌍"),
        ("rival_flush", "혼·청일색"),
        ("rival_pure_given_flush", "일색 중 청일"),
        ("rival_flush_man", "일색 중 만수"),
        ("rival_flush_pin", "일색 중 통수"),
        ("rival_flush_sou", "일색 중 삭수"),
        ("rival_honitsu", "혼일색"),
        ("rival_chinitsu", "청일 계열"),
        ("meld_tanyao", "부로 탕야오"),
        ("meld_yakuhai", "부로 역패"),
        ("meld_toitoi", "부로 또이또이"),
        ("meld_honitsu", "부로 혼일색"),
        ("meld_chinitsu", "부로 청일색"),
        ("rival_sanshoku_doujun", "삼색동순"),
        ("rival_sanshoku_doukou", "삼색동각"),
        ("rival_ittsu", "일기통관"),
        ("public_self_ready", "내 텐파이"),
        ("public_self_wait", "내 대기"),
    )


def show_predictor(rows):
    samples = predictor_rows(rows)
    latest = next(samples, None)
    if latest is None:
        print("저장된 일반 대국 예측기 측정값 없음")
        return
    step, metrics = latest
    old_step, previous = next(samples, (None, {}))
    prior = f"직전 측정 {old_step}회" if old_step else "직전 측정 없음"
    print(f"예측기  일반 {step}회 / 저장 {len(rows)}회  {prior}  학습 중 표본")
    print("항목              AUC    이전   Brier       양성/표본")
    for key, name in predictor_labels():
        if key not in metrics:
            continue
        now = metrics[key]
        if key.startswith("response_") and not now["n"]:
            continue
        numbers = (now.get("auc"), previous.get(key, {}).get("auc"), now.get("brier"))
        values = "".join(f"{v:8.3f}" if v is not None else "       -" for v in numbers)
        print(
            f"{name}{' ' * (13 - cells(name))}{values}  {now['positive']:>9,}/{now['n']:,}"
        )
    for key, label in (
        ("hand_ron", "텐파이 상대"),
        ("no_safe_riichi", "공통 안전패 없음 · 리치자"),
    ):
        if (s := metrics.get(key)) and s["decisions"]:
            auc = (
                f"대기 {s['wait_auc']:.3f}  론 {s['ron_auc']:.3f}"
                if s["n"]
                else "표본 없음"
            )
            print(f"손패 내 {label}  론 가능 구분 AUC  {auc}  {s['n']:,}건")
            print(
                f"  미확인 후보 2개 이상  최저 선택 시 해당 상대 론 가능률  "
                f"대기 {s['wait_min']:.2%}  론 {s['ron_min']:.2%}  {s['decisions']:,}건"
            )
    points = metrics.get("win_points", {})
    if points.get("mae") is not None:
        prev = previous.get("win_points", {}).get("mae")
        old = f"  이전 {prev:,.0f}점" if prev is not None else ""
        print(
            f"상대 화료 타점  MAE {points['mae']:,.0f}점{old}  표본 {points['n']:,}건"
        )
    for arm, title in RESPONSE_ARMS:
        for key, label in (
            ("points", "방총 시 실점"),
            ("ron_gain", "내 론 수입"),
            ("draw_gain", "내 쯔모 수입"),
            ("draw_paid", "상대 쯔모 시 내 실점"),
            ("draw_value", "상대 쯔모 타점"),
        ):
            amount = metrics.get(f"response_{arm}_{key}", {})
            if amount.get("mae") is not None:
                print(
                    f"{title} 후 {label}  MAE {amount['mae']:,.0f}점  편향 {amount['bias']:+,.0f}점  표본 {amount['n']:,}건"
                )
    if "rival_win" in metrics:
        print("역은 화료한 자리 기준  ·  울기는 실제 타패 후 성립한 부로 기준")
    if "rival_flush" in metrics:
        print(
            "일색은 혼일색 또는 청일색  ·  청일 여부와 무늬는 일색 화료 중 부로로 확정되지 않은 표본"
        )
        print("부로로 확정된 역패는 직접 입력  ·  역패 예측 평가는 미확정 자리만 포함")
    if "later_calls" in metrics:
        print("이후 울기는 내가 이후에 버린 패 기준  ·  역전과 순위하락은 내 순위 기준")
    print("내 패는 공개 정보 기준  ·  AUC는 높을수록, Brier와 MAE는 낮을수록 좋음")


class Panel:
    """Wrap at metric boundaries, including on terminals with double-width Hangul."""

    def __init__(self, columns=None):
        self.width = min(100, (columns or shutil.get_terminal_size().columns) - 1)
        self.lines = []
        self.work = {}
        self.learner = None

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
            if not stale:
                if i is None:
                    self.learner = phase_name(phase)
                else:
                    self.work[row.get("gpu_index", i)] = row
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
            if not stale and phase in ("연습", "자기대국") and row.get("active_limit"):
                remaining = max(0, row["tables"] - row["done"])
                cap = row["active_limit"]
                parts = [f"진행 {min(remaining, cap):,}/{cap:,}탁"]
                if remaining > cap:
                    parts.append(
                        f"투입 대기 {remaining - cap:,}{row.get('unit', '국')}"
                    )
                elif 0 < remaining < cap // 2:
                    parts.append("남은 탁 감소")
                native = stats.get("native", {})
                if budget := native.get("slot_budget"):
                    parts.append(
                        f"평균 가동 {native.get('live_slots', 0) / budget:.0%}"
                    )
                self.add("", *parts)
            if not stale and "prism_live" in row:
                queued = row["prism_queue"]
                self.add(
                    "분기",
                    f"동시 {row['prism_live']:,}/{row['prism_limit']:,}",
                    f"최대 {row['prism_peak']:,}",
                    f"대기 {queued:,}지점",
                    f"추가 투입 {row['prism_refills']:,}회"
                    if row["prism_refills"]
                    else "",
                    f"조기 투입 {row['prism_early_roots']:,}지점"
                    if row.get("prism_early_roots")
                    else "",
                    "잔여 분기 정리"
                    if phase == "PRISM 후보 평가"
                    and not queued
                    and row["prism_live"] < row["prism_limit"] // 2
                    else "",
                )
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
                if detail := learner_detail(ppo):
                    self.add("학습 표본", detail)
                if peaks := ppo.get("peak_mib"):
                    self.add(
                        "학습 최대",
                        *(f"GPU{i} {m / 1024:.1f} GiB" for i, m in enumerate(peaks)),
                        "DDP 0번만 보고"
                        if len(peaks) == 1 and ppo.get("backend") == "ddp"
                        else "",
                    )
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
            f"{sum(s['steps'] for s in group) / batches:,.0f}스텝/배치",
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
        if (costs := tower_ms(group)) and len(costs) > 1:
            self.add("추론/배치", tower_text(costs))
        stats = acceleration(group)
        if info := acceleration_text(stats):
            self.add("수집 최적화", *info.split("  "))
        waits = sum(
            s.get("native", {}).get(k, 0)
            for s in group
            for k in ("schedule_wait_ns", "prism_schedule_wait_ns")
        )
        if waits:
            gap = sum(
                s.get("towers", {}).get(k, 0)
                for s in group
                for k in ("gap_schedule", "gap_prism_schedule")
            )
            self.add(
                "탁 배정",
                f"배치당 CPU 대기 {waits / 1e6 / batches:.1f}ms",
                f"GPU 주 스트림 간격 {gap * 1000 / batches:.2f}ms",
            )

    def devices(self, line, gpu_ids=None):
        # Preserve the full nvidia-smi sample in devices.jsonl.
        entries = []
        for item in line.split("  "):
            match = re.fullmatch(r"GPU(\d+) (\d+)% (\d+)/(\d+) MiB ([\d.]+) W", item)
            if match:
                i, util, used, total, power = match.groups()
                item = f"GPU{i} {util}%  {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GiB  {float(power):.0f}W"
                index = int(i)
                logical = (
                    (gpu_ids.index(index) if index in gpu_ids else None)
                    if gpu_ids is not None
                    else index
                )
                row = self.work.get(logical)
                phase = (
                    phase_name(row["phase"])
                    if row
                    else self.learner
                    if logical is not None
                    else None
                )
                if phase:
                    details = [
                        phase,
                        f"{util}%",
                        f"전체 {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GiB",
                        f"{float(power):.0f}W",
                    ]
                    if row and (mem := row.get("cuda_mib")):
                        details.append(
                            f"수집 할당/예약 {mem[0] / 1024:.1f}/{mem[1] / 1024:.1f} GiB"
                        )
                    if logical != index:
                        details.append(f"CUDA {logical}")
                    if int(total) and int(used) / int(total) >= 0.95:
                        details.append("메모리 여유 5% 이하")
                    self.add(f"GPU{i}", *details)
                    continue
            entries.append(item)
        if entries:
            self.add("장치", *entries)

    def overall(self, rows, info):
        """Use the last committed update for both counters and the ETA."""
        goals = info.get("goals", {})
        fields = []
        for key, label, unit in (
            ("matches", "일반", "반장"),
            ("practice_rounds", "연습", "국"),
        ):
            if goal := goals.get(key):
                done = sum(r.get(key, 0) for r in rows)
                fields.append(f"{label} {done:,}/{goal:,}{unit} ({done / goal:.1%})")
        if fields:
            self.add("누적", *fields)
        if pause := info.get("pause_matches"):
            seen = sum(r.get("matches", 0) for r in rows)
            self.add(
                "이번 목표",
                f"일반 {seen:,}/{pause:,}반장 ({seen / pause:.1%})",
                "저장 후 정지",
            )
        eta = remaining(rows, session_schedule(info), info.get("wu_packing"))
        if eta is not None:
            self.add(
                "예상",
                f"{'이번 목표까지' if pause else '학습 잔여'} 약 {duration(eta)}",
                "마지막 저장 기준",
            )

    def saved(self, rows, info):
        if not rows:
            return
        stats = review.summary(rows, len(info["schedule"]))
        if rows[0].get("metrics_incomplete"):
            self.add("참고", "첫 갱신 상세 통계 누락")
        count = min(
            review.RECENT_NORMAL_UPDATES, sum(r["start"] == "normal" for r in rows)
        )
        for label, key in (("최근 일반", "recent_normal"), ("연습", "practice")):
            s = stats[key]
            if s["seat_rounds"]:
                self.add(
                    label,
                    f"{count}회" if key == "recent_normal" else "누적",
                    f"{s['rounds']:,}국",
                    f"화료 {s['win_rate']:.2%}",
                    f"방총 {s['deal_in_rate']:.2%}",
                    f"유국 텐파이 {s['draw_tenpai_rate']:.2%}"
                    if s["draw_tenpai_rate"] is not None
                    else "",
                )
        if predictor := predictor_summary(rows):
            self.add("예측기", *predictor)
        r = rows[-1]
        if info.get("wu_lr") == "ftt" and "critic_lr" in r:
            self.add(
                "FTT",
                f"Actor LR {r['lr']:.4g}",
                f"Critic LR {r['critic_lr']:.4g}",
                f"상대 예측기 LR {r['predictor_lr']:.4g}"
                if "predictor_lr" in r
                else "",
                f"클립 {r['ppo_clip']:.4g}",
                f"엔트로피 계수 {r['entropy_coef']:.4g}",
            )
        if info.get("wu_curriculum") == "spiral" and r.get("wu_phase", 6) <= 5:
            self.add(
                "순환",
                f"{r['wu_phase']}/5차",
                *(
                    f"{i}샨텐 {n:,}국"
                    for i in range(7)
                    if (n := r.get(f"practice_start.shanten_{i}"))
                ),
            )
        fields = [
            f"{name} {r[k]:.3g}"
            for k, name in (
                ("lr", "LR"),
                ("actor", "Actor"),
                ("critic", "Critic"),
                ("approx_kl", "KL"),
            )
            if r.get(k) is not None
            and not (k == "lr" and info.get("wu_lr") == "ftt" and "critic_lr" in r)
        ]
        if "prism_training_share" in r:
            fields.append(f"PRISM {r['prism_training_share']:.1%}")
        if fields:
            self.add(
                "직전", f"{len(rows)}회 {TASKS.get(r['start'], r['start'])}", *fields
            )
        if peaks := peak_memory(r):
            self.add(
                "할당 최대",
                *(
                    f"{name} "
                    + "/".join(
                        f"G{i} {x / 1024:.1f}" for i, x in sorted(values.items())
                    )
                    for name, values in peaks.items()
                ),
                "GiB",
            )
        if r.get("collect_seconds") is not None:
            self.add(
                "직전 시간",
                f"수집 {r['collect_seconds']:.1f}초",
                f"PPO {r.get('ppo_update_seconds', 0):.1f}초",
                f"연습 준비 지연 {r['prefetch_late_max_seconds']:.1f}초"
                if r.get("prefetch_late_max_seconds", 0) >= 0.1
                else "",
                f"수집기 차이 {r['collector_finish_spread_seconds']:.1f}초"
                if r.get("collector_finish_spread_seconds", 0) >= 1
                else "",
            )
        if fields := review_times(r):
            self.add("직전 평가", *fields)
        if r.get("branch_steps") and r.get("update_seconds"):
            branches = r["branch_steps"]
            tail = r.get("prism_after_play_seconds")
            self.add(
                "직전 분기",
                f"종료 후 {tail:.1f}초 / 갱신 {r['update_seconds']:.1f}초 ({tail / r['update_seconds']:.1%})"
                if tail is not None
                else "",
                f"대국 중 진행 {r['prism_live_steps'] / branches:.0%}"
                if "prism_live_steps" in r
                else "",
                f"분기 스텝 {branches / (branches + r['env_steps']):.0%}"
                if "env_steps" in r
                else "",
            )
            if r.get("prism_overlap_workers") and r.get("prism_queue_budget"):
                busy = 1 - r["prism_queue_idle"] / r["prism_queue_budget"]
                self.add(
                    "분기 배정",
                    f"대기열 있을 때 슬롯 가동 {busy:.0%}",
                    f"대국 종료 시 미투입 {r['prism_unstarted_pairs']:,}지점",
                )

    def __str__(self):
        return "\n".join(self.lines)


def session_schedule(info):
    schedule = info["schedule"]
    if info.get("pause_matches") and info.get("sessions"):
        return schedule[: info["sessions"][-1].get("until")]
    return schedule


def remaining(rows, schedule, packing=None):
    # A normal update and a practice update have very different wall times.
    samples = {True: [], False: []}
    prev = 0
    packed_from = int(packing.split(",")[-1].split("x")[0]) if packing else 0
    for i, row in enumerate(rows):
        normal = row["start"] == "normal"
        if normal or i >= packed_from:
            samples[normal].append(row["seconds"] - prev)
        prev = row["seconds"]
    upcoming = Counter(stage == "normal" for stage in schedule[len(rows) :])
    if upcoming and all(len(samples[k]) >= 2 for k in upcoming):
        return sum(count * median(samples[k][-8:]) for k, count in upcoming.items())
