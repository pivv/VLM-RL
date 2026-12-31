"""Read paired arena totals without loading models, game files or torch."""

from itertools import islice, zip_longest

from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_display import (
    cells,
    decision_rates,
    print_table,
    watch_line,
    watch_width,
)

DAN = (90, 45, 0, -135)


def _lineup(counts, net=None):
    if len(counts) != 4 or min(counts) < 0 or not sum(counts):
        return {}
    n = sum(counts)
    return {
        "n": n,
        "avg_rank": sum(i * c for i, c in enumerate(counts, 1)) / n,
        "rates": [c / n for c in counts],
        "dan": sum(p * c for p, c in zip(DAN, counts, strict=True)) / n,
        "net_score": net,
    }


def breakdown(row, a, b):
    """Four seat results per model per seed. The other lineup supplies three."""
    result = {}
    for idx, (label, key) in enumerate((("WU", a), ("상대", b))):
        all_seats = row["result"].get("A" if idx == 0 else "B", {})
        solo = row.get("summary", {}).get(key, {})
        counts = all_seats.get("ranks", [])
        single = solo.get("ranks", [])
        pairs = row["result"]["pairs"]
        if not counts or not single:
            seeds = row.get("paired", {}).get("seeds", [])
            if len(seeds) == pairs and all(len(s.get("ranks", [])) == 2 for s in seeds):
                # Every rank occurs once on each table. Subtract the other
                # model's solo finish from the reverse table.
                single = [0] * 4
                counts = [pairs] * 4
                for seed in seeds:
                    ours, theirs = seed["ranks"][idx] - 1, seed["ranks"][1 - idx] - 1
                    single[ours] += 1
                    counts[ours] += 1
                    counts[theirs] -= 1
        total = _lineup(counts, all_seats.get("net_score"))
        if not total:
            total = {
                "avg_rank": all_seats.get("avg_rank"),
                "dan": all_seats.get("dan"),
                "rates": all_seats.get("rank_rates") or [None] * 4,
            }
        one = _lineup(single, solo.get("net_score"))
        three = {}
        if total.get("n") == 4 * pairs and one.get("n") == pairs:
            net = None
            if total["net_score"] is not None and one["net_score"] is not None:
                net = (4 * total["net_score"] - one["net_score"]) / 3
            three = _lineup([x - y for x, y in zip(counts, single, strict=True)], net)
        result[label] = (total, one, three, row.get("behavior", {}).get(key, {}))
    return result


def _fmt(value, fmt):
    return "-" if value is None else format(value, fmt)


def _pair(values):
    return "/".join("-" if p is None else f"{100 * p:.2f}" for p in values)


def summary_row(game):
    total, one, three, ours = game["breakdown"]["WU"]
    rival, _, _, theirs = game["breakdown"]["상대"]
    ci = game["ci"]
    row = {"일반 반장": _fmt(game["matches"], ","), "유효": str(game["pairs"] * 2)}
    for rank, (wu, other) in enumerate(zip_longest(total["rates"], rival["rates"]), 1):
        row[f"{rank}위 WU/상대"] = _pair((wu, other))
    # arena_rates stores seat-round rates after the count and four rank rates.
    rates = game["rates"]
    hands = {}
    for label, pair in zip(
        ("화료율", "방총률", "리치율", "부로율"),
        zip(rates["WU"][5:], rates["상대"][5:], strict=True),
        strict=True,
    ):
        hands[label] = "-" if pair == (None, None) else _pair(pair)
    return row | {
        "WU평균": _fmt(total.get("avg_rank"), ".3f"),
        "차이": f"{game['gap']:+.3f}",
        "시드 쌍 95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-",
        "단독": _fmt(one.get("avg_rank"), ".3f"),
        "3자리": _fmt(three.get("avg_rank"), ".3f"),
        "7단 pt": _fmt(total.get("dan"), "+.2f"),
        "순증감": _fmt(total.get("net_score"), "+,.0f"),
        "WU선언율": decision_rates(ours)["선언율"],
        "상대선언율": decision_rates(theirs)["선언율"],
        **hands,
        "제외 쌍": str(game["excluded"] or "-"),
    }


def match_tables(rows):
    """Keep seat-round rates visible next to the latest rank results."""
    width = watch_width()
    scores, play = {}, {}
    for name, r in rows.items():
        scores[name] = {
            "반장": r["유효"],
            "WU평균": r["WU평균"],
            "차이": r["차이"],
            "95% CI": r["시드 쌍 95% CI"],
            **{
                f"{i}위": r[f"{i}위 WU/상대"]
                for i in range(1 if width >= 119 else 4, 5)
            },
            "7단 pt": r["7단 pt"],
            "순증감": r["순증감"] if width >= 85 else "-",
            "제외": r["제외 쌍"],
        }
        play[name] = {k: r[k] for k in ("화료율", "방총률", "리치율", "부로율")}
        declared = f"{r['WU선언율']}/{r['상대선언율']}".replace("%", "")
        play[name]["선언율"] = "-" if declared == "-/-" else declared
    print_table("회차 상대", scores)
    if not any(v != "-" for row in play.values() for v in row.values()):
        return
    watch_line(
        "WU/상대(%)  화료·방총·리치·부로는 좌석·국 기준  선언율은 리치 기회 기준"
    )
    print_table("회차 상대", play)


def _rate(value, n):
    return f"{value:,}/{n:,} ({value / n:.1%})" if n else "-"


def detail_rows(game):
    sides = game["breakdown"]
    print(
        "  모델  배치       좌석     평균      1위      2위      3위      4위   7단 배점 pt/좌석  순증감 점/좌석"
    )
    for label, (total, one, three, _) in sides.items():
        for role, values in (("전체   ", total), ("단독   ", one), ("세 자리", three)):
            if values.get("n"):
                rates = "".join(f"{p:8.2%}" for p in values["rates"])
                print(
                    f"  {'WU  ' if label == 'WU' else label}  {role}  {values['n']:>7,}"
                    f"  {values['avg_rank']:>7.3f}{rates}"
                    f"  {values['dan']:+16.2f}  {_fmt(values['net_score'], '+,.0f'):>13}"
                )
    if ci := game.get("dan_ci"):
        print(
            f"  WU 전체 7단 배점  시드 쌍 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pt/좌석"
        )
    for label, (_, _, _, stats) in sides.items():
        if not stats.get("hands"):
            continue
        declared = stats.get("actions.riichi", 0)
        direct = stats.get("riichi.direct", 0)
        later = stats.get("riichi.later", 0)
        measured = "riichi.later" in stats
        print(
            f"  {label}  선언/기회 {_rate(declared, stats.get('offers.riichi'))}"
            f"  선언패 방총 {_rate(direct, declared) if measured else '-'}"
            f"  선언 통과 후 방총 {_rate(later, declared - direct) if measured else '-'}"
        )
        for stage in (3, 4):
            key = f"south{stage}."
            if any(key + f"{r}.n" in stats for r in range(1, 5)):
                n = stats.get(key + "4.n", 0)
                print(
                    f"  {label}  남{stage}국 첫 진입 → 최종"
                    f"  1위 유지 {_rate(stats.get(key + '1.stay', 0), stats.get(key + '1.n'))}"
                    f"  3→4위 {_rate(stats.get(key + '3.last', 0), stats.get(key + '3.n'))}"
                    f"  4위 탈출 {_rate(n - stats.get(key + '4.last', 0), n)}"
                )
    stats = sides["WU"][3]
    for key, title in (("tenpai", "비리치 텐파이"), ("ron", "선택한 미확인패 론 가능")):
        prefix = f"forecast.{key}."
        n = stats.get(prefix + "n", 0)
        if n:
            print(
                f"  WU 선택 타패 × 상대 모델 좌석  {title}  {n:,}건"
                f"  예측 {stats[prefix + 'pred'] / n:.2%}  실제 {stats[prefix + 'true'] / n:.2%}"
                f"  Brier {stats[prefix + 'brier'] / n:.4f}"
            )
    if not any(k.startswith("forecast.") for k in stats):
        print("  상대 예측 집계 없음")


def _forecast_rows(stats, *, games=None, opponent=None):
    training = games is None

    def metric(key):
        if training:
            return (stats.get("predictor_metrics") or {}).get(key, {})
        prefix = "forecast." + ("tenpai" if key == "tenpai_quiet" else key) + "."
        n = stats.get(prefix + "n")
        if not n:
            return {}
        if key in ("hand_ron", "no_safe_riichi"):
            return {"n": n, "ron_auc": stats[prefix + "sum"] / n}
        return {
            "n": n,
            "positive": stats[prefix + "true"],
            "mean_p": stats[prefix + "pred"] / n,
            "brier": stats[prefix + "brier"] / n,
            "auc": stats.get(prefix + "auc"),
        }

    def auc(key):
        m = metric(key)
        if not m.get("n"):
            return "-"
        score = m.get("auc", m.get("ron_auc"))
        return f"{score:.3f}/{m['n']:,}" if score is not None else "-"

    def calibration(key):
        m = metric(key)
        if not m.get("n") or m.get("mean_p") is None:
            return "-"
        return f"{100 * m['mean_p']:.2f}/{100 * m['positive'] / m['n']:.2f}"

    rates = decision_rates(stats)
    rival = decision_rates(opponent or {})
    tenpai = metric("tenpai_quiet")
    sections = {
        "대상": {
            "반장": _fmt(stats.get("matches") if training else games, ","),
            "WU기회": rates["리치 기회"],
            "WU선언율": rates["선언율"],
            "상대기회": rival["리치 기회"],
            "상대선언율": rival["선언율"],
            "비리치텐파이": calibration("tenpai_quiet"),
            "표본": _fmt(tenpai.get("n"), ","),
            "Brier": _fmt(tenpai.get("brier"), ".4f"),
            # Training scores all legal candidates rather than the chosen tile.
            "선택패 론": "-" if training else calibration("ron"),
        },
        "리치 기회": {
            "같은 패 보류": rates["같은 패 보류율"],
            "기타": rates["기타율"],
            "첫 선언율": rates["첫 기회 선언율"],
            "선제 선언율": rates["상대 리치 없음 선언율"],
            "추격 선언율": rates["상대 리치 있음 선언율"],
        },
        "AUC/표본": {
            "비리치텐파이": auc("tenpai_quiet"),
            "텐파이 대기": auc("wait_ready"),
            "비리치 론": auc("ron_quiet"),
            "리치 론": auc("ron_riichi"),
            "손패 내 론": auc("hand_ron"),
            "안전패 없는 리치": auc("no_safe_riichi"),
        },
    }
    for arm, title in (("reach", "선언"), ("hold", "보류")):
        key = f"response_{arm}_"
        sections[title + " 후"] = {
            "표본": _fmt(metric(key + "later_hit").get("n") or None, ","),
            "방총": calibration(key + "later_hit"),
            "내 론": calibration(key + "later_ron"),
            "수비전환 AUC/표본": auc(key + "switch_fold"),
        }
    return sections


def forecast_folder(out, game):
    return out / "arena-forecast" / f"{game['step']:04}" / review.name(game["opponent"])


def cached_forecast(out, game):
    path = forecast_folder(out, game) / "summary.json"
    if path.is_file():
        data = review.read(path)
        if data.get("version") == 1 and data["source"] == game["forecast_key"]:
            return data
    return None


def predictor_groups(games, last):
    """Keep the latest successful result independently for each opponent."""
    history = {}
    failed = {}
    for g in games:
        name = g["opponent"]
        if g["error"]:
            failed[name] = g["step"]
        elif g["pairs"]:
            failed.pop(name, None)
            history.setdefault(name, []).append(g)
    for name, at in failed.items():
        print(f"{at}회 {name} 대결 실패")
    # Keep per-checkpoint denominators and AUCs intact, even when opponents
    # were evaluated on different schedules. No empty columns for unseen bots.
    return [
        [g for g in group if g is not None]
        for group in zip_longest(*(islice(reversed(h), last) for h in history.values()))
    ]


def _watch_forecasts(sources, section):
    """Two short tables per screen using the same cached forecast denominators."""
    first, second = {}, {}
    for name, data in sources.items():
        base = data["대상"]
        if section == "riichi":
            choices = data["리치 기회"]
            first[name] = {
                "기회": base["WU기회"],
                "WU선언": base["WU선언율"],
                "상대선언": base["상대선언율"],
                "보류": choices["같은 패 보류"],
                "기타": choices["기타"],
                "선제": choices["선제 선언율"],
                "추격": choices["추격 선언율"],
            }
            second[name] = {
                f"{arm} {key}": data[arm + " 후"][key]
                for arm in ("선언", "보류")
                for key in ("방총", "내 론")
            }
        else:
            first[name] = {
                k: base[k] for k in ("비리치텐파이", "표본", "Brier", "선택패 론")
            }
            short = {"텐파이 대기": "대기", "안전패 없는 리치": "안전패 없음"}
            second[name] = {
                short.get(k, k): v.partition("/")[0]
                for k, v in data["AUC/표본"].items()
            }
    print_table("대상", first)
    if not any(v != "-" for row in second.values() for v in row.values()):
        return
    if section == "riichi":
        print("첫 타패 통과 후  상대 한 자리당 예측/실제(%)")
    else:
        print("AUC  대기는 텐파이 상대 기준  안전패 없음은 리치 상대 기준")
    print_table("대상", second)


def predictor_tables(out, run, step, games, only_step, last, *, watch_section=None):
    groups = predictor_groups(games, last)
    if not groups:
        print("집계된 대결 결과 없음")
        groups = [[]]
    schedule = run.get("schedule", ())

    def normal(s):
        if not schedule:
            return s
        for i in range(min(s, len(schedule)), 0, -1):
            if schedule[i - 1] == "normal":
                return i

    latest = normal(only_step or step)
    anchors = [
        normal(max((g["step"] for g in group), default=only_step or step))
        for group in groups
    ]
    steps = {latest} if watch_section else {latest, *anchors}
    records = review.normal_records(out, steps - {None, 0})
    if watch_section:
        label = (
            "리치 기회와 선택률  상대선언 외 WU 기준"
            if watch_section == "riichi"
            else "WU의 상대 예측  확률은 예측/실제(%)"
        )
        watch_line(f"저장 {step}회  {label}  @저장 회차")
    else:
        watch_line(
            f"저장 {step}회  리치 기회와 선언율  WU의 상대 예측  @저장 회차  확률은 예측/실제(%)"
        )
    restored = False
    for group, anchor in zip(groups, anchors, strict=True):
        sources = {}
        for i in dict.fromkeys((latest,) if watch_section else (latest, anchor)):
            if i in records:
                sources[f"자기{i}"] = _forecast_rows(records[i])
        for g in sorted(group, key=lambda g: -g["step"]) if watch_section else group:
            name = f"{g['opponent']}@{g['step']}"
            stats = g["breakdown"]["WU"][3]
            if saved := cached_forecast(out, g):
                stats = stats | saved["stats"]
                name += "*"
                restored = True
            sources[name] = _forecast_rows(
                stats, games=2 * g["pairs"], opponent=g["breakdown"]["상대"][3]
            )
        if not sources:
            print("일반 자기대국 측정 대기")
            continue
        if watch_section:
            _watch_forecasts(sources, watch_section)
            continue
        sections = next(iter(sources.values()))
        label_width = max(map(cells, (*sources, *sections)))
        for title in sections:
            print_table(
                title,
                {name: data[title] for name, data in sources.items()},
                label_width=label_width,
            )
    if watch_section:
        watch_line(
            ("* 복원 포함  " if restored else "")
            + "자기는 학습 표본, 대결 예측은 상대 모델 좌석 기준"
        )
        return
    watch_line(
        "자기는 학습 표본, 대결은 상대 모델 좌석 기준. 세부 표는 기록이 있는 대상만 표시."
        if not restored
        else "* 복원 결과 포함. 자기는 학습 표본, 대결은 상대 모델 좌석 기준."
    )
