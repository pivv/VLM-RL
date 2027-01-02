"""Read completed WU arena analyses. No checkpoint, replay or ML runtime needed."""

from collections import Counter

from experiments import mahjong_wu_arena_report as report
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_display import DORA_AMOUNTS, YAKU_PROFILES, print_table
from experiments.mahjong_wu_scale import rank_points
from experiments.mahjong_wu_standings import round_label

VERSION = 1
DRAW_VERSION = 1
AUDIT = (
    "defense",
    "diagnosis",
    "situations",
    "safety",
    "predictor",
    "river",
    "meld",
    "yaku",
)
SECTIONS = (
    "match",
    "timing",
    "overview",
    "riichi",
    "draw",
    "inputs",
    "response",
    "rank",
    "grp",
    "endgame",
    "q",
    *AUDIT,
)


def needs_boundaries(row):
    placement = row.get("placement", {})
    group = placement.get("groups", {}).get("전체", {})
    if "hand_end" in group and "current_top1" not in group["hand_end"]:
        return True
    if "GRP" not in group.get("baseline", {}):
        return False
    bounds = placement.get("boundaries")
    return bounds is None or (bool(bounds) and "post_rank_top1" not in bounds)


def needs_grp_audit(row):
    source = row.get("grp_source")
    return (
        source not in (None, "progress", "당시 GRP 없음")
        and source not in row.get("missing", ())
        and ("grp_audit" not in row or "transfer" in (row["grp_audit"] or {}))
    )


def needs_waits(row):
    return (
        "predictor" in (row.get("audit") or {}).get("profiles", {})
        and "wait_metrics" not in row
    )


def needs_public(row, run):
    return run.get("public_interaction") and row.get("audit") and "public" not in row


def cached(out, game, *, draw=False):
    path = report.forecast_folder(out, game) / (
        "draw-gate.json" if draw else "analysis.json"
    )
    if path.is_file():
        row = review.read(path)
        if (
            row.get("version") == (DRAW_VERSION if draw else VERSION)
            and row.get("source") == game["forecast_key"]
            and row.get("step") == game["step"]
            and row.get("opponent") == game["opponent"]
        ):
            return row


def completed(out):
    """Use the journal's exact successful retry, including its set of paired seeds."""
    from experiments.mahjong_wu_evaluation import arena_status

    pointer = review.latest(out)
    if not pointer:
        raise ValueError(f"저장된 WU 실행 없음  {out}")
    sources = {}
    status = arena_status(
        out,
        review.read(out / "run.json"),
        review.read(pointer)["step"],
        details=True,
        sources=sources,
    )
    games = sorted(
        (g for g in status["results"] if g["pairs"]),
        key=lambda g: g["step"],
        reverse=True,
    )
    return games, sources


def records(out, *, last=1, opponent=None, section=None, games=None, grp_blocked=None):
    """Select the last N ready analyses independently per opponent."""
    if games is None:
        games, _ = completed(out)
    counts = Counter()
    selected, waiting = [], []
    public = section in ("response", "inputs")
    if public:
        run = review.read(out / "run.json")
        if not run.get(
            "public_hybrid" if section == "inputs" else "public_interaction"
        ):
            return [], []
    for game in games:
        name = game["opponent"]
        if opponent and name != opponent:
            continue
        if last and counts[name] >= last:
            continue
        row = cached(out, game, draw=True) if section == "draw" else cached(out, game)
        if public and (not row or "public" not in row):
            waiting.append(f"{name}@{game['step']}")
            continue
        if (
            section == "grp"
            and grp_blocked is not None
            and row
            and not row.get("grp")
            and row.get("grp_source") in (row.get("missing") or [])
        ):
            # A completed backfill can lack the original GRP. Keep looking
            # for earlier usable matches without counting this as pending.
            grp_blocked.append(row)
            continue
        if row is None or (
            row.get("missing")
            and (
                (section in (*AUDIT, "q") and not row.get("audit"))
                or (section == "rank" and not row.get("placement"))
                or (section == "grp" and not row.get("grp"))
            )
        ):
            waiting.append(f"{name}@{game['step']}")
            continue
        selected.append(row)
        counts[name] += 1
    return selected, waiting


def show_missing(rows, *, grp_only=False):
    """A single historical GRP can be missing for every opponent at one step."""
    groups = {}
    for row in rows:
        for reason in row.get("missing") or []:
            if not grp_only or reason == row.get("grp_source"):
                groups.setdefault((row["step"], reason), []).append(row["opponent"])
    for (step, reason), names in groups.items():
        print(f"{step}회 {', '.join(names)}  {reason}")


def overview(rows):
    table = {}
    for row in rows:
        name = row["opponent"]
        placement = row.get("placement", {}).get("groups", {}).get("전체", {})

        def brier(data):
            return f"{data['brier4']:.4f}" if data else "-"

        fields = {
            "반장": f"{2 * row['pairs']:,}",
            "WU Brier4": brier(placement),
            "GRP": brier(placement.get("baseline", {}).get("GRP")),
            "현재순위": brier(placement.get("baseline", {}).get("현재 순위")),
        }
        for side, label in (("WU", "WU"), (name, "상대")):
            stats = row.get("audit", {}).get("matched", {}).get(side, {})
            t = stats.get("totals", {})
            fields[label + " 실제/제한"] = (
                f"{100 * t['played'] / t['n']:.2f}/{100 * t['min_preserve'] / t['n']:.2f}"
                if t.get("n") and "min_preserve" in t
                else "-"
            )
        table[f"{name}@{row['step']}"] = fields
    print_table("대상", table)
    print("Brier4는 실제 WU 행동에서 최종 4위 확률 오차. 낮을수록 좋음.")
    print(
        "실제/제한은 각자 차례의 즉시 론 가능률(%). 제한은 현 선택보다 샨텐을 악화시키지 않는 WU 최저 위험패."
    )


def _pct(k, n):
    return f"{k / n:.2%}" if n else "-"


def _compact(row, section, detail=False, *, grouped=False):
    """Keep each opponent and checkpoint separate, including the two lineups."""
    name = row["opponent"]
    audit = row.get("audit", {})
    if section == "rank":
        r = row.get("placement", {}).get("groups", {}).get("전체")
        if r:
            fields = {
                "행동": f"{r['n']:,}",
                "적중": f"{r['top1']:.1%}",
                "NLL": f"{r['nll']:.3f}",
                "4위 예상/실제": f"{r['predicted'][3]:.1%}/{r['actual'][3]:.1%}",
                "Brier4": f"{r['brier4']:.4f}",
            }
            grp = r["baseline"].get("GRP")
            if grouped:
                for label in ("GRP", "현재 순위"):
                    base = r["baseline"].get(label)
                    fields[label] = f"{base['brier4']:.4f}" if base else "-"
                yield "", fields
                return
            fields["WU−GRP 95% CI"] = _interval(
                grp.get("delta4_ci") if grp else None, 4
            )
            current = r["baseline"].get("현재 순위", {}).get("top1")
            fields["국 시작 유지"] = f"{current:.1%}" if current is not None else "-"
            yield "", fields
    elif section == "grp":
        for wu in (True, False):
            # Same boundary and starting seat rank. Do not average Brier across strata.
            for r in row["grp"]:
                if r["wu"] == wu and (detail or r["rank"] in (3, 4)):
                    yield (
                        (" WU" if wu else " 상대")
                        + f" {round_label(r['round'])} {r['rank']}위",
                        {
                            "좌석": f"{r['n']:,}",
                            "4위 예상": f"{r['p4']:.1%}",
                            "실제": _pct(r["last"], r["n"]),
                            "Brier": f"{r['brier']:.4f}",
                            "진행도": f"{r['progress_brier']:.4f}",
                        },
                    )
    elif section == "endgame":
        for r in row["endgame"]:
            m = r["transitions"]
            if any(map(sum, m)):
                yield (
                    (" WU" if r["wu"] else " 상대") + " " + round_label(r["round"]),
                    {
                        "4위 탈출": _pct(sum(m[3][:3]), sum(m[3])),
                        "3→4위": _pct(m[2][3], sum(m[2])),
                        "1·2→4위": _pct(m[0][3] + m[1][3], sum(map(sum, m[:2]))),
                    },
                )
    elif section == "diagnosis":
        for side, data in audit.get("matched", {}).items():
            if data:
                c = data["totals"]
                yield (
                    " WU" if side == "WU" else " 상대",
                    {
                        "타패": f"{c['n']:,}",
                        "실제": _pct(c["played"], c["n"]),
                        "WU 최저": _pct(c["min"], c["n"]),
                        "샨텐 유지·개선": _pct(c["min_preserve"], c["n"]),
                        "제한−실제 CI(%p)": _interval(
                            data["ci_pp"].get("min_preserve"), 2
                        ),
                    },
                )
    elif section in ("defense", "safety", "situations", "q"):
        groups = {
            "defense": ["all"],
            "safety": ["no_safe", "bypass", "quiet"],
            "situations": ["first_riichi", "chase", "dama_choice", "south4"],
            "q": ["all"],
        }[section]
        labels = {
            "no_safe": "안전패 없음",
            "bypass": "안전패 보유·미확인 선택",
            "quiet": "리치 없음",
            "first_riichi": "선제",
            "chase": "추격",
            "dama_choice": "보류",
            "south4": "남4국",
        }
        for side in ["WU", name] if section in ("defense", "safety") else ["WU"]:
            for key in groups:
                c = audit.get("defense", {}).get(side, {}).get(key, {})
                n = c.get("n")
                if not n:
                    continue
                if section == "q":
                    if c.get("q_rows"):
                        yield (
                            "",
                            {
                                "타패": f"{c['q_rows']:,}",
                                "Q 론 노출": _pct(c["q_legal"], c["q_rows"]),
                                "갈림": f"{c['q_dilemmas']:,}",
                                "Q 3패 회피": _pct(c["q3_exit"], c["q_dilemmas"]),
                                "Actor 3패 회피": _pct(
                                    c["actor3_exit"], c["q_dilemmas"]
                                ),
                            },
                        )
                    continue
                fields = {
                    "타패": f"{n:,}",
                    "실방총": _pct(c["hits"], n),
                    "실제 론 노출": _pct(c["legal"], n),
                    "예측 최저": _pct(c["min_legal"], n),
                    "동일 샨텐 최저": _pct(c["same_legal"], n),
                }
                if grouped and section == "defense":
                    fields["Q 노출"] = _pct(c.get("q_legal", 0), c.get("q_rows"))
                yield (
                    (" WU" if side == "WU" else " 상대")
                    + (" " + labels[key] if key in labels else ""),
                    fields,
                )
    else:
        profile = audit.get("profiles", {}).get(section, {})
        labels = profile
        if section == "yaku":
            labels = dict.fromkeys((*YAKU_PROFILES.values(), *profile))
        for label in labels:
            if label not in CORE[section] or label not in profile:
                continue
            c = profile[label]
            if not c.get("n") and section != "yaku":
                continue
            n = c["n"]
            yield (
                " " + label,
                {
                    "표본": f"{n:,}",
                    "예측": _pct(c["predicted"], n),
                    "실제": _pct(c["actual"], n),
                    "Brier": f"{c['square'] / n:.4f}" if n else "-",
                },
            )


def _interval(bounds, precision):
    return (
        "[" + ", ".join(f"{x:+.{precision}f}" for x in bounds) + "]" if bounds else "-"
    )


CORE = {
    "river": {f"옆패 {i:+} 대기|텐파이" for i in (-2, -1, 1, 2)}
    | {"전체 버림패 ±1 대기|텐파이", "전체 버림패 ±2 대기|텐파이"},
    "meld": {"tanyao", "toitoi", "honitsu", "chinitsu", "yakuhai"},
    "yaku": {
        "화료",
        "tanyao",
        "yakuhai",
        "혼·청일색",
        *YAKU_PROFILES.values(),
        "삼색동순",
        "삼색동각",
        "일기통관",
    },
    "predictor": {"텐파이", "대기|텐파이", "론 가능·미확인", "울기"},
}
NOTES = {
    "rank": "실제 WU 행동에서 반장 최종 순위. GRP는 국 시작 기준. WU−GRP 4위 Brier 차이가 음수면 WU 우세.",
    "grp": "남3·4국과 서1~4국 첫 진입 시 최종 4위 확률. 진행도 기준과 Brier 비교.",
    "diagnosis": "같은 손패에서 즉시 론 가능률 비교. 제한은 실제 선택보다 샨텐을 악화시키지 않는 후보.",
    "defense": "실방총은 실제 정산, 대안은 즉시 론 가능 여부. 이후 진행은 미측정.",
    "q": "갈림은 론패·회피패가 공존하는 타패. 3패 회피는 상위 3개에 회피패가 있는 비율.",
    "river": "같은 무늬 미확인 ±1·2패. 전체는 중복 패종을 제외하고 옆패는 직전 타패 기준. 대기는 텐파이 조건부.",
    "meld": "화료한 상대의 부로별 역 관련성. 반복 관측 포함.",
    "yaku": "상대 손패 도라, 화료 및 화료 조건부 역. 반복 관측 포함.",
    "predictor": "WU 차례에서 관측한 세 좌석 기준. 같은 모델 좌석 포함.",
}


def draw_results(rows, detail):
    if not rows:
        print(
            "게이트 대조 기록 없음. arena-backfill --draw-gate --last 1 실행 후 자동 반영."
        )
        return
    print("WU 34종 쯔모 전망  정상 → Actor 게이트 제거  후속 타패 재계산  강제 수 제외")
    table, reach, masked = {}, {}, {}
    for row in rows:
        for tag, c in row["draw"].items():
            name = f"{row['opponent']}@{row['step']}"
            label = name if tag == "전체" else f"{name} {tag}"
            n = c["n"]
            if detail or tag == "전체":
                table[label] = {
                    "결정": f"{n:,}",
                    "재현": _pct(c["reproduced"], n),
                    "행동 변경": f"{c['changed']:,}",
                    "변경률": _pct(c["changed"], n),
                    "평균 TV": f"{c['tv'] / n:.4%}",
                    "패 변경": f"{c['cut']:,}" if "cut" in c else "-",
                }
            if "masked_tv" in c and (detail or tag in ("전체", "리치 기회")):
                masked[label] = {
                    "결정": f"{n:,}",
                    "행동 변경": f"{c['masked_changed']:,}",
                    "변경률": _pct(c["masked_changed"], n),
                    "평균 TV": f"{c['masked_tv'] / n:.4%}",
                    "패 변경": f"{c['masked_cut']:,}" if "masked_cut" in c else "-",
                    "평균P 정상/가림": f"{c['p'] / n:.1%}/{c['masked_p'] / n:.1%}"
                    if "masked_p" in c
                    else "-",
                    "선언율 정상/가림": f"{c['reach'] / n:.1%}/{c['masked_reach'] / n:.1%}"
                    if "masked_reach" in c
                    else "-",
                }
            if tag == "리치 기회" or (detail and tag in ("선제", "추격")):
                reach[name if tag == "리치 기회" else label] = {
                    "기회": f"{n:,}",
                    "평균P 정상/제거": f"{c['p'] / n:.1%}/{c['off_p'] / n:.1%}",
                    "정상": _pct(c["reach"], n),
                    "제거": _pct(c["off"], n),
                    "제거 ↓/↑": f"{c['down']}/{c['up']}",
                    "개별 1위": _pct(c["joint"], n),
                    "개별 ↓/↑": f"{c['joint_down']}/{c['joint_up']}",
                }
    if table:
        print_table("대상", table)
    if reach:
        print_table("선언율", reach)
    if masked:
        print("정상 → 34종 쯔모별 계산값만 가림  게이트·패종·잔여 장수 유지")
        print_table("대상", masked)
    if any("masked_tv" not in r["draw"].get("전체", {}) for r in rows):
        print(
            "계산값 가림 기록이 없는 대결은 arena-backfill --draw-gate --refresh 로 추가 가능"
        )
    print(
        "TV는 전체 행동 확률 차이 절댓값 합의 절반. 재현은 정상 선택과 패보의 일치율."
    )
    print(
        "개별 1위는 정상 확률에서 행동 하나만 최대인 수. ↓/↑는 정상 대비 선언 취소/추가. 대국 결과는 미측정."
    )


def show_waits(rows, detail=False):
    data = {f"{r['opponent']}@{r['step']}": r.get("wait_metrics", {}) for r in rows}
    if any(needs_waits(r) for r in rows):
        print("대기 형태 집계 대기 · arena-backfill로 기존 자료 갱신")
    if any(r.get("wait_metrics") == {} for r in rows):
        print("대기 형태 예측을 기록하지 않은 대결은 제외")
    display.wait_summary(data)
    if not detail:
        return
    print(
        "대기 포함·위치는 상대 좌석별, 대기패별은 실제 대기 패종별. 첫 텐파이·재진입·대기 변경·리치 기준."
    )
    for name, metrics in data.items():
        table = {}
        for key, label in display.WAIT_LABELS.items():
            metric = metrics.get(key, {})
            if n := metric.get("n"):
                auc = metric.get("auc")
                table[label] = {
                    "AUC": "-" if auc is None else f"{auc:.3f}",
                    "Brier": f"{metric['brier']:.4f}",
                    "예측/실측": f"{metric['mean_p']:.2%}/{metric['positive'] / n:.2%}",
                    "양성/표본": f"{metric['positive']:,}/{n:,}",
                }
        print_table(name, table)


def render(rows, section, detail=False, *, grouped=False):
    if section == "draw":
        return draw_results(rows, detail)
    if not rows:
        print("완료된 통합 분석 없음. arena-backfill 실행 후 자동 반영.")
        return
    if section in ("response", "inputs"):
        return public_results(rows, section, detail)
    if section == "rank":
        rank_boundaries(rows, detail)
    if section == "grp":
        grp_checks(rows, detail)
    if section == "overview":
        overview(rows)
        show_missing(rows)
        return
    if grouped and section == "rank":
        print("최종 4위 확률 오차  Brier4(WU)·GRP·현재 순위는 낮을수록 좋음")
    elif grouped and section == "defense":
        print("타패당 실방총과 즉시 론 노출 비교  Q는 상대 손패를 아는 오라클")
    elif section in NOTES:
        print(NOTES[section])
    if section == "predictor":
        show_waits(rows, detail)
    if section in ("yaku", "predictor") and not detail:
        labels = DORA_AMOUNTS.values() if section == "yaku" else ("34패 보유 장수",)
        bonus = {}
        for r in rows:
            profile = r.get("audit", {}).get("profiles", {}).get(section, {})
            for label in labels:
                c = profile.get(label, {})
                if n := c.get("n"):
                    bonus[f"{r['opponent']}@{r['step']} {label}"] = {
                        "표본": f"{n:,}",
                        "예측": f"{c['predicted'] / n:.3f}",
                        "실측": f"{c['actual'] / n:.3f}",
                        "MAE": f"{c['absolute'] / n:.3f}",
                        "RMSE": f"{(c['square'] / n) ** 0.5:.3f}",
                    }
        if bonus:
            print_table("도라(판)" if section == "yaku" else "패종별(장)", bonus)
        if bonus and section == "yaku":
            print(
                "숨은 도라 직접·34패는 같은 타패 기회에서 비교. 적5 보유율은 해당 적5가 공개되기 전 기준."
            )
    if section == "yaku":
        for key, name in (
            ("숨은 도라 직접", "숨은 도라·적5"),
            ("찬타 계열", "찬타 계열"),
            ("산안커", "산안커·이페코·량페코"),
        ):
            missing = [
                f"{r['opponent']}@{r['step']}"
                for r in rows
                if key not in r.get("audit", {}).get("profiles", {}).get("yaku", {})
            ]
            if missing:
                print(
                    f"{name} 예측 미기록 {len(missing)}건  "
                    + "  ".join(missing[:5])
                    + (" …" if len(missing) > 5 else "")
                    + "  예측이 켜진 저장본의 대결과 백필 후 표시"
                )
    if section == "endgame":
        print_table(
            "대상",
            {
                f"{r['opponent']}@{r['step']}": {
                    "서입/반장": f"{e['west']:,}/{e['matches']:,}",
                    "서입률": _pct(e["west"], e["matches"]),
                    "서장 국수": f"{e['west_hands']:,}",
                    "유국만관/전체 국": f"{e['nagashi']:,}/{e['hands']:,}",
                }
                for r in rows
                if (e := r.get("extensions"))
            },
        )
        print("서입은 반장당 한 번, 서장 국수는 연장 포함. 순위는 각 국 첫 진입 기준.")
    if detail and section != "grp":
        for row in rows:
            print(
                f"\n{row['opponent']}@{row['step']}  {2 * row['pairs']:,}반장  {section}"
            )
            print(row["sections"].get(section) or "미측정")
        return
    table = {
        f"{r['opponent']}@{r['step']}{suffix}": data
        for r in rows
        for suffix, data in _compact(r, section, detail, grouped=grouped)
    }
    if table:
        print_table("대상", table)
    else:
        print("해당 측정 기록 없음")


def grp_checks(rows, detail):
    accuracy, cases, gaps, transfers, dealer = {}, {}, {}, {}, {}
    examples = []
    for row in rows:
        name = f"{row['opponent']}@{row['step']}"
        audit = row.get("grp_audit")
        if not audit:
            continue
        for key, label in (("before", "국 전"), ("after", "국 후")):
            x = audit[key]
            target = f"{name} {label}"
            accuracy[target] = {
                "좌석·국": f"{x['n']:,}",
                "순위 유지": f"{x['current']:.2%}",
                "최빈": f"{x['mode']:.2%}",
                "기대순 정렬": f"{x['sorted']:.2%}",
                "정렬−유지(%p)": f"{100 * (x['sorted'] - x['current']):+.2f}",
            }
            cases[target] = {
                "최빈≠유지": f"{x['mode_changed']:,}",
                "최빈만 적중": f"{x['mode_wins']:,}",
                "유지만 적중": f"{x['mode_losses']:,}",
                **{
                    heading: _interval([100 * d for d in x[k]] if x[k] else None, 2)
                    for k, heading in (
                        ("mode_ci", "최빈−유지 CI"),
                        ("sorted_ci", "정렬−유지 CI"),
                    )
                },
            }
        pairs = audit["pairs"]
        for gap, g in pairs["gaps"].items():
            if detail or gap == "전체":
                gaps[f"{name} {gap}"] = {
                    "쌍": f"{g['n']:,}",
                    "기대순 역전": _pct(g["expected_reversals"], g["n"]),
                    "역전 예측": f"{g['p']:.2%}",
                    "실측": f"{g['actual']:.2%}",
                }
        if d := pairs["dealer"]:
            dealer[name] = {
                "쌍": f"{d['n']:,}",
                "친 남음": f"{d['with']:.3f}",
                "친 종료": f"{d['without']:.3f}",
                "차이": f"{d['with'] - d['without']:+.3f}",
            }
        tests = audit.get("transfers") or {"1000": audit["transfer"]}
        for points, test in sorted(tests.items(), key=lambda item: int(item[0])):
            label = f"{name} {int(points):,}점"
            for group, t in test.get("groups", {}).items():
                if not detail and group != "전체":
                    continue
                transfers[f"{label} {group}"] = {
                    "검사": f"{t['n']:,}",
                    "받고 하락": _pct(t["drops"], t["n"]),
                    "내고 상승": _pct(t["rises"], t["n"]) if "rises" in t else "-",
                    "양쪽 위반률": _pct(t["drops"] + t["rises"], 2 * t["n"])
                    if "rises" in t
                    else "-",
                    "기대순위 악화": _pct(t["worse_rank"], t["n"]),
                    "평균 Δ점": f"{t['mean']:+,.1f}",
                    "최소 Δ점": f"{t['min']:+,.1f}",
                }
            if detail and (w := test.get("worst")):
                _, index, honba, *scores = w["board"]
                seats = "동남서북"
                examples.append(
                    f"{label}  {round_label(index)} {honba}본장  기가부터 {'/'.join(map(str, scores))}  "
                    f"{seats[w['donor']]}→{seats[w['receiver']]}  기대 보상 {w['before']:+,.1f} → {w['after']:+,.1f}점"
                )
    if accuracy:
        print(
            "반장 최종 순위 적중 · 마지막 국 제외 · WU 좌석당 국별 1건 · 최빈은 자리별, 기대순은 네 자리 정렬"
        )
        print_table("대상", accuracy)
        if detail:
            print(
                "최빈과 유지가 다를 때 적중 수 · 적중률 차이는 전체 기준 시드 쌍 95% CI (%p)"
            )
            print_table("대상", cases)
    if transfers:
        print(
            "국 후 타가 한 명에게서 WU로 점수 이동 · 공탁 고정 · 0.01점 초과 역방향만 집계"
        )
        print(
            "양쪽 위반률은 받고 하락과 내고 상승의 평균. 나머지 순위·점수 변화는 WU 기준."
        )
        print_table("대상", transfers)
        if examples:
            print("최대 하락 사례 · 자리는 기가 기준")
            for example in examples:
                print(example)
    if gaps:
        print(
            "국 후 점수차 · 네 자리 중 동점 제외 · 기대순 역전은 하위자의 기대 순위가 더 좋은 비율"
        )
        print("역전 예측은 24가지 순위 조합에서 하위자가 앞서서 끝날 확률의 평균")
        print_table("대상", gaps)
    if detail and dealer:
        print(
            "남장 두 자리 점수 교환 · 같은 낮은 점수의 기대 순위 · 현재 친 포함, 자리와 친 순서의 복합 효과"
        )
        print_table("대상", dealer)
    if any(needs_grp_audit(row) for row in rows):
        print("GRP 기대 순위·점수 검증 대기 · arena-backfill로 기존 자료 갱신")


def rank_boundaries(rows, detail):
    table, full, rewards = {}, {}, {}
    hands, final, orders = {}, {}, {}
    for row in rows:
        name = f"{row['opponent']}@{row['step']}"
        report = row.get("placement", {})
        own = report.get("groups", {}).get("전체", {})
        seats = {"": own, " 상대": report.get("rivals", {})}
        if detail:
            seats.update(
                {f" {k}": v for k, v in report.get("relative_seats", {}).items()}
            )
        for suffix, group in seats.items():
            if not (h := group.get("hand_end")):
                continue
            base = h.get("current_top1")
            ci = h.get("gain_ci")
            hands[name + suffix] = {
                "표본": f"{h['n']:,}",
                "국 시작 유지": f"{base:.1%}" if base is not None else "-",
                "WU": f"{h['top1']:.1%}",
                "차이(%p)": f"{100 * (h['top1'] - base):+.2f}"
                if base is not None
                else "-",
                "시드 쌍 95% CI": _interval([100 * x for x in ci] if ci else None, 2),
                "최종 WU": f"{group.get('final', group)['top1']:.1%}",
            }
        if r := row.get("placement", {}).get("reward"):
            rewards[name] = {
                "좌석·국": f"{r['n']:,}",
                "국 전 RMSE": f"{r['before']:.3f}",
                "국 후 RMSE": f"{r['after']:.3f}",
                "MSE 감소": f"{r['mse_gain']:+.2f}",
                "시드 쌍 95% CI": _interval(r["mse_gain_ci"], 2),
            }
        b = row.get("placement", {}).get("boundaries")
        if not b:
            continue
        if order := b.get("orders"):
            orders[name] = {
                "행동": f"{order['n']:,}",
                "국 전 GRP": f"{order['before']:.4f}",
                "행동 WU": f"{order['action']:.4f}",
                "국 후 GRP": f"{order['after']:.4f}",
                "WU−전 95% CI": _interval(order["action_minus_before_ci"], 4),
                "후−WU 95% CI": _interval(order["after_minus_action_ci"], 4),
            }
        final[name] = {
            "행동": f"{b['before']['n']:,}",
            "국 전 순위": f"{b['current_top1']:.1%}" if "current_top1" in b else "-",
            "국 전 GRP": f"{b['before']['top1']:.1%}",
            "행동 WU": f"{b['action']['top1']:.1%}",
            "국 후 순위": f"{b['post_rank_top1']:.1%}"
            if "post_rank_top1" in b
            else "-",
            "국 후 GRP": f"{b['after']['top1']:.1%}",
        }
        table[name] = {
            "행동": f"{b['before']['n']:,}",
            **{
                title: f"{b[k]['brier4']:.4f}"
                for k, title in (
                    ("before", "국 전 GRP"),
                    ("action", "행동 WU"),
                    ("after", "국 후 GRP"),
                )
            },
            "후−전 95% CI": _interval(b["before"]["after_delta4_ci"], 4),
            "후−WU 95% CI": _interval(b["action"]["after_delta4_ci"], 4),
        }
        for key, title in (
            ("before", "국 전 GRP"),
            ("action", "행동 WU"),
            ("after", "국 후 GRP"),
        ):
            v = b[key]
            full[f"{name} {title}"] = {
                "적중": f"{v['top1']:.1%}",
                "NLL": f"{v['nll']:.3f}",
                "4분류 Brier": f"{v['brier']:.4f}",
                "보상 RMSE": f"{v['rmse']:.3f}",
            }
    if hands:
        print("국 정산 순위 적중 · 차이는 WU−국 시작 유지 · 마지막 열은 반장 최종 적중")
        if any(r.get("placement", {}).get("rivals") for r in rows):
            print("기본은 행동자, 상대는 같은 행동에서 나머지 세 자리를 각각 평가")
        print_table("대상", hands)
    if final:
        print(
            "반장 최종 순위 적중 · 마지막 국 제외 · 같은 행동에서 국 전후 순위 유지와 GRP 비교"
        )
        print_table("대상", final)
    if orders:
        print(
            "반장 최종 24조합 NLL · 같은 행동에서 마지막 국 제외 · 낮을수록 좋음 · 시드 쌍 95% CI"
        )
        print_table("대상", orders)
    if rewards:
        print(
            "최종 순위 보상 예측 · WU 좌석당 국별 1건 · 마지막 국 제외 · MSE 감소가 양수면 국 후 GRP 개선"
        )
        print_table("대상", rewards)
    if table:
        print(
            "반장 종료 국 제외 · 같은 WU 행동에서 최종 4위 Brier 비교 · 음수면 정산 후 GRP 우세"
        )
        print_table("대상", table)
        if detail:
            print(
                "최종 순위 보상 RMSE는 +30/+15/0/−45 기준. 국 후 GRP는 다음 국 시작 점수판 사용."
            )
            print_table("대상", full)
    if any(needs_boundaries(r) for r in rows):
        print("국 정산 기준·국 전후 GRP 비교 대기 · arena-backfill로 기존 자료 갱신")


def public_results(rows, section, detail):
    table = {}
    if section == "inputs":
        print(
            "hybrid에서 한 경로씩 제거 · 후속 타패 재계산 · 정상→제거 · 종국 성적 미측정"
        )
        for row in rows:
            for key, groups in row["public"]["inputs"].items():
                for tag, c in groups.items():
                    if not detail and tag != "전체":
                        continue
                    name = f"{row['opponent']}@{row['step']} {key} 제거 {tag}"
                    n, offers = c["n"], c.get("offers", 0)
                    mixed = c.get("mixed", 0)
                    table[name] = {
                        "결정": f"{n:,}",
                        "재현": _pct(c["reproduced"], n),
                        "행동 변경": _pct(c["changed"], n),
                        "평균 TV": _pct(c["tv"], n),
                        "패 변경": f"{c['cut']:,}" if "cut" in c else "-",
                        "리치 기회": f"{offers:,}" if offers else "-",
                        "선언율": f"{c['reach'] / offers:.1%}→{c['off'] / offers:.1%}"
                        if offers
                        else "-",
                        "공존": f"{mixed:,}" if mixed else "-",
                        "론 노출": f"{c['on_ron'] / mixed:.2%}→{c['off_ron'] / mixed:.2%}"
                        if mixed
                        else "-",
                    }
        print_table("대상", table)
        print(
            "both는 두 경로 모두 제거. 론 노출은 론패와 회피패가 공존한 타패에서 계산."
        )
        return
    names = {
        "release": "3타 내 보유패 방출",
        "riichi": "다음 타패 리치",
        "dama": "다음 타패 다마",
        "draw": "쯔모",
        "push": "밀기",
        "fold": "내리기",
        "switch": "밀기 후 내리기",
        "hit": "방총",
        "reversal": "방총 시 역전당함",
        "call": "다음 타패 울기",
    }
    print("WU 타패가 통과한 국면 · 상대 모델 좌석 기준 · 방향은 행동 주체→대상")
    for row in rows:
        stats = row["public"]["response"]
        label = f"{row['opponent']}@{row['step']}"
        if not detail:
            table[label] = {
                title: f"{stats[key]['auc']:.3f}"
                if stats.get(key, {}).get("auc") is not None
                else "-"
                for key, title in names.items()
            }
            continue
        for prefix, direction in (
            ("", "상대→WU"),
            ("other_", "상대→상대"),
            ("wu_", "WU→상대"),
        ):
            for key, title in names.items():
                v = stats.get(prefix + key)
                if not v or not v["n"]:
                    continue
                who = (
                    "상대"
                    if key in ("release", "riichi", "dama", "draw")
                    else direction
                )
                table[f"{label} {who} {title}"] = {
                    "AUC": f"{v['auc']:.3f}" if v["auc"] is not None else "-",
                    "Brier": f"{v['brier']:.4f}",
                    "예측/실측": f"{v['mean_p']:.2%}/{v['positive'] / v['n']:.2%}",
                    "양성/표본": f"{v['positive']:,}/{v['n']:,}",
                }
    print_table("대상" if detail else "AUC 상대→WU", table)


def pair_results(out, *, last, opponent):
    """Read completed paired hanchans independently of the arena schedule."""
    table, seen = {}, Counter()
    for path in sorted((out / "pair-audit").glob("*/*/*-no-*.json"), reverse=True):
        data = review.read(path)
        cfg, stats = data["config"], data["summary"]
        name, key = cfg["opponent"], cfg["variant"]
        if opponent and opponent != name:
            continue
        if last and seen[name, key] >= last:
            continue
        seen[name, key] += 1
        fields = {"쌍": f"{stats['pairs']:,}", "경로 불일치": str(stats["unexpected"])}
        for k, label, places in (
            ("rank", "평균순위", 3),
            ("dan", "7단 pt", 2),
            ("last", "4위율(%p)", 2),
        ):
            values = stats[k]
            fields[label + " Δ [95% CI]"] = (
                f"{values['delta']:+.{places}f} " + _interval(values["ci"], places)
            )
        table[f"{name}@{cfg['step']} {key} 제거 {cfg['start']}/{cfg['device']}"] = (
            fields
        )
    if table:
        print(
            "별도 종국 대조 · 한 자리만 변경 · 제거−사용 · 평균순위와 4위율은 양수, 7단 pt는 음수면 사용 우세"
        )
        print_table("상대·회차·조건·시드", table)


def grp_eval(data, *, detail=False):
    """Display a pinned comparison without reading a checkpoint on the monitor."""
    labels = [
        f"{name} {s['inputs']}@{s['step']} ({s['sha256'][:8]})"
        for name, s in data["models"].items()
    ]
    print(f"저장 {data['step']}회 GRP 고정 대조  " + "  ".join(labels))
    models = data["models"]
    active = models["현역"]
    if active["inputs"] == "global":
        print(f"global 보상 적용 중  동일 현역 첫 기록 {active['first']}회")
    elif models.get("후보", {}).get("inputs") == "global":
        print("global 첫 채택 대기  기존 GRP로 보상 계산 중")
    if "기준" not in models:
        print("비교할 이전 GRP 없음  구조 변경 전후 개선 여부 미측정")
    if "자기대국" not in data["samples"]:
        print("미학습 자기대국 표본 없음  아레나만 평가")
    if data["arenas"]:
        print(
            "패보  " + "  ".join(f"{g['opponent']}@{g['step']}" for g in data["arenas"])
        )
    print(
        f"순위 보상(천점) {rank_points(data['utility'])}  네 자리 평균  반장별 동일 비중  마지막 국 제외"
    )
    print(
        "RMSE(점)·Brier·단조 위반은 낮을수록 좋음  순위↑보상↓는 순위 상승 중 기대 보상이 줄어든 비율"
    )
    table, comparison, transfers, groups = {}, {}, {}, {}
    for name, sample in data["samples"].items():
        print(
            f"{name}  {sample['matches']:,}반장  {sample['seeds']:,}시드  {sample['boards']:,}국"
            f"  단조성 {sample['probe_boards']:,}국  표본 없는 반장 제외 {sample['excluded']:,}건"
        )
        for model, record in sample["scores"].items():
            probe = record.get("probe", {})
            counts = probe.get("by_points", {})
            climbs = sum(v["climbs"] for v in counts.values())
            drops = sum(v["climb_drops"] for v in counts.values())
            key = f"{name} {model}"
            table[key] = {
                "국 전 RMSE": f"{record['pre_rmse']:,.1f}",
                "국 후 RMSE": f"{record['rmse']:,.1f}",
                "4위 Brier": f"{record['brier4']:.4f}",
                "단조 위반": f"{probe['rate']:.3%}"
                if probe.get("rate") is not None
                else "-",
                "순위↑보상↓": _pct(drops, climbs),
            }
            if detail:
                table[key].update(
                    {
                        "적중": f"{record['top1']:.1%}",
                        "Brier": f"{record['brier']:.4f}",
                        "NLL": f"{record['nll']:.3f}" if "nll" in record else "-",
                    }
                )
                for points, t in counts.items():
                    transfers[f"{key} {int(points):,}점"] = {
                        "이동": f"{t['n']:,}",
                        "받고 하락": _pct(t["drops"], t["n"]),
                        "내고 상승": _pct(t["rises"], t["n"]),
                        "순위↑보상↓": f"{t['climb_drops']:,}/{t['climbs']:,}",
                    }
        deltas = dict(sample["comparisons"])
        deltas["현역 국 전→후"] = sample["scores"]["현역"]["update"]
        for key, change in deltas.items():
            ci = change["ci"]
            decision = (
                "개선" if ci and ci[0] > 0 else "악화" if ci and ci[1] < 0 else "미정"
            )
            comparison[f"{name} {key}"] = {
                "MSE 감소": f"{change['gain']:+.3f}",
                "시드 95% CI": _interval(ci, 3),
                "판정": decision,
            }
        for key, group in sample["slices"].items():
            groups[f"{name} {key}"] = {
                "국": f"{group['boards']:,}",
                **{m: f"{v:,.1f}" for m, v in group["rmse"].items()},
            }
    print_table("같은 국 후 점수판", table)
    print("보상 MSE 감소(천점²)  양수면 화살표 오른쪽 우세  같은 시드를 묶어 재표집")
    print_table("대조", comparison)
    if detail:
        print("상대·국면별 국 후 RMSE(점)  국별 동일 비중  접전은 3·4위 점수차 기준")
        print_table("국면", groups)
        print_table("단조성", transfers)
    print(
        "현역은 실제 보상용, 후보는 학습 중. PRISM 행동 선택과 최종 성적에 미치는 효과는 미측정."
    )
