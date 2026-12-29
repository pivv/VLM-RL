"""Read paired arena totals without loading models, game files or torch."""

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
                "rates": all_seats.get("rank_rates") or [None],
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


def summary_header():
    print(
        "  회차   일반 반장  상대        유효반장  WU평균  차이 [시드 쌍 95% CI]    단독   세 자리    4위율   7단 pt/좌석  순증감/좌석"
    )


def summary_row(game):
    total, one, three, _ = game["breakdown"]["WU"]
    ci = game["ci"]
    interval = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"
    excluded = f"  제외 {game['excluded']}쌍" if game["excluded"] else ""
    print(
        f"{game['step']:>5}  {_fmt(game['matches'], ','):>10}  {game['opponent']:<10}"
        f"{game['pairs'] * 2:>8,}  {_fmt(total.get('avg_rank'), '.3f'):>6}"
        f"  {game['gap']:+.3f} {interval:>16}"
        f"  {_fmt(one.get('avg_rank'), '.3f'):>6}  {_fmt(three.get('avg_rank'), '.3f'):>7}"
        f"  {_fmt(total.get('rates', [None])[-1], '.2%'):>7}  {_fmt(total.get('dan'), '+.2f'):>11}"
        f"  {_fmt(total.get('net_score'), '+,.0f'):>10}{excluded}"
    )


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
