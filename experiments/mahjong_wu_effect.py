"""Descriptive diagnostics for paired PRISM trials, independent of the PPO loss."""

from collections import Counter, defaultdict

from experiments.mahjong_wu_standings import CASES, cases

# This threshold is for reporting, in the same rank utility units as trial_gaps.
# Bump the version if the definition changes. Never pool different definitions.
VERSION = 1
MARGIN = 1000

# Matching diagnostic bits in wu_special::StandingBank.
LEAD = {
    8: ("lead_pair", "선두 리치·보류"),
    2048: ("lead_ready", "선두 텐파이 가능"),
    4096: ("lead_one", "선두 최선 1샨텐"),
    8192: ("lead_far", "선두 최선 2샨텐 이상"),
    16384: ("lead_close", "선두 2위와 ≤3900점"),
    32768: ("lead_retreat", "선두 저위험 대안"),
    65536: ("lead_cheap", "남4 선두 저점 론·회피"),
}


def tags(root):
    """Carry retrospective strata to the learner, never to model inputs."""
    if root.standing is not None:
        s = root.standing
        result = [f"rank_s{3 + s.bucket % 2}_{s.rank}"]
        if s.rank == 1:
            for bit, (key, _) in LEAD.items():
                if not s.flags & bit:
                    continue
                if bit == 32768 and s.retreat >= 0 and s.retreat not in root.actions:
                    continue
                result.append(key)
        return tuple(result)
    if root.commitment is not None:
        return tuple("reach_" + k for k in cases(root.commitment.tags))
    return ()


def _beats(alt, base):
    # All gaps use the same reference action on the same sequence of walls.
    return alt[0] - base[0] >= MARGIN and all(
        a > b for a, b in zip(alt[1], base[1], strict=True)
    )


def account(stats, pair, sample, before, after):
    """Each decision counts once, even if several alternatives beat the baseline."""
    repeats = len(pair.trial_gaps)
    if repeats < 2:
        return
    gaps = {pair.played: (0.0, (0.0,) * repeats)}
    for c in pair.contrasts():
        if len(c.trial_gaps) != repeats:
            return
        gaps[c.alternative] = (c.gap, c.trial_gaps)
    events = ["repeated"]
    if sample in gaps:
        events.append("sample")
        if any(_beats(g, gaps[sample]) for g in gaps.values()):
            events.append("sample_gain")
    if before in gaps:
        events.append("actor")
        better = {i for i, g in gaps.items() if _beats(g, gaps[before])}
        if better:
            events.append("gain")
            if after not in gaps:
                events.append("unknown")
            elif after in better:
                events.append("adopt")
            if pair.kind.startswith(("tactics_riichi", "tactics_dama")):
                # The first two actions cut the same tile. Other tested actions
                # are ordinary discards and can evade a declaration-tile ron.
                reach, hold = pair.played, pair.alternative
                if pair.kind.startswith("tactics_dama"):
                    reach, hold = hold, reach
                if before in (reach, hold):
                    source = "reach" if before == reach else "hold"
                    for target, choices in (
                        ("same", better & {reach, hold}),
                        ("other", better - {reach, hold}),
                    ):
                        if choices:
                            key = source + "_" + target
                            events.append(key)
                            if after in choices:
                                events.append(key + "_adopt")
                            elif after not in gaps:
                                events.append(key + "_unknown")
        if after in gaps:
            events.append("both")
            if _beats(gaps[before], gaps[after]):
                events.append("worse")
    for key in (pair.kind, *pair.effect_tags):
        prefix = f"effect.{key}."
        for event in events:
            stats[prefix + event] += 1


def _ratio(n, d):
    return f"{int(n):,}/{int(d):,}" if d else "-"


def _pct(n, d):
    return f"{100 * n / d:.1f}" if d else "-"


def _per_million(n, steps):
    return f"{1e6 * n / steps:,.1f}" if steps else "-"


def _table(headers, rows):
    from experiments.mahjong_wu_display import cells

    widths = [max(map(cells, col)) for col in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        line = []
        for i, (v, w) in enumerate(zip(row, widths, strict=True)):
            pad = " " * (w - cells(v))
            line.append(v + pad if i == 0 else pad + v)
        print("  ".join(line))


def _cases(focus):
    if focus == "리치·다마":
        return [("reach_" + key, label) for key, label in CASES.items()]
    if focus == "순위":
        return [
            (f"rank_s{s}_{r}", f"남{s}국 {r}위") for s in (3, 4) for r in (4, 3, 2, 1)
        ] + list(LEAD.values())
    return []


def _effect_row(label, d, cost):
    return (
        label,
        f"{int(d['repeated']):,}",
        _ratio(d["sample_gain"], d["sample"]),
        _ratio(d["gain"], d["actor"]),
        _per_million(d["gain"], cost) if d["actor"] else "-",
        _ratio(d["adopt"], d["gain"] - d["unknown"]),
        f"{int(d['unknown']):,}",
        _ratio(d["worse"], d["both"]),
    )


def report(rows, counts, names, recorded, total, focus):
    """Use actual executed roots for cost shares. Never infer Actor changes from samples."""
    from experiments.mahjong_wu_prism import slot

    focus = {"리치": "리치·다마", "전체": "kinds"}.get(focus, focus)
    matches = sum(r.get("matches", 0) for r in rows)
    executed = sum(counts["branch_kind." + k] for k in names)
    if not matches or not names:
        print("집계 가능한 일반 PRISM 지점 없음")
        return
    if any(r.get("metrics_incomplete") for r in rows):
        print("불완전한 기록이 있어 효과 집계 생략")
        return
    version = rows[0].get("prism_effect_version")
    groups = defaultdict(set)
    for k in names:
        if focus in ("slots", "kinds", slot(k), k):
            groups[slot(k) if focus == "slots" else k].add(k)
    if not groups:
        labels = ", ".join(sorted({slot(k) for k in names}))
        raise SystemExit(f"이 구간에 {focus} 기록 없음  조회 가능 슬롯  {labels}")
    session = rows[0].get("learner_session") or {}
    print(
        f"일반 {matches:,}반장  실행 {executed:,}지점  반장당 {executed / matches:.2f}지점  "
        f"분기 {total:,}스텝  순위 v{session.get('rank_prism_version', '-')}"
    )
    effects = defaultdict(Counter)
    for key, v in counts.items():
        if key.startswith("effect."):
            name, event = key.removeprefix("effect.").rsplit(".", 1)
            effects[name][event] += v

    def cost_order(label):
        return -sum(counts[f"prism_kind.{k}.steps"] for k in groups[label]), label

    usage, gains = [], []
    commitment = Counter()
    for label in sorted(groups, key=cost_order):
        kinds = groups[label]

        def sum_field(prefix, field="", kinds=kinds):
            return sum(counts[prefix + k + field] for k in kinds)

        n = sum_field("branch_kind.")
        chosen = sum_field("prism_selected.")
        steps = sum_field("prism_kind.", ".steps")
        repeated = sum_field("prism_kind.", ".repeated")
        stable = sum_field("prism_kind.", ".consistent")
        full = kinds <= recorded
        cost = steps if full else None
        legacy = _ratio(
            sum_field("review.", ".switched_to_winner"), sum_field("review.", ".misses")
        )
        usage.append(
            (
                label,
                f"{chosen:,}" if version == VERSION and chosen >= n else "-",
                f"{n:,}",
                f"{n / matches:.2f}",
                _pct(n, executed),
                _pct(steps, total) if full else "-",
                _pct(stable, repeated) if full else "-",
                _per_million(stable, cost) if repeated == n else "-",
                legacy,
            )
        )
        d = Counter()
        for k in kinds:
            d.update(effects[k])
        if focus == "리치·다마":
            commitment.update(d)
        if d["repeated"]:
            gains.append(_effect_row(label, d, cost if d["repeated"] == n else None))
    _table(
        (
            "유형",
            "선정",
            "실행",
            "/반장",
            "지점%",
            "비용%",
            "일관%",
            "일관/백만",
            "첫쌍교정/오류",
        ),
        usage,
    )
    print(
        "선정은 유지율·예산 적용 전, 비용은 전체 분기 스텝 비중. 일관은 같은 대안이 첫 수보다 모든 패산에서 우세한 지점."
    )
    print(
        "백만은 해당 유형 분기 100만 스텝당 지점 수. 첫쌍교정은 개별 행동 확률 1위가 첫 두 수 중 열세였다가 우세한 수로 바뀐 건수."
    )
    if version != VERSION:
        print("전체 행동 채택 기록 없음. 새 코드로 재개한 뒤 일반 갱신부터 측정 가능.")
        return
    if not gains:
        print("반복 비교한 학습 지점 없음")
        return
    print(
        "Actor 1위 기준  "
        + (
            "리치·보류를 먼저 결정한 뒤 타패"
            if rows[0].get("prism_effect_declare_first")
            else "개별 행동 확률"
        )
    )
    cases_shown = False
    cases = _cases(focus)
    if any(effects[key]["repeated"] for key, _ in cases):
        for key, label in cases:
            gains.append(_effect_row(label, effects[key], None))
        cases_shown = True
    _table(
        (
            "유형",
            "반복",
            "실제대안/검증",
            "Actor대안/검증",
            "대안/백만",
            "채택/판정",
            "미판정",
            "악화/전후",
        ),
        gains,
    )
    print(
        f"대안은 모든 패산에서 각각 실제 행동 또는 갱신 전 Actor 1위보다 우세하고 평균 순위 보상이 {MARGIN:,}점 이상 높은 수. 지점당 1건."
    )
    print(
        "대안/백만은 Actor 기준. 채택은 갱신 직후 1위가 해당 대안으로 바뀐 경우. 대안이 있어도 새 1위가 미실행이면 미판정."
    )
    print(
        "악화는 모든 비교 가능 지점에서 반대로 나빠진 1위 변경. 첫 국 정산·GRP 기준이며 실제 종국 성적이나 인과 효과는 별도 검증 필요."
    )
    if cases_shown:
        print("하단은 조건별 재집계. 조건은 중복 가능하며 비용은 유형별로만 기록.")
        if focus == "순위":
            print(
                "남4 선두 저점 론·회피는 첫 두 수 중 자 한 명에게 3,900점 이하 방총해도 선두인 수와 즉시 론 회피 수를 함께 비교한 지점. 우라·속행·고의성 미판정."
            )
    if commitment:
        print(
            "갱신 전 1위에서 전환  채택/판정  같은 패 선언 여부와 다른 타패 양쪽에 대안이 있을 수 있음"
        )
        for key, label in (
            ("reach_same", "리치→보류"),
            ("reach_other", "리치→다른 타패"),
            ("hold_same", "보류→리치"),
            ("hold_other", "보류→다른 타패"),
        ):
            unknown = commitment[key + "_unknown"]
            print(
                label,
                _ratio(commitment[key + "_adopt"], commitment[key] - unknown),
                f"미판정 {int(unknown):,}건",
            )
