"""Descriptive diagnostics for paired PRISM trials, independent of the PPO loss."""

from collections import Counter, defaultdict
from statistics import median

from experiments import mahjong_wu_push_fold as response
from experiments.mahjong_wu_standings import CASES, ROUNDS, cases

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
        result = [f"rank_{s.stage}_{s.rank}"]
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
    return tuple("pf_" + tag for tag in root.response_tags if tag in ("fold", "reach"))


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
    if pair.kind == response.KIND:
        response.corrections(stats, pair, gaps, sample, before, after, _beats)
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
        if key.startswith("pf_"):
            continue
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
            (f"rank_{stage}_{r}", f"{label} {r}위")
            for stage, label in ROUNDS.items()
            for r in (4, 3, 2, 1)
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


def _measured(row, kinds):
    """Pool counts, not percentages. A missing cost is different from zero work."""
    d = Counter()
    for kind in kinds:
        n = row.get(f"branch_kind.{kind}", 0)
        if not n:
            continue
        d["n"] += n
        steps = row.get(f"prism_kind.{kind}.steps")
        if steps is None:
            d["missing_steps"] += n
        else:
            d["steps"] += steps
        if row.get(f"effect.{kind}.repeated", 0) != n:
            d["partial"] += n
        for key in ("actor", "gain", "unknown", "adopt", "both", "worse"):
            d[key] += int(row.get(f"effect.{kind}.{key}", 0))
    return d


def _efficiency(d, key):
    if d["partial"] or d["missing_steps"] or not d["steps"]:
        return None
    if key == "gain":
        return 1e6 * d["gain"] / d["steps"] if d["actor"] else None
    if d["both"]:
        return 1e6 * (d["adopt"] - d["worse"]) / d["steps"]
    return None


def _paired(left, right):
    """Compare within updates so high-volume phases don't dominate the result."""

    def differences(key):
        for a, b in zip(left, right, strict=True):
            x, y = _efficiency(a, key), _efficiency(b, key)
            if x is not None and y is not None:
                yield x - y

    gain = list(differences("gain"))
    net = list(differences("net"))
    wins = sum(v > 0 for v in net)
    losses = sum(v < 0 for v in net)
    return (
        f"{median(gain):+,.1f}" if gain else "-",
        f"{median(net):+,.1f}" if net else "-",
        f"{wins}/{len(net) - wins - losses}/{losses}" if net else "-",
    )


def _oracle_check(rows, groups, *, compact=False):
    """Compare the pre-update public action with Q, separately from PPO switches."""
    table = []
    for label in ("기본", "Q대조", "예측오판", "예측적중"):
        d = Counter()
        for r in rows:
            for k in groups.get(label, ()):
                n = r.get(f"branch_kind.{k}", 0)
                if not n:
                    continue
                prefix = f"decision_q.{k}."
                d["n"] += n
                for key in (
                    "roots",
                    "disagree",
                    "measured",
                    "q_better",
                    "actor_better",
                    "tie",
                    "margin_sum",
                ):
                    d[key] += r.get(prefix + key, 0)
        if not d["roots"]:
            continue
        n = d["measured"]
        table.append(
            (
                label,
                _ratio(d["roots"], d["n"]),
                _pct(d["disagree"], d["roots"]),
                _ratio(n, d["disagree"]),
                f"{int(d['q_better']):,}/{int(d['actor_better']):,}/{int(d['tie']):,}"
                if n
                else "-",
                f"{d['margin_sum'] / n:+,.0f}" if n else "-",
            )
        )
    if compact:
        from experiments.mahjong_wu_display import print_table

        if not table:
            print("오라클 Q와 Actor 비교 기록 없음")
            return
        print("서로 다른 1위를 모두 실행한 지점  평균차는 Q−Actor 순위 보상")
        print_table(
            "슬롯",
            {
                label: {
                    "불일치%": disagree,
                    "검증/불일치": verified,
                    "Q우세/Actor우세/동률": wins,
                    "평균차(점)": margin,
                }
                for label, _, disagree, verified, wins, margin in table
            },
        )
        return
    if table:
        print(
            "갱신 전 오라클 Q와 Actor 개별 행동 1위 비교  두 수가 다르고 모두 실행된 경우"
        )
        _table(
            (
                "슬롯",
                "기록/실행",
                "불일치%",
                "검증/불일치",
                "Q우세/Actor우세/동률",
                "평균차(점)",
            ),
            table,
        )
        print(
            "평균차는 Q 선택−Actor 선택의 평균 순위 보상 차이. 여기서는 차이의 부호만 비교하며 1,000점 기준을 적용하지 않음."
        )
    print(
        "패산을 바꿔도 상대 손패는 고정. Q 우세나 같은 국면의 선택 개선만으로 공개 정보에서 학습 가능한 비율을 알 수 없음."
    )


def _compare(rows, names, total, *, focus="compare", compact=False):
    from experiments.mahjong_wu_prism import slot
    from experiments.mahjong_wu_review import prism_metrics

    if not (compact and focus == "q") and all(
        "env_steps" in r and "branch_steps" in r for r in rows
    ):
        p = prism_metrics(rows)
        text = f"수집 스텝  본 대국 {p['env_steps']:,}  분기 {total:,} ({p['prism_step_share']:.1%})"
        if p["env_steps"] and not compact:
            text += f"  본 대국 100스텝당 분기 {100 * total / p['env_steps']:.1f}스텝"
        if p["ppo_steps"] and all(
            "ppo_steps" in r and "ppo_prism_pairs" in r and "prism_rollin_rows" in r
            for r in rows
        ):
            text += f"  PPO 비교·롤인 {p['prism_training_share']:.1%}"
        print(text)
    if rows[0].get("prism_effect_version") != VERSION:
        print(
            "전체 후보의 갱신 전후 기록 없음. --effect 옵션으로 실행량과 일관성을 확인하세요."
        )
        return
    groups = defaultdict(set)
    for kind in names:
        if kind.startswith("prediction_"):
            label = "예측오판"
        elif kind.startswith("control_"):
            label = "예측적중"
        else:
            label = slot(kind)
        groups[label].add(kind)
    if focus == "q":
        return _oracle_check(rows, groups, compact=compact)
    data = {k: [_measured(r, kinds) for r in rows] for k, kinds in groups.items()}
    totals = {}
    for label, sample in data.items():
        combined = Counter()
        for d in sample:
            combined.update(d)
        if combined["n"]:
            totals[label] = combined

    def rate(d, key):
        value = _efficiency(d, key)
        return f"{value:,.1f}" if value is not None else "-"

    usage = []
    for label, d in sorted(totals.items(), key=lambda x: (-x[1]["steps"], x[0])):
        metrics = (
            _pct(d["both"], d["n"]),
            _pct(d["gain"], d["actor"]),
            _ratio(d["adopt"], d["gain"] - d["unknown"]),
            f"{d['worse']:,}" if d["both"] else "-",
        )
        usage.append(
            (
                label,
                f"{d['n']:,}",
                _pct(d["steps"], total) if not d["missing_steps"] else "-",
                *(metrics if not d["partial"] else ("-",) * 4),
                rate(d, "gain"),
                rate(d, "net"),
            )
        )
    if compact:
        from experiments.mahjong_wu_display import print_table

        print_table(
            "슬롯",
            {
                label: {
                    "실행": n,
                    "비용%": cost,
                    "대안%": gain,
                    "채택/판정": adopted,
                    "악화": worse,
                    "순개선/백만": net,
                }
                for label, n, cost, _, gain, adopted, worse, _, net in usage
            },
        )
        print("순개선은 분기 100만 스텝당 채택−악화. 슬롯별 인과 효과는 미측정.")
        return
    mode = (
        "리치·보류 우선"
        if rows[0].get("prism_effect_declare_first")
        else "개별 행동 확률"
    )
    print(f"Actor 1위 기준 ({mode})  예측 오판과 적중 대조군 분리")
    _table(
        (
            "슬롯",
            "실행",
            "비용%",
            "전후%",
            "대안%",
            "채택/판정",
            "악화",
            "대안/백만",
            "순개선/백만",
        ),
        usage,
    )
    print(
        f"전후%는 실행 지점 중 갱신 전후 1위를 모두 검증한 비율. 대안%는 갱신 전 1위를 검증한 지점 중 모든 패산에서 이기고 평균 순위 보상이 {MARGIN:,}점 이상 높은 대안이 있는 비율."
    )
    print(
        "채택은 그 대안으로 1위가 바뀐 건수. 새 1위를 검증하지 못하면 판정에서 제외. 악화는 반대로 바뀐 건수. 순개선은 채택−악화. 비용과 백만 단위는 분기 스텝 기준."
    )

    if focus == "brief":
        return
    pairs = []

    def compare(label, ref, left, right):
        result = _paired(left, right)
        pairs.append(
            (
                label,
                ref,
                f"{sum(d['n'] for d in left):,}",
                f"{sum(d['n'] for d in right):,}",
                *result,
            )
        )

    if "기본" in totals:
        for label in sorted(totals):
            if label != "기본":
                compare(label, "기본", data[label], data["기본"])
        for kind in sorted(groups.get("Q대조", ())):
            if any(r.get("branch_kind." + kind) for r in rows):
                compare(
                    kind, "기본", [_measured(r, [kind]) for r in rows], data["기본"]
                )
    prediction = groups.get("예측오판", set()) | groups.get("예측적중", set())
    for key in sorted({k.split("_", 1)[1] for k in prediction}):
        miss = [_measured(r, ["prediction_" + key]) for r in rows]
        hit = [_measured(r, ["control_" + key]) for r in rows]
        if any(d["n"] for d in miss + hit):
            compare(key, "동일항목적중", miss, hit)
    if pairs:
        print("같은 일반 갱신 내 차이  대상−기준  분기 100만 스텝당")
        _table(
            ("대상", "기준", "대상수", "기준수", "대안Δ", "순개선Δ", "우/동/열"), pairs
        )
        print(
            "대상수·기준수는 전체 실행 지점. Δ는 양쪽 측정이 가능한 갱신별 차이의 중앙값. 우/동/열은 순개선 효율이 높거나 같거나 낮은 갱신 수."
        )
    _oracle_check(rows, groups)
    print(
        "미측정은 - 표시. 첫 국 정산·GRP 기준. 공동 PPO 갱신이므로 슬롯별 인과 효과와 최종 순위 차이는 미측정."
    )


def report(rows, counts, names, recorded, total, focus, *, compact=False):
    """Use actual executed roots for cost shares. Never infer Actor changes from samples."""
    from experiments.mahjong_wu_prism import slot

    focus = {"리치": "리치·다마", "전체": "kinds"}.get(focus, focus)
    matches = sum(r.get("matches", 0) for r in rows)
    executed = sum(counts["branch_kind." + k] for k in names)
    if not matches or not names or (focus == "compare" and not executed):
        print("집계 가능한 일반 PRISM 지점 없음")
        return
    if any(r.get("metrics_incomplete") for r in rows):
        print("불완전한 기록이 있어 효과 집계 생략")
        return
    version = rows[0].get("prism_effect_version")
    session = rows[0].get("learner_session") or {}
    if compact:
        if focus != "q":
            print(
                f"일반 {matches:,}반장  실행 {executed:,}지점  반장당 {executed / matches:.2f}지점"
            )
    else:
        print(
            f"일반 {matches:,}반장  실행 {executed:,}지점  반장당 {executed / matches:.2f}지점  "
            f"분기 {total:,}스텝  순위 v{session.get('rank_prism_version', '-')}"
        )
    if focus in ("brief", "compare", "q"):
        return _compare(rows, names, total, focus=focus, compact=compact)
    groups = defaultdict(set)
    for k in names:
        if focus in ("slots", "kinds", slot(k), k):
            groups[slot(k) if focus == "slots" else k].add(k)
    if not groups:
        labels = ", ".join(sorted({slot(k) for k in names}))
        raise SystemExit(f"이 구간에 {focus} 기록 없음  조회 가능 슬롯  {labels}")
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
