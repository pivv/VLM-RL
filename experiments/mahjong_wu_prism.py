"""Resume-time WU PRISM sampling settings and per-kind accounting."""

import os
from collections import Counter
from datetime import UTC, datetime
from itertools import groupby
from random import Random

from experiments import mahjong_wu_push_fold as response
from experiments import mahjong_wu_scale as scale

HAND_CHANGE = ("change_", "tactics_wide", "tactics_narrow")
EXTRA_GAP = "vrpo_policy_gap_extra"
Q2_KEEP = {"defense_sacrifice": 0.5, "hand_change": 0.5, "wait_switch": 1.0}
RARE_VERSION = 2
RARE_ORDER = "역만 방총·더블론 → 구종구패 10종 이상 → 책임지불 위험 → 구종구패 9종 → 희귀역 → 기타"
RARE_YAKU_LABELS = {
    "sanshoku_doukou": "삼색동각",
    "sankantsu": "산깡쯔",
    "shousangen": "소삼원",
    "honroutou": "혼노두",
    "ryanpeikou": "량페코",
    "junchan": "준짱",
    "double_riichi": "더블리치",
    "rinshan": "영상개화",
    "last_tile": "해저·하저",
    "yakuman_win": "역만 화료",
}


def pao_rate(value=None):
    if value is None:
        value = os.getenv("WU_PAO_PRISM_RATE", "1")
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("--pao-prism-rate must be in [0, 1]")
    return round(value * (1 << 24)) / (1 << 24)


def response_weight(value=None):
    """Relative to the existing private prediction tasks, never the PPO reward."""
    if value is None:
        value = os.getenv("WU_PRISM_RESPONSE_WEIGHT", "0.10")
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("--prism-response-weight must be in [0, 1]")
    return value


def parse_keep(value):
    """A supplied list replaces all overrides. Unlisted categories retain 100%."""
    if value in ("", "default"):
        return {}
    from experiments.mahjong_wu_special import NAMES
    from vlm_rl.envs.mahjong.vrpo import REASONS

    valid = {
        "hand_change",
        EXTRA_GAP,
        "riichi",
        "defense",
        "tenpai",
        "pressure",
        "discard",
        "belief",
        "chi",
        "pon",
        "daiminkan",
        "ron",
        "yao9",
        "ankan",
        "riichi_ankan",
        "chakan",
        "tsumo",
    }
    valid.update(k for k in NAMES if not k.startswith("control_"))
    valid.update("vrpo_" + k for k in REASONS)
    rates = {}
    for item in value.split(","):
        name, _, s = item.strip().partition("=")
        if name not in valid or name in rates:
            raise ValueError(f"unknown or duplicate PRISM category {name!r}")
        rate = float(s)
        if not 0 <= rate <= 1:
            raise ValueError("PRISM retention must be in [0, 1]")
        rates[name] = rate
    return rates


def describe(rates):
    return ",".join(f"{k}={v}" for k, v in sorted(rates.items())) or "default"


def settings(args, previous, *, vrpo=False):
    preset = getattr(args, "prism_preset", None)
    if preset and not vrpo:
        raise ValueError("--prism-preset requires a VRPO critic")
    ftt = getattr(args, "ftt_model", False)
    # Upgrade the original FTT defaults once. Keep custom experiments and
    # subsequent changes across restarts, even if the resulting rates happen
    # to match the old defaults again.
    if (
        not preset
        and vrpo
        and ftt
        and "prism_layout" not in previous
        and (not previous or previous.get("prism_keep") == {"wait_switch": 0.5})
        and previous.get("prediction_prism_rate", 0.5) == 0.5
    ):
        preset = "q2"
    layout = preset or previous.get("prism_layout", "classic")
    defaults = {"wait_switch": 0.5} if ftt else {}
    default_rate = 0.5
    if preset == "q2":
        defaults, default_rate = Q2_KEEP, 0.25
    elif not preset and previous:
        defaults = previous.get("prism_keep", {})
        default_rate = previous.get("prediction_prism_rate", 0.5)
    value = getattr(args, "prism_keep", None)
    if value is None:
        value = os.getenv("WU_PRISM_KEEP", describe(defaults))
    rate = getattr(args, "prediction_prism_rate", None)
    if rate is None:
        rate = float(os.getenv("WU_PREDICTION_PRISM_RATE", default_rate))
        if os.getenv("WU_PREDICTION_PRISM") == "0":
            rate = 0.0
    if not 0 <= rate <= 1:
        raise ValueError("PRISM prediction sampling rate must be in [0, 1]")
    result = {"prism_keep": parse_keep(value), "prediction_prism_rate": rate}
    pao = getattr(args, "pao_prism_rate", None)
    if pao is None:
        pao = previous.get("pao_prism_rate")
        # Migrate the original 50% default once, preserving explicit tuning
        # on subsequent launches (including an explicit return to 50%).
        if pao == 0.5 and "rare_prism_version" not in previous:
            pao = None
    result["rare_prism_version"] = RARE_VERSION
    result["pao_prism_rate"] = pao_rate(pao)
    if vrpo:
        result["prism_layout"] = layout
    return result


def limit_base(base, seed):
    """Keep both reservoir strata eligible, including the reserved belief root."""
    ordinary = [i for i, r in enumerate(base) if not r.kind.startswith("final_")]
    if len(ordinary) > 1:
        chosen = Random(f"wu-base:{seed}").choice(ordinary)
        base[:] = [
            r for i, r in enumerate(base) if i == chosen or r.kind.startswith("final_")
        ]


def retain(groups, rates, counts):
    """Filter whole normal-game roots without consuming any of the policy RNG."""

    def keep(root):
        if root.kind.startswith("final_"):
            return True
        # Preserve the control/error sampling ratio within each category.
        name = root.kind.replace("control_", "prediction_", 1)
        if name == response.KIND:
            name = "defense_sacrifice"  # same slot and resume-time retention
        group = "hand_change" if name.startswith(HAND_CHANGE) else name
        p = rates.get(name, rates.get(group, 1))
        if p >= 1 or (
            p and Random(f"wu-keep:{root.seed}:{name}:{root.nonce}").random() < p
        ):
            return True
        counts["prism_filtered." + root.kind] += 1
        return False

    return tuple([r for r in group if keep(r)] for group in groups)


def profile(row):
    session = row.get("learner_session") or {}
    standings = session.get("rank_prism_version", int(bool(session.get("rank_prism"))))
    # Older rank PRISM sessions required VRPO. Do not infer the layout
    # from the presence of executed Q roots, which can vary by update.
    layout = session.get("prism_layout", "classic" if standings else None)
    return (
        session.get("prism_actions", "?"),
        session.get("prediction_prism_rate"),
        describe(session.get("prism_keep", {})),
        standings,
        layout,
        bool(row.get("defense.response.matches")),
        row.get("prism_response_weight", session.get("prism_response_weight", 0)),
        tuple(session.get("rank_utility") or ()),
        session.get("pao_prism_rate"),
        "riichi.ankan.matches" in row,
        session.get("rare_prism_version"),
    )


def allocation(layout):
    if layout == "q2":
        return "기본 1 · Q 2(순환 1 + 격차 1)"
    if layout == "classic":
        return "기본 2 · Q 1(순환)"
    return "슬롯 배분 기록 없음"


def summary(key):
    (
        actions,
        rate,
        overrides,
        standings,
        layout,
        push_fold,
        weight,
        utility,
        pao,
        ankan,
        rare_version,
    ) = key
    extra = "공수판단 v1  " if push_fold else ""
    flag = "기록 없음" if rate is None else f"{rate:.1%}"
    return (
        f"{allocation(layout)}  후보 {actions}  순위 v{standings}  "
        f"{extra}오판 슬롯 {flag}  유지율 {overrides}  나 vs 상대 보조 ×{weight:g}"
        + (f"  희귀 v{rare_version}" if rare_version else "")
        + (f"  책임지불 추첨 {pao:.1%}" if pao is not None else "")
        + ("  리치 후 안깡 최대 1지점" if ankan else "")
        + (f"  1~4위 보상 {scale.rank_points(utility)}천점" if utility else "")
    )


def history(rows):
    """Contiguous settings in the committed normal-game stream, across restarts."""
    from experiments.mahjong_wu_review import prism_metrics

    normal = [r for r in rows if r["start"] == "normal"]
    if not normal:
        print("저장된 일반 대국 없음")
        return
    print("일반 PRISM 변경 이력  확정 갱신 기준 · 연습 제외 · 슬롯은 반장당 상한")
    cumulative = 0
    for key, group in groupby(normal, profile):
        period = list(group)
        first, last = period[0], period[-1]
        when = first.get("start_unix")
        stamp = (
            datetime.fromtimestamp(when, UTC).strftime("%Y-%m-%d %H:%M:%S UTC  ")
            if when is not None
            else ""
        )
        if any(r.get("matches") is None for r in period):
            cumulative = None
        span = "누적 반장 기록 불완전"
        if cumulative is not None:
            begin = cumulative + 1
            cumulative += sum(r["matches"] for r in period)
            span = f"일반 {begin:,}~{cumulative:,}반장"
        print(
            f"{stamp}저장 {first['iteration']}~{last['iteration']}회  {span}  일반 갱신 {len(period):,}회"
        )
        print(
            "  " + (summary(key) if first.get("learner_session") else "설정 기록 없음")
        )
        p = prism_metrics(period)
        if p["matches"] and not any(r.get("metrics_incomplete") for r in period):
            totals = Counter()
            for r in period:
                for name, n in r.items():
                    if name.startswith("branch_kind."):
                        totals[slot(name.split(".", 1)[1])] += n
            actual = []
            if totals:
                actual.append(
                    f"실행/반장  기본 {totals['기본'] / p['matches']:.2f}  Q {totals['Q대조'] / p['matches']:.2f}"
                )
            if all("branch_steps" in r and "env_steps" in r for r in period):
                actual.append(f"분기 스텝 {p['prism_step_share']:.1%}")
            if all(
                "ppo_steps" in r and "ppo_prism_pairs" in r and "prism_rollin_rows" in r
                for r in period
            ):
                actual.append(f"PPO 비교·롤인 {p['prism_training_share']:.1%}")
            if actual:
                print("  " + "  ".join(actual))


def slot(kind):
    from experiments.mahjong_wu_standings import KINDS

    if kind in KINDS:
        return "순위"
    if kind == "riichi_ankan":
        return "리치 후 안깡"
    for prefix, label in (
        ("defense_mix_", "수비혼합"),
        ("defense_sacrifice", "공격포기"),
        (response.KIND, "공수판단"),
        ("defense_", "위협"),
        (HAND_CHANGE, "손패변화·대기폭"),
        ("tactics_", "리치·다마"),
        ("rare_", "희귀"),
        ("vrpo_", "Q대조"),
        (("prediction_", "control_"), "예측오판·대조"),
        ("wait_switch", "대기교체"),
        ("final_", "종국화료"),
    ):
        if kind.startswith(prefix):
            return label
    return "기본"


def show_slots(c, names, matches):
    groups = Counter()
    for kind in sorted(names):
        groups[slot(kind)] += c["branch_kind." + kind]
    if matches:
        items = [f"{label} {n / matches:.2f}" for label, n in groups.items()]
        for i in range(0, len(items), 6):
            print("슬롯별 실행 지점/반장  " + "  ".join(items[i : i + 6]))


def show_exposure(counts, *, compact=False):
    """Immediate legal ron, separate from the GRP return of simulated actions."""
    groups = {name: Counter() for name in ("전체", "기본", "Q대조")}
    for key, n in counts.items():
        if key.startswith("defense.exposure."):
            _, _, kind, result = key.split(".")
            groups["전체"][result] += n
            label = slot(kind)
            if label in groups:
                groups[label][result] += n
    if not groups["전체"]:
        return
    print(
        "즉시 론 노출  론패·회피패 공존, 리치 선언 제외"
        if compact
        else "즉시 론 가능  론패와 회피패가 모두 있는 일반 타패 비교 · 리치 선언 제외 · 양쪽 판정 가능 지점"
    )
    for label, d in groups.items():
        n = sum(d.values()) - d["unknown"]
        if n:
            q = d["q_only"] + d["both"]
            actor = d["actor_only"] + d["both"]
            if compact:
                print(f"  {label} {n:,}지점  Q {q / n:.2%}  Actor {actor / n:.2%}")
                continue
            print(
                f"  {label} {n:,}지점  Q 1위 {q:,} ({q / n:.2%})  Actor 1위 {actor:,} ({actor / n:.2%})  "
                f"Q만 {d['q_only']:,}  Actor만 {d['actor_only']:,}  양쪽 {d['both']:,}  미판정 제외 {d['unknown']:,}"
            )


def _show_rare_frequency(rows, c):
    """Compare pre-selection opportunities with the single rare slot."""
    from experiments.mahjong_wu_display import print_table

    matches = c["rare.matches"]
    kinds = [k.removeprefix("rare.hands.") for k in c if k.startswith("rare.hands.")]
    v2 = (rows[0].get("learner_session") or {}).get(
        "rare_prism_version"
    ) == 2 or "rare.yakuman_ron_hands" in c
    if v2:
        kinds = set(kinds).union(
            RARE_YAKU_LABELS, ("yao9", "yao9_10plus", "yakuman_deal_in")
        )
    if not matches or not kinds:
        return
    labels = {
        **RARE_YAKU_LABELS,
        "combo": "복합역",
        "dora": "도라 3개 이상",
        "yao9": "구종구패 9종" if v2 else "구종구패",
        "yao9_10plus": "구종구패 10종 이상",
        "yakuman_deal_in": "역만 방총",
        "honitsu": "혼일색",
        "chinitsu": "청일색",
        "yakuman": "역만 접근",
        "pao": "책임지불 위험",
        "double_ron": "더블론 화료",
        "double_deal_in": "더블론 방총",
        "terminal_flat_ron": "종국 순위 유지 론",
        "flat_ron": "보상 변화 작은 론",
        "sparse_kokushi": "국사무쌍 표본 부족",
    }
    rounds = 0
    if all(r.get("rounds") and r.get("matches") == r.get("rare.matches") for r in rows):
        rounds = sum(r["rounds"] for r in rows)
    table = {}
    for kind in sorted(kinds, key=lambda k: (-c["rare.hands." + k], k)):
        hands = c["rare.hands." + kind]
        executed = c["branch_kind.rare_" + kind]
        key = f"rare.{kind}_matches"
        measured = all(key in r or not r.get("rare.hands." + kind) for r in rows)
        table[labels.get(kind, kind)] = {
            "후보 건수": f"{c['rare.candidates.' + kind]:,}",
            "후보 국": f"{hands:,}",
            "국 비율": f"{hands / rounds:.3%}" if rounds else "-",
            "반장 비율": f"{c[key] / matches:.2%}" if measured else "-",
            "실행": f"{executed:,}",
            "실행/8192반장": f"{8192 * executed / matches:,.1f}",
        }
    print(f"희귀 국면 빈도  {matches:,}반장" + (f"  {rounds:,}국" if rounds else ""))
    if v2:
        print(f"희귀 v{RARE_VERSION}  {RARE_ORDER}")
        print(
            f"실제 역만 방총 {c['rare.yakuman_ron_hands']:,}국 (카조에 포함)  "
            f"비교 후보 {c['rare.hands.yakuman_deal_in']:,}국  "
            f"희귀 슬롯 실행 {c['branch_kind.rare_yakuman_deal_in']:,}지점"
        )
    print_table("희귀 유형", table)
    if "rare.wins.total" in c:
        print(
            f"본 대국 네 좌석 실제 화료 {c['rare.wins.total']:,}건 중 역별 건수  복합역 중복 포함"
        )
        tags = {k: label for k, label in RARE_YAKU_LABELS.items() if k != "last_tile"}
        tags.update(
            haitei="해저", houtei="하저", chankan="창깡", tenhou="천화", chihou="지화"
        )
        print(
            "  ".join(f"{label} {c['rare.wins.' + k]:,}" for k, label in tags.items())
        )
        print(
            "역만 화료는 천화·지화·카조에 포함. 영상개화 후보는 깡 후 화료 가능한 미확인 패가 있는 선택."
        )
    overlap = [r for r in rows if "rare.pao_with_yao9" in r]
    if overlap:
        total = sum(r["rare.matches"] for r in overlap)
        print(
            f"구종구패·책임지불 위험 동시 후보 {c['rare.pao_with_yao9']:,}/{total:,}반장 (중복 제거 전)"
        )
    print(
        "후보 국·반장 비율은 추첨 전 같은 유형을 한 번만 집계. 실행은 희귀 슬롯만 집계."
    )


def _show_rare_decisions(rows, c, total, roots, pao, compact):
    """Count each eligible match once, even with several decisions or seats."""

    def cost(kind):
        key = f"prism_kind.{kind}.steps"
        if not total or any(
            r.get("branch_kind." + kind) and key not in r for r in rows
        ):
            return "-"
        return f"{c[key] / total:.2%}"

    def frequency(n, matches):
        if compact:
            return f"{n:,}반장({n / matches:.2%})"
        return f"{n:,}/{matches:,}반장 ({n / matches:.2%})"

    if pao and (matches := c["rare.matches"]):
        executed = c["branch_kind.rare_pao"]
        eligible = c["rare.pao_eligible"]
        measured = all("rare.pao_matches" in r for r in rows)
        if compact:
            raw = f"후보 {c['rare.pao_matches'] / matches:.2%}  " if measured else ""
            print(
                f"책임지불 위험  {raw}대상 {frequency(eligible, matches)}  "
                f"실행 {executed:,}  비용 {cost('rare_pao')}"
            )
        else:
            fraction = f"{executed / roots:.2%}" if roots else "-"
            print(
                f"책임지불 위험  후보 {c['rare.candidates.pao']:,}타  "
                f"추첨 대상 {eligible:,}/{matches:,}반장  "
                f"선정 {c['rare.group.liability']:,}  실행 {executed:,}지점 (전체 {fraction})"
            )
            raw = frequency(c["rare.pao_matches"], matches) if measured else "미기록"
            print(
                f"  후보 발생 {raw}  추첨 대상 {eligible / matches:.2%}  "
                f"실행 {executed / matches:.2%}  분기 비용 {cost('rare_pao')}  실제 지불 건수와 구분"
            )
    if matches := c["riichi.ankan.matches"]:
        executed = c["branch_kind.riichi_ankan"]
        print(
            f"리치 후 안깡  기회 {c['riichi.ankan.offers']:,}회  "
            f"대상 {frequency(c['riichi.ankan.eligible'], matches)}  "
            f"실행 {executed:,}  비용 {cost('riichi_ankan')}"
        )
        if not compact:
            print(
                f"  본 대국 안깡 {c['riichi.ankan.taken']:,}회  기존 슬롯 중복 {c['riichi.ankan.collision']:,}  "
                f"추가 선정 {c['prism_selected.riichi_ankan']:,}  실행 {executed / matches:.2%}"
            )
            if executed:
                print(
                    f"  추가 분기 첫 국 정산  안깡 우세 {c['riichi.ankan.better.kan']:,}  "
                    f"패스 우세 {c['riichi.ankan.better.pass']:,}  동률 {c['riichi.ankan.better.tie']:,}  "
                    f"안깡−패스 평균 {c['riichi.ankan.gap'] / executed:+,.1f}점"
                )
    elif pao and c["rare.matches"]:
        print("리치 후 안깡  전용 분기 미기록 · 새 수집기로 일반 갱신 저장 후 표시")


def show(rows, last, *, effect=None, compact=False):
    """Compare only consecutive updates with the same sampling and rewards."""
    normal = [r for r in rows if r["start"] == "normal"]
    if not normal:
        print("저장된 일반 대국 없음")
        return
    chosen = profile(normal[-1])
    selected = []
    for row in reversed(normal[-last:]):
        if profile(row) != chosen or (
            effect is not None
            and any(
                row.get(k) != normal[-1].get(k)
                for k in ("prism_effect_version", "prism_effect_declare_first")
            )
        ):
            break
        selected.append(row)
    (
        actions,
        rate,
        _overrides,
        standings,
        _layout,
        push_fold,
        _weight,
        _utility,
        pao,
        _ankan,
        _rare_version,
    ) = chosen
    period = f"일반 PRISM  {selected[-1]['iteration']}~{selected[0]['iteration']}회 중 {len(selected)}회"
    print(period if compact else f"{period}  {summary(chosen)}")
    if _weight and not (compact and effect == "q"):
        measured = [r for r in selected if "aux_prism_response" in r]
        n = len(measured)
        trials = sum(r.get("prism_response_trials", 0) for r in selected)
        result = (
            (
                f"결과 {sum(r['aux_prism_response'] for r in measured) / n:.6f}  "
                f"차이 {sum(r['aux_prism_response_gap'] for r in measured) / n:.6f}"
            )
            if n
            else "손실 미측정"
        )
        if compact:
            print(f"나 vs 상대 ×{_weight:g}  {trials:,}분기  {result}")
        else:
            print(f"나 vs 상대  수집 {trials:,}분기  보조 손실 갱신 평균  {result}")
    c = Counter()
    for r in selected:
        c.update(
            {
                k: v
                for k, v in r.items()
                if k.startswith(
                    (
                        "branch_kind.",
                        "prism_selected.",
                        "effect.",
                        "prism_kind.",
                        "prism_filtered.",
                        "rare.",
                        "riichi.ankan.",
                        "prediction_prism.",
                        "wait_switch.",
                        "standing.",
                        "commitment.",
                        "defense.",
                        "review.",
                    )
                )
                and isinstance(v, (int, float))
            }
        )
    names = {
        k.split(".", 1)[1]
        for k in c
        if k.startswith(("branch_kind.", "prism_filtered.", "prism_selected."))
    }
    total = sum(r.get("branch_steps", 0) for r in selected)
    roots = sum(c["branch_kind." + k] for k in names)
    if effect in (None, "brief", "compare"):
        _show_rare_decisions(selected, c, total, roots, pao, compact)
    if effect == "compare":
        _show_rare_frequency(selected, c)
    dedicated = {k for k in names if k.startswith("defense_")}
    recorded = {
        k
        for k in names
        if all(
            not r.get("branch_kind." + k) or f"prism_kind.{k}.steps" in r
            for r in selected
        )
    }
    if effect in ("공수", "공수판단"):
        if any(r.get("metrics_incomplete") for r in selected):
            print("불완전한 기록이 있어 공수판단 집계 생략")
            return
        return response.show(
            c, declare_first=selected[0].get("prism_effect_declare_first")
        )
    if (
        standings >= 6
        and c["standing.matches"]
        and effect in (None, "compare", "brief")
    ):
        from experiments.mahjong_wu_standings import show_rounds

        show_rounds(c, compact=compact)
    if effect in (None, "compare", "q"):
        show_exposure(c, compact=compact)
    if effect is not None:
        from experiments.mahjong_wu_effect import report

        return report(selected, c, names, recorded, total, effect, compact=compact)
    if roots:
        show_slots(c, names, sum(r.get("matches", 0) for r in selected))
        n = sum(c["branch_kind." + k] for k in dedicated)
        folds = c["branch_kind.defense_sacrifice"] + c["branch_kind." + response.KIND]
        fold_label = "공수판단" if push_fold else "공격 포기"
        mix = sum(
            c["branch_kind." + k] for k in dedicated if k.startswith("defense_mix_")
        )
        measured = total and recorded == names
        cost = sum(c[f"prism_kind.{k}.steps"] for k in dedicated)
        share = f"{cost / total:.1%}" if measured else "기록 없음"
        inversion = c["branch_kind.defense_ron_error"]
        mix_label = (
            f"{mix:,}"
            if mix or c["defense.mix_matches"]
            else ("꺼짐" if actions in ("pair", "wide") else "기록 없음")
        )
        print(
            f"수비 전용  실행 {n:,}/{roots:,}지점 ({n / roots:.1%})  위협 {n - folds - mix:,} (위험도 역전 {inversion:,} 포함)  {fold_label} {folds:,}  수비 혼합 {mix_label}  분기 스텝 비중 {share}"
        )
        basic = c["branch_kind.defense"]
        print(
            f"기본 수비 포함  {n + basic:,}/{roots:,}지점 ({(n + basic) / roots:.1%})  기본 수비 {basic:,}지점"
        )
        if inversion:
            print(
                "위험도 역전은 실제 론 가능한 패를 통과 패보다 낮은 위험으로 예측한 경우"
            )
        if c["defense.matches"] and "defense.covered" in c:
            covered, eligible = c["defense.covered"], c["defense.matches"]
            print(
                f"유지율·예산 적용 전 수비 선정  {covered:,}/{eligible:,}반장 ({covered / eligible:.1%})"
            )
        errors = (
            c["branch_kind.prediction_ron_low"] + c["branch_kind.prediction_ron_high"]
        )
        controls = c["branch_kind.control_ron_low"] + c["branch_kind.control_ron_high"]
        if errors or controls or c["prediction_prism.matches"]:
            print(f"별도 예측 검토 슬롯  론 오판 {errors:,}  론 대조 {controls:,}지점")
        else:
            print("별도 예측 검토 슬롯  " + ("꺼짐" if rate == 0 else "기록 없음"))
        if c["defense.mix_matches"]:
            print(
                f"수비 혼합  대상 {c['defense.mix_matches']:,}반장  선정 {c['defense.mix_nominated']:,}  실행 {mix:,}지점  {c['defense.mix_actions']:,}행동"
            )
            print(
                f"첫 두 행동의 정산 우세  진행 {c['defense.mix_advance']:,}  회피 {c['defense.mix_retreat']:,}  동률 {c['defense.mix_tie']:,}"
            )
            from experiments.mahjong_wu_special import GUARDS

            print("해당 국면이 있던 반장 / 실제 실행 지점 (여러 조건에 중복 집계)")
            for start in range(0, len(GUARDS), 4):
                print(
                    "  ".join(
                        f"{key} {c['defense.offered.' + key]:,}/{c['defense.executed.' + key]:,}"
                        for key in GUARDS[start : start + 4]
                    )
                )
        if c["defense.cuts"]:
            print(
                f"타패 비교 {c['defense.cuts']:,}지점  Q 상위 3개 사용 {c['defense.q_ranked']:,}  무작위 추가 {c['defense.random_added']:,}  6행동 {c['defense.sixth']:,}회"
            )
            if actions == "seven":
                print(
                    f"타패 비교  기존 대안과 추가 규칙 2개 확보 {c['defense.rule2']:,}/{c['defense.cuts']:,}  "
                    f"7행동 {c['defense.seventh']:,}회"
                )
        if c["defense.q_eligible"]:
            print(
                f"론·회피 모두 가능한 지점 {c['defense.q_eligible']:,}  내 Q 1위 론 가능 {c['defense.q_hit']:,}/{c['defense.q_known']:,}  Actor 1위와 일치 {c['defense.q_agree']:,}"
            )
            print(
                f"내 Q 상위 3개 중 즉시 론 회피 가능 {c['defense.q3_exit']:,}/{c['defense.q3_known']:,}지점"
            )
            print(
                f"두 1위가 다르고 둘 다 실행  Q 우세 {c['defense.q_win']:,}  Actor 우세 {c['defense.q_loss']:,}  동률 {c['defense.q_tie']:,}"
            )
            print(
                "후보 추첨 지점 / 중복 제외 추가 행동  "
                + "  ".join(
                    f"{key} {c['defense.mode.' + key]:,}/{c['defense.extra.' + key]:,}"
                    for key in ("hand", "safe1", "safe2")
                )
            )
    if c["prediction_prism.matches"]:
        print(
            "오판·대조  대상 {:,}반장  추첨 {:,}  후보 {:,}  중복 {:,}  실행 오판 {:,}  대조 {:,}".format(
                *[
                    c["prediction_prism." + k]
                    for k in (
                        "matches",
                        "admitted",
                        "nominated",
                        "collision",
                        "prediction.roots",
                        "control.roots",
                    )
                ]
            )
        )
    if standings >= 2:
        print(
            f"순위 PRISM v{standings}  반장당 최대 1지점  우선 추첨 4위 40%  3위 40%  2위 10%  1위 10%"
        )
    if c["commitment.all.offered"]:
        from experiments.mahjong_wu_standings import show_commitments

        show_commitments(c)
    if c["standing.matches"]:
        from experiments.mahjong_wu_standings import show as show_standings

        show_standings(c, total)
    elif standings:
        print(
            "순위 PRISM  요청됨 · 적용 기록 없음 (일반 수비 활성화 및 수집 설정 확인)"
        )
    if c["wait_switch.matches"]:
        print(
            f"대기 교체  후보 {c['wait_switch.turns']:,}타  가능 {c['wait_switch.available']:,}/{c['wait_switch.matches']:,}반장  "
            f"선정 {c['wait_switch.nominated']:,}건 중 잔여 장수 동일 {c['wait_switch.equal_copies']:,}건  "
            f"최고 론 타점도 동일 {c['wait_switch.equal_both']:,}건  실행 {c['branch_kind.wait_switch']:,}건"
        )
    if roots and not measured:
        print(
            "유형별 분기 기록이 없는 갱신이 있어 비용·우열 지표를 계산할 수 없는 칸은 -로 표시"
        )
    print(
        "유형                       지점    제외   분기스텝   비용%   차이%   우세%   일관%   역전%   교정/오류"
    )

    def pct(a, b):
        return f"{100 * a / b:6.1f}" if b else "     -"

    for name in sorted(
        names, key=lambda k: (-c[f"prism_kind.{k}.steps"], -c[f"branch_kind.{k}"], k)
    ):
        prefix = f"prism_kind.{name}."
        n = c["branch_kind." + name]
        measured = n if name in recorded else 0
        steps = c[prefix + "steps"]
        repeated = c[prefix + "repeated"]
        cost = f"{steps:,}" if measured else "-"
        miss = int(c[f"review.{name}.misses"])
        switched = int(c[f"review.{name}.switched_to_winner"])
        corrected = f"{switched}/{miss}" if miss else "-"
        print(
            f"{name:<24} {n:6,} {c['prism_filtered.' + name]:6,} {cost:>10} {pct(steps, total if measured else 0)} "
            f"{pct(c[prefix + 'changed'], measured)} {pct(c[prefix + 'alt_better'], measured)} "
            f"{pct(c[prefix + 'consistent'], repeated)} {pct(c[prefix + 'reversed'], repeated)}  {corrected:>10}"
        )
    print(
        "비용은 분기 스텝 비중. 지점별로 대안 중 하나라도 평균 정산 차이·우세, 반복 전부 우세·부호 역전이면 각각 집계."
    )
    print(
        "교정은 사후 평가 표본의 첫 비교에서 우세한 수로 바뀐 횟수. 실제 실력 향상은 별도 아레나에서 확인."
    )
