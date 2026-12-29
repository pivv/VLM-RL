"""Resume-time WU PRISM sampling settings and per-kind accounting."""

import os
from collections import Counter
from random import Random


def parse_keep(value):
    """A supplied list replaces all overrides. Unlisted categories retain 100%."""
    if value in ("", "default"):
        return {}
    from experiments.mahjong_wu_special import NAMES
    from vlm_rl.envs.mahjong.vrpo import REASONS

    valid = {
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


def settings(args, previous):
    value = getattr(args, "prism_keep", None)
    if value is None:
        defaults = (
            {"wait_switch": 0.5}
            if not previous and getattr(args, "ftt_model", False)
            else {}
        )
        value = os.getenv(
            "WU_PRISM_KEEP", describe(previous.get("prism_keep", defaults))
        )
    rate = getattr(args, "prediction_prism_rate", None)
    if rate is None:
        rate = float(
            os.getenv(
                "WU_PREDICTION_PRISM_RATE", previous.get("prediction_prism_rate", 0.5)
            )
        )
        if os.getenv("WU_PREDICTION_PRISM") == "0":
            rate = 0.0
    if not 0 <= rate <= 1:
        raise ValueError("PRISM prediction sampling rate must be in [0, 1]")
    return {"prism_keep": parse_keep(value), "prediction_prism_rate": rate}


def retain(groups, rates, counts):
    """Filter whole normal-game roots without consuming any of the policy RNG."""

    def keep(root):
        if root.kind.startswith("final_"):
            return True
        # Preserve the control/error sampling ratio within each category.
        name = root.kind.replace("control_", "prediction_", 1)
        p = rates.get(name, 1)
        if p >= 1 or (
            p and Random(f"wu-keep:{root.seed}:{name}:{root.nonce}").random() < p
        ):
            return True
        counts["prism_filtered." + root.kind] += 1
        return False

    return tuple([r for r in group if keep(r)] for group in groups)


def profile(row):
    session = row.get("learner_session") or {}
    return (
        session.get("prism_actions", "?"),
        session.get("prediction_prism_rate"),
        describe(session.get("prism_keep", {})),
        session.get("rank_prism_version", int(bool(session.get("rank_prism")))),
    )


def slot(kind):
    from experiments.mahjong_wu_standings import KINDS

    if kind in KINDS:
        return "순위"
    for prefix, label in (
        ("defense_mix_", "수비혼합"),
        ("defense_sacrifice", "공격포기"),
        ("defense_", "위협"),
        (("tactics_wide", "tactics_narrow", "change_"), "손패변화·대기폭"),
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


def show(rows, last, *, effect=None):
    """Never combine different retention settings in a single comparison."""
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
    actions, rate, overrides, standings = chosen
    flag = "기록 없음" if rate is None else f"{rate:.1%}"
    print(
        f"일반 PRISM  {selected[-1]['iteration']}~{selected[0]['iteration']}회 중 {len(selected)}회  후보 {actions}  오판 슬롯 {flag}  유지율 {overrides}"
    )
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
    dedicated = {k for k in names if k.startswith("defense_")}
    recorded = {
        k
        for k in names
        if all(
            not r.get("branch_kind." + k) or f"prism_kind.{k}.steps" in r
            for r in selected
        )
    }
    if effect is not None:
        from experiments.mahjong_wu_effect import report

        return report(selected, c, names, recorded, total, effect)
    if roots:
        show_slots(c, names, sum(r.get("matches", 0) for r in selected))
        n = sum(c["branch_kind." + k] for k in dedicated)
        folds = c["branch_kind.defense_sacrifice"]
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
            f"수비 전용  실행 {n:,}/{roots:,}지점 ({n / roots:.1%})  위협 {n - folds - mix:,} (위험도 역전 {inversion:,} 포함)  공격 포기 {folds:,}  수비 혼합 {mix_label}  분기 스텝 비중 {share}"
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
