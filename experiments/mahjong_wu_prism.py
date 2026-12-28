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
        value = os.getenv("WU_PRISM_KEEP", describe(previous.get("prism_keep", {})))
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
    )


def show(rows, last):
    """Never combine different retention settings in a single comparison."""
    normal = [r for r in rows if r["start"] == "normal"]
    if not normal:
        print("저장된 일반 대국 없음")
        return
    chosen = profile(normal[-1])
    selected = []
    for row in reversed(normal[-last:]):
        if profile(row) != chosen:
            break
        selected.append(row)
    actions, rate, overrides = chosen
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
                        "prism_kind.",
                        "prism_filtered.",
                        "prediction_prism.",
                        "review.",
                    )
                )
                and isinstance(v, (int, float))
            }
        )
    names = {
        k.split(".", 1)[1]
        for k in c
        if k.startswith(("branch_kind.", "prism_filtered."))
    }
    total = sum(r.get("branch_steps", 0) for r in selected)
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
        measured = n if prefix + "steps" in c else 0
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
