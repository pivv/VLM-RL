"""Facing riichi, compare progress, retreat and a declaration on the progress tile."""

KIND = "defense_response"
PREFIX = "defense.response."
# Bit positions match wu_special::ResponseCase. The first six also index draws.
CASES = {
    "chase": "남3·4 4위 역전선",
    "protect": "남3·4 1~3위",
    "wide": "다면·5장+",
    "thin": "단면 또는 4장 이하",
    "high": "최고 8000+",
    "low": "최고 3900 이하",
    "ready": "텐파이",
    "one": "1샨텐",
    "far": "2샨텐 이상",
    "risk": "공통 안전패 없음",
    "width": "동일 샨텐 폭 축소",
    "fold": "안전패 샨텐 후퇴",
    "reach": "같은 패 선언 가능",
    "s3": "남3국 4위",
    "s4": "남4국 4위",
    "open": "부로 텐파이",
    "no_ron": "진행 시 유효 론 없음",
    "dora": "1샨텐 도라 2+",
    "plain": "1샨텐 도라 0",
}
DRAWS = ("역전", "방어", "다면", "단면·소수", "고점", "저점", "무작위", "대체")
ERRORS = {
    "overpush": "과밀기",
    "overfold": "과수비",
    "overreach": "과선언",
    "underreach": "과보류",
}
STRATA = ("chase", "protect", "wide", "thin", "high", "low", "one", "far", "draw6")
DECISIONS = ("no_safe", "all_safe", "push", "unsafe_back", "safe_best", "fold")


def _tags(mask):
    return tuple(key for i, key in enumerate(CASES) if mask >> i & 1)


def bind(roots, fields, counts):
    reach, mask, offered, draw, *decisions = map(int, fields)
    for key, value in zip(DECISIONS, decisions, strict=True):
        counts["riichi.facing." + key] += value
    counts[PREFIX + "matches"] += 1
    if offered:
        counts[PREFIX + "offered.all"] += 1
        for tag in _tags(offered):
            counts[PREFIX + "offered." + tag] += 1
    if roots:
        (root,) = roots
        root.kind = KIND
        tags = _tags(mask)
        if (reach >= 0) != ("reach" in tags):
            raise ValueError("inconsistent response to riichi")
        if reach >= 0:
            root.actions = (*root.actions, reach)
        root.response_tags = (*tags, f"draw{draw}")


def record(counts, pair, tags):
    """First two cuts always mean progress then retreat, independent of the sample."""
    for tag in ("all", *tags):
        counts[PREFIX + "executed." + tag] += 1

    def compare(group, delta, trials):
        prefix = PREFIX + group + "."
        counts[prefix + "points"] += delta
        counts[prefix + ("win" if delta > 0 else "loss" if delta < 0 else "tie")] += 1
        if len(trials) > 1:
            counts[prefix + "repeated"] += 1
            counts[prefix + "left"] += int(min(trials) > 0)
            counts[prefix + "right"] += int(max(trials) < 0)

    retreat = next(k for k in ("fold", "width", "risk") if k in tags)
    base = "hold" if "reach" in tags else "push"
    compare(base + "_" + retreat, -pair.gap, tuple(-x for x in pair.trial_gaps))
    # The hold, when available, keeps the declaration decision out of the
    # attack versus fold comparison. Never pool width or risk with a real fold.
    for tag in STRATA:
        if tag not in tags:
            continue
        if retreat == "fold":
            compare("progress_fold." + tag, -pair.gap, ())
        if "reach" in tags:
            compare("reach_hold." + tag, pair.additional[0].gap, ())
    if "reach" in tags:
        reach = pair.additional[0]
        compare("reach_hold", reach.gap, reach.trial_gaps)
        compare(
            "reach_" + retreat,
            reach.gap - pair.gap,
            tuple(
                a - b for a, b in zip(reach.trial_gaps, pair.trial_gaps, strict=True)
            ),
        )


def corrections(stats, pair, gaps, sample, before, after, beats):
    """Credit only observed role switches. Extra Q/rule proposals are unclassified."""
    push, back = pair.played, pair.alternative
    reach = pair.additional[0].alternative if "pf_reach" in pair.effect_tags else None
    advance = (push,) if reach is None else (push, reach)
    for label, action in (("sample", sample), ("actor", before)):
        role = (
            "push"
            if action == push
            else "retreat"
            if action == back
            else "reach"
            if action == reach
            else "other"
        )
        stats[PREFIX + label + "." + role] += 1

    def assess(key, choices, targets):
        if before not in choices:
            return
        prefix = PREFIX + key + "."
        stats[prefix + "judged"] += 1
        winners = [i for i in targets if beats(gaps[i], gaps[before])]
        if winners:
            stats[prefix + "errors"] += 1
            if after in winners:
                stats[prefix + "fixed"] += 1
            elif after not in choices and after not in targets:
                stats[prefix + "unknown"] += 1

    if "pf_fold" in pair.effect_tags:
        assess("overpush", advance, (back,))
        assess("overfold", (back,), advance)
    if reach is not None:
        assess("overreach", (reach,), (push,))
        assess("underreach", (push,), (reach,))


def show(counts, *, declare_first):
    from experiments.mahjong_wu_effect import MARGIN, _table

    def get(key):
        return int(counts[PREFIX + key])

    if not get("matches"):
        print("공수판단 기록 없음  q2 일반 갱신 저장 후 조회 가능")
        return
    print(
        f"상대 리치 공수판단  일반 {get('matches'):,}반장  후보 {get('offered.all'):,}반장  "
        f"선정 {counts['prism_selected.' + KIND]:,}  실행 {get('executed.all'):,}"
    )
    print(
        "우선 추첨별 실행  "
        + "  ".join(
            f"{label} {get(f'executed.draw{i}'):,}" for i, label in enumerate(DRAWS)
        )
    )
    print("조건별 후보 반장/실행 지점  중복 포함")
    items = [
        f"{label} {get('offered.' + key):,}/{get('executed.' + key):,}"
        for key, label in CASES.items()
    ]
    for i in range(0, len(items), 3):
        print("  ".join(items[i : i + 3]))
    rows = []
    for key, label in (
        ("reach_hold", "선언−보류"),
        *(
            (a + "_" + b, x + "−" + y)
            for b, y in (("fold", "후퇴"), ("width", "폭 축소"), ("risk", "위험 축소"))
            for a, x in (("hold", "보류"), ("reach", "선언"), ("push", "진행"))
        ),
    ):
        w, l, t, n, left, right = (
            get(key + "." + k)
            for k in ("win", "loss", "tie", "repeated", "left", "right")
        )
        if w + l + t:
            delta = counts[PREFIX + key + ".points"] / (w + l + t)
            rows.append(
                (
                    label,
                    f"{w + l + t:,}",
                    f"{w:,}/{l:,}/{t:,}",
                    f"{delta:+,.0f}",
                    f"{left:,}/{right:,}/{n:,}" if n else "-",
                )
            )
    if rows:
        _table(
            (
                "비교",
                "지점",
                "앞 우세/뒤 우세/동률",
                "평균차(점)",
                "전 패산 앞/뒤/반복",
            ),
            rows,
        )
    rows = []
    for tag in STRATA:
        line = []
        for group in ("progress_fold", "reach_hold"):
            key = group + "." + tag + "."
            w, l, t = (get(key + k) for k in ("win", "loss", "tie"))
            line.append(f"{w:,}/{l:,}/{t:,}" if w + l + t else "-")
        if line != ["-", "-"]:
            rows.append((CASES.get(tag, "무작위 우선 추첨"), *line))
    if rows:
        _table(("조건(중복)", "진행·보류/샨텐 후퇴/동률", "선언/보류/동률"), rows)
    if (
        get("actor.push")
        + get("actor.retreat")
        + get("actor.reach")
        + get("actor.other")
    ):
        rule = "선언·보류 우선" if declare_first else "행동별 확률"
        for key, title in (
            ("sample", "본 대국 선택"),
            ("actor", f"갱신 전 Actor 1위({rule})"),
        ):
            print(
                f"{title}  진행·보류 {get(key + '.push'):,}  선언 {get(key + '.reach'):,}  "
                f"비교한 회피 수 {get(key + '.retreat'):,}  기타 {get(key + '.other'):,}"
            )
        rows = []
        for key, label in ERRORS.items():
            n, e, f, u = (
                get(key + "." + k) for k in ("judged", "errors", "fixed", "unknown")
            )
            rows.append(
                (
                    label,
                    f"{n:,}",
                    f"{e:,}",
                    f"{e / n:.1%}" if n else "-",
                    f"{f:,}/{e - u:,}" if e > u else "-",
                    f"{u:,}",
                )
            )
        _table(
            ("Actor 1위", "기준 선택", "열세", "열세율", "교정/판정", "미판정"), rows
        )
        print(
            f"열세는 전 패산 패배 및 평균 {MARGIN:,}점 이상 차이. 밀기·수비는 공통 안전패로 샨텐 후퇴 시만 판정."
        )
    print(
        "선언·보류는 같은 패, 진행은 선언 불가. 첫 국 정산·GRP 기준. 과밀기와 과선언은 중복 가능."
    )
