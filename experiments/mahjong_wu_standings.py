"""Paired first-settlement diagnostics for WU endgames and riichi decisions."""

from dataclasses import dataclass

# Same order as wu_special::StandingKind. These tags are never policy inputs.
KINDS = (
    "comeback_fourth",
    "escape_third",
    "challenge_first",
    "protect_first",
    "comeback_value",
    "comeback_wait",
)

# Same order as wu_special::CommitmentCase. Opponent cases overlap.
CASES = {
    "direct": "선언패 방총",
    "later": "리치 후 방총",
    "leader": "남4국 선두",
    "reach": "상대 리치",
    "open": "상대 부로",
    "open_ready": "부로 텐파이",
    "silent": "다마 텐파이",
    "won": "리치 화료",
    "held": "선언 보류",
    "ordinary": "기타 선언",
}


def cases(mask):
    for j, key in enumerate(CASES):
        if mask & (1 << j):
            yield key


def _include(root, hint, retreat, *required):
    # Keep the primary pair first for TEMPO, then required contrasts and
    # distinct legal Q proposals, up to the existing six-action limit.
    from vlm_rl.envs.mahjong.wu_contrasts import HINTS, SIX_HINTS

    if hint is None or len(hint) != SIX_HINTS:
        raise ValueError("missing WU rank PRISM action hints")
    legal = int(hint[0]) | (int(hint[1]) << 27)
    actions = list(dict.fromkeys((*root.actions, *required)))
    if retreat >= 0 and retreat not in actions:
        actions.append(retreat)
    if any(i < 0 or not (legal >> i & 1) for i in actions):
        raise ValueError("invalid WU rank PRISM action")
    if hint[HINTS + 4]:
        for i in map(int, hint[HINTS + 1 : HINTS + 4]):
            if i >= 0 and i not in actions and len(actions) < 6 and legal >> i & 1:
                actions.append(i)
    root.actions = tuple(actions)


@dataclass(frozen=True)
class Commitment:
    retreat: int
    tags: int
    paid: int

    def include(self, root, hint):
        _include(root, hint, self.retreat)

    def account(self, root, comparisons, counts):
        declared = root.kind.startswith("tactics_riichi")
        delta = comparisons[0].gap * (-1 if declared else 1)
        winner = "riichi" if delta > 0 else "dama" if delta < 0 else "tie"
        other = next(
            (c.gap for c in comparisons if c.alternative == self.retreat), None
        )
        for key in ("all", *cases(self.tags)):
            prefix = f"commitment.{key}."
            counts[prefix + winner] += 1
            if other is not None:
                counts[prefix + "other"] += 1
                counts[prefix + "better"] += int(other > max(0, comparisons[0].gap))
        for key in cases(self.paid):
            counts[f"commitment.{key}.paid"] += 1


def show_commitments(counts):
    from experiments.mahjong_wu_display import cells

    print(
        "리치 PRISM  기존 리치·다마 1슬롯  후보 반장    실행  리치우세  보류우세    동률  다른 타패 우세/검토"
    )
    for key, name in (("all", "전체"), *CASES.items()):
        prefix = f"commitment.{key}."
        riichi, dama, tie, other, better = [
            counts[prefix + k] for k in ("riichi", "dama", "tie", "other", "better")
        ]
        n = riichi + dama + tie
        if not n and not counts[prefix + "offered"]:
            continue
        paid = (
            f"  해당 상대에게 방총 {counts[prefix + 'paid']:,}건"
            if key in ("reach", "open", "open_ready", "silent")
            else ""
        )
        label = name + " " * (20 - cells(name))
        print(
            f"리치 PRISM  {label}  {counts[prefix + 'offered']:8,}  {n:8,}  "
            f"{riichi:8,}  {dama:8,}  {tie:6,}  {better:,}/{other:,}{paid}"
        )
    print(
        "리치 PRISM  원국 기준 조건 중복 포함. 우세는 동일 패산 분기 첫 국 정산 기준. 실전 방총률은 아레나에서 확인."
    )


@dataclass(frozen=True)
class Standing:
    bucket: int  # 2 * zero-based rank + (0 for South 3, 1 for South 4)
    actor: int
    critic: int
    gap: int  # hundreds of points between the player and third/last
    flags: int  # sampler metadata from StandingBank, never a policy input
    retreat: int = -1

    @property
    def rank(self):
        return self.bucket // 2 + 1

    def include(self, root, hint):
        # Leave the original and independent arms first for TEMPO. Compare
        # both full-action favorites (including declarations) on every wall,
        # then fill remaining slots with the usual distinct Q discard types.
        _include(root, hint, self.retreat, self.actor, self.critic)

    def account(self, root, comparisons, counts):
        gaps = {root.actions[0]: 0, **{c.alternative: c.gap for c in comparisons}}
        delta = gaps[self.critic] - gaps[self.actor]
        outcome = (
            "agree"
            if self.actor == self.critic
            else ("q" if delta > 0 else "actor" if delta < 0 else "tie")
        )
        prefix = f"standing.s{3 + self.bucket % 2}.{self.rank}."
        counts[prefix + "n"] += 1
        counts[prefix + outcome] += 1
        counts[prefix + "other"] += int(
            max(gaps.values()) > max(gaps[self.actor], gaps[self.critic])
        )
        counts[prefix + "dropped"] += int(bool(self.flags & 4))
        counts[prefix + "dealer"] += int(bool(self.flags & 1))
        counts[prefix + "cross"] += int(bool(self.flags & 2))
        if self.flags & 8:
            # Normalize the gap to riichi minus dama, irrespective of which
            # action was sampled by PPO. Context tags can overlap.
            gap = comparisons[0].gap * (-1 if self.flags & 256 else 1)
            winner = "riichi" if gap > 0 else "dama" if gap < 0 else "tie"
            for key, on in (
                ("all", True),
                ("third", self.rank == 3),
                ("thin", self.flags & 16),
                ("open", self.flags & 32),
                ("silent_ready", self.flags & 64),
                ("open_ready", self.flags & 128),
            ):
                if on:
                    counts[f"standing.pair.{key}.{winner}"] += 1
            if self.retreat >= 0:
                counts["standing.retreat"] += 1
                counts["standing.retreat_better"] += int(
                    gaps[self.retreat] > max(0, comparisons[0].gap)
                )
        counts[
            prefix
            + ("close" if self.gap <= 39 else "medium" if self.gap < 80 else "far")
        ] += 1


def show(counts, branch_steps):
    def total(k):
        return sum(
            counts[f"standing.s{s}.{r}.{k}"] for s in (3, 4) for r in range(1, 5)
        )

    measured = branch_steps and all(
        not counts[f"branch_kind.{k}"] or f"prism_kind.{k}.steps" in counts
        for k in KINDS
    )
    steps = sum(counts[f"prism_kind.{k}.steps"] for k in KINDS)
    cost = f"{steps:,} ({steps / branch_steps:.1%})" if measured else "기록 없음"
    print(
        f"순위 PRISM  대상 {counts['standing.matches']:,}반장  후보 {counts['standing.nominated']:,}  "
        f"중복 {counts['standing.collision']:,}  실행 {total('n'):,}  친 {total('dealer'):,}  "
        f"추가 역전 경로 {total('cross'):,}  분기 스텝 {cost}"
    )
    if not total("n"):
        return
    print(
        "순위 PRISM  국·현재순위   실행   원국 4위 추락   일치    Q우세   Actor우세    동률   둘보다 우세한 대안"
    )
    for s in (3, 4):
        for r in (4, 3, 2, 1):
            row = [
                counts[f"standing.s{s}.{r}.{k}"]
                for k in ("n", "dropped", "agree", "q", "actor", "tie", "other")
            ]
            if row[0]:
                print(f"순위 PRISM  남{s}국 {r}위  " + " ".join(f"{v:8,}" for v in row))

    def pair(key):
        return [counts[f"standing.pair.{key}.{k}"] for k in ("riichi", "dama", "tie")]

    if sum(pair("all")):
        for key, label in (
            ("all", "전체"),
            ("third", "3위"),
            ("thin", "잔여 4장 이하"),
            ("open", "부로 상대 있음"),
            ("open_ready", "부로 텐파이 있음"),
            ("silent_ready", "다마 텐파이 있음"),
        ):
            riichi, dama, tie = pair(key)
            print(
                f"순위 PRISM  동일패 {label}  리치 우세 {riichi:,}  다마 우세 {dama:,}  동률 {tie:,}"
            )
        print(
            f"순위 PRISM  저위험 타패가 양쪽보다 우세 {counts['standing.retreat_better']:,}/{counts['standing.retreat']:,}  조건별 중복 포함"
        )
    print(
        f"순위 PRISM  4위와의 차이(4위는 3위 기준)  ≤3900 {total('close'):,}  4000~7900 {total('medium'):,}  8000+ {total('far'):,}"
    )
    print(
        "순위 PRISM  추락은 원래 국 정산 기준. 우세는 분기 국 정산 시 종국 순위 보상 또는 GRP 추정치 기준."
    )
