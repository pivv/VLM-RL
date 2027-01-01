"""Paired first-settlement diagnostics for WU endgames and riichi decisions."""

from dataclasses import dataclass, replace
from random import Random


def round_label(index):
    return f"{'동남서북'[index // 4]}{index % 4 + 1}국"


ROUNDS = {f"{'s' if i < 8 else 'w'}{i % 4 + 1}": round_label(i) for i in range(6, 12)}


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
    "reach": "상대 리치 중 선언",
    "open": "상대 부로",
    "open_ready": "부로 텐파이",
    "silent": "다마 텐파이",
    "won": "리치 화료",
    "held": "선언 보류",
    "ordinary": "기타 선언",
    "first_value": "선제·다마 3900+",
    "wide": "다면·미지 5장+",
    "thin": "단면 또는 4장 이하",
    "gain_small": "론 상승 2000 이하",
    "gain_large": "론 상승 2000 초과",
    "unlock": "론 가능패 증가",
    **{f"s{hand}_{r}": f"남{hand}국 {r}위" for hand in (3, 4) for r in range(1, 5)},
    "held_then": "보류 뒤 리치",
    "held_end": "보류 뒤 미선언",
    "held_reach": "상대 리치 중 보류",
}


def cases(mask):
    for j, key in enumerate(CASES):
        if mask & (1 << j):
            yield key


def _include(root, hint, retreat, *required):
    # Keep the primary pair first for TEMPO, then required contrasts and
    # distinct legal Q proposals, up to the existing six-action limit.
    from vlm_rl.envs.mahjong.wu_contrasts import SEVEN_HINTS, SIX_HINTS

    if hint is None or len(hint) not in (SIX_HINTS, SEVEN_HINTS):
        raise ValueError("missing WU rank PRISM action hints")
    legal = int(hint[0]) | (int(hint[1]) << 27)
    actions = list(dict.fromkeys((*root.actions, *required)))
    if retreat >= 0 and retreat not in actions:
        actions.append(retreat)
    if any(i < 0 or not (legal >> i & 1) for i in actions):
        raise ValueError("invalid WU rank PRISM action")
    if hint[-5] or len(hint) == SEVEN_HINTS:
        for i in map(int, hint[-8:-5]):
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
    bucket: int  # v5 South 0..7, v6 adds West 8..23, grouped by rank
    actor: int
    critic: int
    gap: int  # hundreds of points between the player and third/last
    flags: int  # sampler metadata from StandingBank, never a policy input
    retreat: int = -1
    support: int = -1  # complementary rule, from native review
    exploration: int | None = None  # v3 unmeasured, v4 -1 if no unused face
    top: tuple[int, ...] = ()  # executed Q discard shortlist, before exploration

    @property
    def rank(self):
        return self.bucket // 2 + 1 if self.bucket < 8 else (self.bucket - 8) // 4 + 1

    @property
    def stage(self):
        if self.bucket < 8:
            return f"s{3 + self.bucket % 2}"
        return f"w{1 + self.bucket % 4}"

    def include(self, root, hint):
        from vlm_rl.envs.mahjong.wu_contrasts import SEVEN_HINTS

        if hint is None or len(hint) != SEVEN_HINTS:
            return _include(root, hint, self.retreat, self.actor, self.critic)
        # First six: original, complementary rule pair, top three discard
        # types. Reinvest overlaps in full-action favorites when possible.
        _include(root, hint, self.support)
        legal = int(hint[0]) | (int(hint[1]) << 27)
        choices = root.table.choices
        actions = list(root.actions)
        for i in (self.critic, self.actor):
            if (
                len(actions) < 6
                and i not in actions
                and 0 <= i < len(choices)
                and legal >> i & 1
            ):
                actions.append(i)
        seen = {choices[i].tiles[0] // 4 for i in actions}
        pool = {}
        for i, c in enumerate(choices):
            if c.kind == "discard" and legal >> i & 1 and c.tiles[0] // 4 not in seen:
                pool.setdefault(c.tiles[0] // 4, i)
        extra = -1
        if pool:
            extra = Random(f"wu-rank:{root.seed}:{root.nonce}").choice(
                list(pool.values())
            )
            actions.append(extra)
        top = tuple(int(i) for i in hint[-8:-5] if i >= 0) if hint[-5] else ()
        root.standing = replace(self, exploration=extra, top=top)
        root.actions = tuple(actions)

    def account(self, root, comparisons, counts):
        gaps = {root.actions[0]: 0, **{c.alternative: c.gap for c in comparisons}}
        prefix = f"standing.{self.stage}.{self.rank}."
        counts[prefix + "n"] += 1
        if self.exploration is not None:
            counts["standing.rule2"] += int(self.support in gaps)
            counts["standing.oracle_safe"] += int(bool(self.flags & 512))
            counts["standing.random_added"] += int(self.exploration in gaps)
            counts["standing.seventh"] += int(len(gaps) == 7)
            if self.top and all(i in gaps for i in self.top):
                # Hold the original action and the same walls fixed. Count
                # strict improvements only, not ties.
                baseline = max(0, *(gaps[i] for i in self.top))
                for name, candidates in (
                    ("rules", (root.actions[1], self.support)),
                    ("random", (self.exploration,)),
                ):
                    extra = [
                        gaps[i] for i in candidates if i in gaps and i not in self.top
                    ]
                    if extra:
                        counts[f"standing.{name}_outside"] += 1
                        counts[f"standing.{name}_better"] += int(max(extra) > baseline)
        if self.critic in gaps and self.actor in gaps:
            delta = gaps[self.critic] - gaps[self.actor]
            outcome = (
                "agree"
                if self.actor == self.critic
                else ("q" if delta > 0 else "actor" if delta < 0 else "tie")
            )
            counts[prefix + outcome] += 1
            counts[prefix + "other"] += int(
                max(gaps.values()) > max(gaps[self.actor], gaps[self.critic])
            )
        else:
            counts[prefix + "unpaired"] += 1
        counts[prefix + "dropped"] += int(bool(self.flags & 4))
        counts[prefix + "dealer"] += int(bool(self.flags & 1))
        counts[prefix + "cross"] += int(
            bool(
                self.flags & 2
                or (
                    self.exploration is not None
                    and self.flags & 1024
                    and self.support in gaps
                )
            )
        )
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
            if self.retreat in gaps:
                counts["standing.retreat"] += 1
                counts["standing.retreat_better"] += int(
                    gaps[self.retreat] > max(0, comparisons[0].gap)
                )
        counts[
            prefix
            + ("close" if self.gap <= 39 else "medium" if self.gap < 80 else "far")
        ] += 1


def show_rounds(counts, *, compact=False):
    sep = " " if compact else "  "
    print(
        "국별 실행  "
        + sep.join(
            f"{label} {sum(counts[f'standing.{stage}.{r}.n'] for r in range(1, 5)):,}"
            for stage, label in ROUNDS.items()
        )
    )


def show(counts, branch_steps):
    def total(k):
        return sum(
            counts[f"standing.{stage}.{r}.{k}"] for stage in ROUNDS for r in range(1, 5)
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
    if "standing.rule2" in counts:
        print(
            f"순위 PRISM  규칙 2개 {counts['standing.rule2']:,}/{total('n'):,}  "
            f"오라클 회피 {counts['standing.oracle_safe']:,}  무작위 추가 {counts['standing.random_added']:,}  "
            f"7행동 {counts['standing.seventh']:,}회  Q·Actor 1위 미비교 {total('unpaired'):,}"
        )
        print(
            "순위 PRISM  실제 선택과 Q 상위 타패를 모두 앞선 지점 / Q 밖 후보가 있던 지점  "
            f"규칙 {counts['standing.rules_better']:,}/{counts['standing.rules_outside']:,}  "
            f"무작위 {counts['standing.random_better']:,}/{counts['standing.random_outside']:,}"
        )
    print(
        "순위 PRISM  국·현재순위   실행   원국 4위 추락   일치    Q우세   Actor우세    동률   둘보다 우세한 대안"
    )
    for stage, label in ROUNDS.items():
        for r in (4, 3, 2, 1):
            row = [
                counts[f"standing.{stage}.{r}.{k}"]
                for k in ("n", "dropped", "agree", "q", "actor", "tie", "other")
            ]
            if row[0]:
                print(f"순위 PRISM  {label} {r}위  " + " ".join(f"{v:8,}" for v in row))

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
