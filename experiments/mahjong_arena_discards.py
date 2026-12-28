"""Offline discard audit from the discarding player's pre-action observation."""

from collections import Counter, defaultdict

from experiments.mahjong_wu_display import cells
from vlm_rl.envs.mahjong import safety
from vlm_rl.envs.mahjong import wait_profiles as wp
from vlm_rl.envs.mahjong.prospects import visible_tiles

REASONS = {
    safety.RIVER: "river",
    safety.AFTER_RIICHI: "after_riichi",
    safety.SAME_CYCLE: "same_cycle",
}
PASSAGE = {
    "river": "현물",
    "same_cycle": "동순 통과",
    "tsumogiri": "전순 통과 후 쯔모기리",
    "tedashi": "전순 통과 후 테다시",
    "repeated": "통과 후 연속 쯔모기리",
    "unknown": "그 외 미확인",
}
CLASSES = {
    "fresh_honor": "생자패",
    "seen_honor": "공개된 자패",
    "full_suji": "스지",
    "half_suji": "반스지",
    "no_suji": "무스지",
}
RANKS = ("1·9", "2·8", "3·7", "4·5·6")
SUJI_MASK = sum(
    1 << wp.POSITIONS.index(k) for k in ("full_suji", "half_suji", "no_suji")
)


def suji_order(obs, seat, faces):
    """Reference choice among unconfirmed faces only. Honors tie full suji."""
    river = wp.river_codes(frozenset(t // 4 for t in obs.seats[seat].discards))
    return {
        f: 1 if f >= 27 else ((river[f] >> wp.S) & SUJI_MASK).bit_length() - 1
        for f in faces
    }


def previous_passes(obs, seat):
    """Face -> actions since another seat discarded it, newest passage first.

    One prior discard by the target gives a tedashi control for tsumogiri.
    For older passages require uninterrupted tsumogiri. A call, kan or
    declaration by the target ends the comparison. Never grants safety.
    """
    result = {}
    turns = 0
    for move in reversed(obs.history):
        if move.seat == seat:
            if move.kind != "discard" or (turns and (not move.drawn or turns < 0)):
                break
            turns = turns + 1 if move.drawn else -1
        elif turns and move.kind in ("discard", "riichi"):
            face = move.tiles[0] // 4
            result.setdefault(
                face,
                "tedashi" if turns < 0 else "tsumogiri" if turns == 1 else "repeated",
            )
    return result


def evidence(obs, seat, known):
    """Unambiguous safety takes priority over a prior passage."""
    reasons = previous_passes(obs, seat)
    reasons.update((int(f), REASONS[known[f]]) for f in known.nonzero()[0])
    return reasons


def _add(stats, labels, actual, hit):
    # Compare with one uniformly chosen candidate *face* at each decision.
    counts = Counter(labels.values())
    for key, n in counts.items():
        c = stats[key]
        c["offered"] += 1
        c["uniform_sum"] += n / len(labels)
    c = stats[labels[actual]]
    c["picked"] += 1
    c["hits"] += hit


def face_name(face):
    if face >= 27:
        return "동남서북백발중"[face - 27]
    return str(face % 9 + 1) + "mps"[face // 9]


def first_defense(stats, before, obs, seat, faces, known):
    """Last voluntary discard before riichi -> first voluntary response.

    Intersect physical tile IDs before collapsing copies. A fresh draw of
    the same face is not evidence that the old tile was kept.
    """
    prior, thrown = before
    previous = safety.face_safety(prior)[seat]
    retained = set(prior.hand).difference([thrown]).intersection(obs.hand)
    held = {tile // 4 for tile in retained} & faces
    unknown = {f for f in held if not previous[f]}
    new = {f for f in unknown if known[f]}
    c = stats["first_defense"]
    c["n"] += 1
    c["held_unknown"] += len(unknown)
    c["became_safe"] += len(new)
    c["became_river"] += sum(int(known[f] == safety.RIVER) for f in new)
    c["became_after_riichi"] += sum(int(known[f] == safety.AFTER_RIICHI) for f in new)
    c["gained_option"] += bool(new)
    c["only_new"] += bool(new) and not any(known[f] for f in faces - new)
    if not any(known[f] for f in faces):
        c["no_safe"] += 1
        if (
            previous[thrown // 4] == safety.RIVER
            and sum(previous[t // 4] == safety.RIVER for t in prior.hand) == 1
        ):
            c["spent_last_river"] += 1


def record(stats, obs, actual, threats, winners, *, before=None):
    """One row per discard vs riichi, one per target for non-riichi evidence."""
    faces = {m.tiles[0] // 4 for m in obs.choices if m.kind in ("discard", "riichi")}
    known = safety.face_safety(obs)
    for s in range(4):
        if s == obs.seat or s in threats:
            continue
        tags = evidence(obs, s, known[s])
        _add(
            stats["non_riichi"],
            {f: tags.get(f, "unknown") for f in faces},
            actual,
            s in winners,
        )
    if not threats:
        return
    if before is not None and len(threats) == 1:
        seat = next(iter(threats))
        first_defense(stats, before, obs, seat, faces, known[seat])
    safe = known[list(threats)].all(0)
    total = stats["riichi"]
    total["n"] += 1
    if safe[actual]:
        total["confirmed"] += 1
        total["confirmed.riichi_hit"] += bool(threats.intersection(winners))
        total["confirmed.other_hit"] += bool(winners) and not threats.intersection(
            winners
        )
        total["after_riichi"] += any(
            known[s, actual] == safety.AFTER_RIICHI for s in threats
        )
        return
    group = "bypass" if any(safe[f] for f in faces) else "no_safe"
    # Condition the uniform baseline on making the same unconfirmed choice.
    unknown = [f for f in faces if not safe[f]]
    ranks = {s: suji_order(obs, s, unknown) for s in threats}
    visible = {t // 4 for t in visible_tiles(obs).difference(obs.hand)}

    def category(f):
        if f >= 27:
            return "seen_honor" if f in visible else "fresh_honor"
        # Take the weakest suji among riichi seats without confirmed safety.
        return wp.POSITIONS[max(r[f] for s, r in ranks.items() if not known[s, f])]

    hit = bool(threats.intersection(winners))
    for key in ("unconfirmed", group):
        total[key] += 1
        total[key + ".riichi_hit"] += hit
        total[key + ".other_hit"] += bool(winners) and not hit
    _add(stats[group], {f: category(f) for f in unknown}, actual, hit)
    _add(stats[group + "_faces"], {f: face_name(f) for f in unknown}, actual, hit)
    _add(
        stats[group + "_ranks"],
        {f: "자패" if f >= 27 else RANKS[min(f % 9, 8 - f % 9, 3)] for f in unknown},
        actual,
        hit,
    )


def new_stats():
    return defaultdict(
        lambda: defaultdict(Counter), riichi=Counter(), first_defense=Counter()
    )


def table(rows, labels, n):
    for key, label in labels.items():
        c = rows.get(key)
        if not c:
            continue
        count = c["picked"]
        rate = f"{c['hits'] / count:.2%}" if count else "-"
        print(
            f"    {label}{' ' * (22 - cells(label))} {count:7,}  {count / n:6.1%}  {c['uniform_sum'] / n:6.1%}   {rate:>7}"
        )


def show(side, stats):
    c = stats["riichi"]
    print(
        f"{side}  상대 리치 중 {c['n']:,}타  리치자 전원 안전 {c['confirmed']:,}타 (리치 후 통과 포함 {c['after_riichi']:,}타)"
        f"  리치자 방총 {c['confirmed.riichi_hit']}건  타가만 방총 {c['confirmed.other_hit']}건"
    )
    available = c["confirmed"] + c["bypass"]
    if available:
        print(
            f"  공통 안전패 보유 시 미확인패 선택 {c['bypass']:,}/{available:,}타 ({c['bypass'] / available:.2%})  "
            f"보유 시 전체 리치자 방총 {(c['bypass.riichi_hit'] + c['confirmed.riichi_hit']) / available:.2%}"
        )
    for key, label in (
        ("unconfirmed", "미확인패 선택 전체"),
        ("no_safe", "공통 안전패 없음"),
        ("bypass", "안전패 있어도 미확인패 선택"),
    ):
        n = c[key]
        hits = c[key + ".riichi_hit"]
        other = c[key + ".other_hit"]
        rate = f" ({hits / n:.2%})" if n else ""
        overall = f" ({(hits + other) / n:.2%})" if n else ""
        print(
            f"  {label} {n:,}타  전체 방총 {hits + other:,}건{overall}  리치자 방총 {hits:,}건{rate}  타가만 방총 {other:,}건"
        )
        if not n or key == "unconfirmed":
            continue
        print("    패 종류                   선택    비중    균등   리치 방총")
        table(stats[key], CLASSES, n)
        table(stats[key + "_ranks"], {r: r for r in RANKS}, n)
        top = sorted(stats[key + "_faces"].items(), key=lambda p: -p[1]["picked"])[:5]
        print(
            "    다빈도  "
            + "  ".join(
                f"{tile} {row['picked']:,}타" for tile, row in top if row["picked"]
            )
        )
    first = stats["first_defense"]
    if first["n"]:
        print(
            f"  단독 리치 첫 대응 {first['n']:,}건  안전패 없음 {first['no_safe']:,}건"
            f"  그중 직전 타패로 마지막 현물 소진 {first['spent_last_river']:,}건"
        )
        print(
            f"    보유한 미확인패 중 안전 확정 {first['became_safe']:,}/{first['held_unknown']:,}종"
            f"  현물 {first['became_river']:,}종  리치 후 통과 {first['became_after_riichi']:,}종"
            f"  새로 안전해진 패만으로 대응 가능 {first['only_new']:,}건"
        )
    rows = stats["non_riichi"]
    n = sum(row["picked"] for row in rows.values())
    print(f"  비리치 상대별 {n:,}건      선택    비중    균등   해당 방총")
    table(rows, PASSAGE, n)
