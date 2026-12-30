"""Replay verified arena discards for either side and optionally probe WU."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments import mahjong_arena_discards as tiles
from experiments.mahjong_arena_stats import CALLS, ron_style
from experiments.mahjong_wu_display import cells

STYLES = {"riichi": "리치", "dama": "다마", "open": "부로", "multiple": "복수 론"}
SOURCES = {
    "locked": "리치 후",
    "declare": "선언패",
    "forced": "강제",
    "choice": "선택",
    "kan": "창깡",
}


def discard_source(row, ready):
    """Classify the payer's move using declarations made before that move."""
    kind = row["action"][0]
    if kind in ("chakan", "ankan"):
        return "kan"
    if row["seat"] in ready:
        return "locked"
    if kind == "riichi":
        return "declare"
    if kind != "discard":
        raise ValueError("expected a discard, declaration or kan")
    return "forced" if row["forced"] else "choice"


def scan(data, candidate, counts, *, both=False):
    """Select discard decisions. Group multiple winners by source event."""
    game = data["match"]
    moves = defaultdict(list)
    for i, row in enumerate(data["moves"]):
        moves[row["deal"]].append((i, row))
    samples = {}
    for deal, hand in enumerate(game["rounds"]):
        for seat in range(4):
            counts[candidate(seat)]["hands"] += 1
        wins = [w for w in hand["wins"] if "from" in w]
        last = next(
            (
                i
                for i, row in reversed(moves[deal])
                if row["action"][0] not in ("pass", "ron")
            ),
            None,
        )
        called, ready = set(), set()
        found = False
        for i, row in moves[deal]:
            kind, s = row["action"][0], row["seat"]
            side = candidate(s)
            c = counts[side]
            if kind in CALLS or kind == "chakan":
                called.add(s)
            if kind not in ("riichi", "discard", "chakan", "ankan"):
                continue
            threats = bool(ready - {s})
            state = discard_source(row, ready)
            c[f"offers.{state}"] += 1
            hit = i == last and bool(wins)
            if hit:
                if any(w["from"] != s for w in wins):
                    raise ValueError("ron source does not match final move")
                found = True
                style = ron_style(wins, ready, called)
                paid = sum(w["payments"][s] for w in wins)
                c["dealt"] += 1
                c["paid"] += paid
                c[f"paid.{style}"] += paid
                c[f"hits.{state}"] += 1
                c[f"loss.{state}"] += paid
                c[f"{style}.{state}"] += 1
                c["with_threat" if threats else "no_threat"] += 1
                if threats and not any(w["seat"] in ready for w in wins):
                    c["other_winner"] += 1
            if (
                (both or side == "WU")
                and state in ("choice", "declare")
                and not row["forced"]
            ):
                samples[i] = (
                    ready - {s},
                    style if hit else None,
                    [w["seat"] for w in wins] if hit else [],
                )
            if kind == "riichi":
                ready.add(s)
        for win in hand["wins"]:
            # Count each winning seat in a double ron, including the non-focal
            # lineup. All columns use the same seat-round denominator.
            c = counts[candidate(win["seat"])]
            c["wins"] += 1
            c["wins.ron" if "from" in win else "wins.tsumo"] += 1
            c["wins." + ron_style([win], ready, called)] += 1
            if win.get("hand_points") is not None:
                c["win_points"] += win["hand_points"]
                c["priced_wins"] += 1
        if bool(wins) != found:
            raise ValueError("missing source action in arena record")
    return samples


def record_rank(c, risk, legal, shape, actual, hit):
    """One vote per face. Compare only choices distinguishable at prediction time."""
    c["n"] += 1
    c["hits"] += hit
    c["can_ron"] += int(legal[actual])
    c["picked_risk"] += float(risk[actual])
    for prefix, candidates in (
        ("", list(risk)),
        ("same_", [f for f in risk if shape[f] == shape[actual]]),
    ):
        if len(candidates) < 2:
            continue
        safe = [f for f in candidates if not legal[f]]
        if safe and legal[actual]:
            c[prefix + "avoidable_ron"] += 1
            c[prefix + "avoidable_hits"] += hit
        lo, hi = min(risk[f] for f in candidates), max(risk[f] for f in candidates)
        if hi - lo < 1e-6:
            c[prefix + "flat"] += 1
            continue
        bottom = [f for f in candidates if risk[f] <= lo + 1e-6]
        c[prefix + "ranked"] += 1
        c[prefix + "minimum"] += int(actual in bottom)
        c[prefix + "uniform_sum"] += len(bottom) / len(candidates)
        # Compare errors with correct rankings only when both an immediate
        # ron offer and an alternative without one were actually available.
        if not safe or len(safe) == len(candidates):
            continue
        if all(legal[f] for f in bottom):
            tag = "wrong"
        elif all(not legal[f] for f in bottom):
            tag = "right"
        else:
            tag = "mixed"
        key = prefix + tag + "_"
        c[key + "n"] += 1
        c[key + "picked_min"] += int(actual in bottom)
        c[key + "hits"] += hit
        c[key + "picked_ron"] += int(legal[actual])
        c[key + "hit_min"] += hit and actual in bottom
        c[key + "uniform_ron_sum"] += sum(legal[f] for f in candidates) / len(
            candidates
        )


def replay(
    data,
    model,
    selected,
    stats,
    *,
    discards=None,
    candidate=None,
    riichi=None,
    saved=None,
    inspect_scores=False,
):
    from experiments.mahjong_pairs import play_match
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import opponents

    wanted = {id(data["moves"][i]): info for i, info in selected.items()}
    cases = []
    last_quiet = {}

    def inspect(t, row):
        if riichi is not None:
            riichi(t, row)
        if id(row) not in wanted:
            return
        obs = t.observation
        if obs.choices[0].kind != "discard":
            return
        threats, style, winners = wanted[id(row)]
        if discards is not None:
            side = candidate(obs.seat)
            seat = (row["deal"], obs.seat)
            tile = row["action"][1]
            tiles.record(
                discards[side],
                obs,
                tile // 4,
                threats,
                winners,
                before=last_quiet.pop(seat, None),
            )
            if not threats and row["action"][0] == "discard":
                last_quiet[seat] = (obs, tile)
            if side != "WU":
                return
        if model is None and not inspect_scores:
            return
        # Pre-discard legal ron labels include furiten and yaku checks.
        target = opponents.discard_targets(t.board, obs)
        cases.append((row, obs, target, threats, style, winners))
        if len(cases) == 256:
            probe(model, cases, stats, candidate, saved)
            cases.clear()

    seed = data["match"]["seed"]
    game = play_match(
        Table((), seed, 169), seed, 0, data["moves"], None, None, inspect_move=inspect
    )
    if game["scores"] != data["match"]["scores"]:
        raise ValueError("replay settlement mismatch")
    if cases:
        probe(model, cases, stats, candidate, saved)


def record_target(c, risk, legal, actual, shape, hit, suji):
    """One target seat at a time, excluding publicly safe faces.

    Within the same hand, compare every ron face with every non-ron face.
    This avoids credit for merely distinguishing riichi from a quiet hand.
    """
    danger = [f for f in risk if legal[f]]
    safe = [f for f in risk if not legal[f]]
    c["faces"] += len(risk)
    c["ron"] += len(danger)
    c["predicted"] += sum(risk.values())
    c["brier_sum"] += sum((p - legal[f]) ** 2 for f, p in risk.items())
    c["pairs"] += len(danger) * len(safe)
    for d in danger:
        for s in safe:
            c["ordered"] += (risk[d] > risk[s]) + 0.5 * (risk[d] == risk[s])
    if len(risk) > 1:
        # Same hand and target for all baselines. Tied minima share a vote.
        c["decisions"] += 1
        c["uniform_sum"] += len(danger) / len(risk)
        for prefix, scores in (("minimum", risk), ("suji", suji)):
            lowest = min(scores.values())
            minima = [f for f in scores if scores[f] <= lowest + 1e-6]
            c[prefix + "_sum"] += sum(legal[f] for f in minima) / len(minima)
    if actual not in risk:
        return
    c["picked"] += 1
    c["picked_prediction"] += risk[actual]
    c["picked_ron"] += legal[actual]
    c["hits"] += hit
    if hit and safe:
        c["avoidable_hits"] += 1
        delta = min(risk[f] for f in safe) - risk[actual]
        c[
            "safer_scored_higher"
            if delta > 1e-6
            else "lower_available"
            if delta < -1e-6
            else "tied"
        ] += 1
        c["same_lower_available"] += any(
            shape[f] == shape[actual] and risk[f] < risk[actual] - 1e-6 for f in safe
        )


def probe(model, cases, stats, candidate, saved=None):
    from types import SimpleNamespace

    import torch

    from experiments.mahjong_vs_sl import choose_greedy
    from experiments.mahjong_wu_scores import Scores
    from vlm_rl.envs.mahjong import wt_batch
    from vlm_rl.envs.mahjong.safety import face_safety

    entries = [(saved or {}).get(id(row)) for row, *_ in cases]
    missing = [i for i, item in enumerate(entries) if item is None]
    if missing:
        if model is None:
            raise ValueError(
                "저장값이 없는 타패 분석에는 대결 당시의 model.pt가 필요합니다"
            )
        with torch.inference_mode(), wt_batch.feature_backend("cpu"):
            encoded = wt_batch.encode_batch(model, [cases[i][1] for i in missing])
            inputs = model._inputs(encoded)
            logits, _, pred, *_ = model(inputs, actor_only=True, predictions=True)
            probs = pred[..., :49].float().sigmoid().cpu().numpy()
            for i, enc, score, p in zip(
                missing, encoded, logits.float().cpu(), probs, strict=True
            ):
                entries[i] = Scores(score, p, enc.shape[:, 0])
    stats["sources"]["saved"] += len(entries) - len(missing)
    stats["sources"]["recomputed"] += len(missing)
    # All saved decisions use the WU declaration-first rule.
    rule = model if model is not None else SimpleNamespace(decision_tokens=True)
    for case, entry in zip(cases, entries, strict=True):
        logits, p, shanten = entry[:3]
        row, obs, target, threats, style, winners = case
        # Group duplicate copies and red fives for legality, not score.
        slots = {}
        for move in obs.choices:
            if move.kind == "discard":
                tile = move.tiles[0]
                slots.setdefault(tile // 4, obs.hand.index(tile))
        if not slots:
            continue
        actual = row["action"][1] // 4
        safety = face_safety(obs)
        shape = {f: shanten[j] for f, j in slots.items()}
        if threats:
            known = safety[list(threats)].all(0)
            group = "safe" if any(known[f] for f in slots) else "no_safe"
        else:
            group = "quiet"
        # Check every legal face, including the ones WU chose not to discard.
        # Labels are legal ron offers rather than observed wins after selection.
        for j in range(3):
            seat = (obs.seat + j + 1) % 4
            # A paired arena game can have several WU seats. Attribute each
            # prediction to the model actually sitting at the target seat.
            by_model = stats.setdefault("by_model", {}).setdefault(candidate(seat), {})
            reason = group if seat in threats else "non_riichi"
            risk = {
                f: float(p[j, 0] * p[j, 35 + slot])
                for f, slot in slots.items()
                if not safety[seat, f]
            }
            ron = {f: bool(target[j, 35 + slots[f]] == 1) for f in risk}
            record_target(
                by_model.setdefault(reason, Counter()),
                risk,
                ron,
                actual,
                shape,
                seat in winners,
                tiles.suji_order(obs, seat, risk),
            )
            if seat in threats:
                continue
            tags = tiles.evidence(obs, seat, safety[seat])
            for f, value in risk.items():
                tag = tags.get(f, "unknown")
                passage = stats["passage"]
                passage[tag + ".n"] += 1
                passage[tag + ".predicted"] += value
                passage[tag + ".legal"] += ron[f]
        c = stats[group]
        c["replayed"] += 1
        c["matched"] += (
            choose_greedy(obs.choices, logits[: len(obs.choices)], rule) == row["index"]
        )
        if len(slots) < 2:
            c["single"] += 1
            continue
        # The rank is based on all three seats, as in the training selector.
        risks = {
            f: float(
                (
                    p[:, 0]
                    * p[:, 35 + j]
                    * (safety[[(obs.seat + k) % 4 for k in (1, 2, 3)], f] == 0)
                ).sum()
            )
            for f, j in slots.items()
        }
        legal = {f: bool((target[:, 35 + j] == 1).any()) for f, j in slots.items()}
        record_rank(c, risks, legal, shape, actual, bool(style))
        if style:
            c["loss_" + style] += 1
            for winner in winners:
                j = (winner - obs.seat - 1) % 4
                pos = slots[actual]
                c["winners"] += 1
                c["ready_sum"] += float(p[j, 0])
                c["ready_miss"] += int(p[j, 0] < 0.5)
                c["risk_sum"] += (
                    0 if safety[winner, actual] else float(p[j, 0] * p[j, 35 + pos])
                )


def fraction(x, n):
    return f"{x:,}/{n:,} ({x / n:.1%})" if n else "표본 없음"


def show_rank(label, c):
    print(
        f"  {label}  기록 선택 재현 {fraction(c['matched'], c['replayed'])}  "
        f"방총 {fraction(c['hits'], c['n'])}  같은 샨텐으로 즉시 론 회피 가능 {c['same_avoidable_hits']}건"
    )
    for prefix, scope in (("", "전체 패종"), ("same_", "같은 샨텐")):
        n = c[prefix + "ranked"]
        if not n:
            continue
        print(
            f"    {scope}  예측 최저 위험 선택 {fraction(c[prefix + 'minimum'], n)}  "
            f"균등 선택 시 {c[prefix + 'uniform_sum'] / n:.1%}"
        )
        for key, tag in (("wrong", "최저 위험 오판"), ("right", "최저 위험 적중")):
            k = prefix + key + "_"
            n = c[k + "n"]
            if n:
                print(
                    f"      {tag} {n:,}건  최저 선택 {c[k + 'picked_min'] / n:.1%}  "
                    f"론 가능패 선택 {c[k + 'picked_ron'] / n:.1%} (균등 {c[k + 'uniform_ron_sum'] / n:.1%})  "
                    f"실제 방총 {fraction(c[k + 'hits'], n)}  그중 최저 선택 {c[k + 'hit_min']}건"
                )
    w = c["winners"]
    if w:
        print(
            f"    화료자 평균 예측 텐파이 {c['ready_sum'] / w:.1%} · 론 {c['risk_sum'] / w:.1%}  "
            f"텐파이 50% 미만 {fraction(c['ready_miss'], w)}"
        )


def show(name, counts, probes):
    print(f"\n{name}  좌석·국 기준  복수 론은 화료자별 집계, 방총은 한 건  실점은 합산")
    for side, c in counts.items():
        n = c["dealt"]
        value = (
            f"  평균 화료 {c['win_points'] / c['priced_wins']:,.0f}점"
            if c["priced_wins"]
            else ""
        )
        print(
            f"{side}  화료 {c['wins']:,}/{c['hands']:,}국 ({c['wins'] / c['hands']:.2%})"
            f"  론 {c['wins.ron']:,}  쯔모 {c['wins.tsumo']:,}"
            f"  리치 {c['wins.riichi']:,}  멘젠 미리치 {c['wins.dama']:,}  부로 {c['wins.open']:,}"
            + value
        )
        print(
            f"{side}  {n:,}/{c['hands']:,}국 ({n / c['hands']:.2%})  실점 {c['paid']:,}점  "
            f"상대 리치 없음 {c['no_threat']:,}건  리치 중 다른 사람에게 방총 {c['other_winner']:,}건"
        )
        print(
            "  화료자      합계    리치 후   선언패     강제     선택    창깡   평균 실점"
        )
        for key, label in STYLES.items():
            cols = [c[f"{key}.{state}"] for state in SOURCES]
            k = sum(cols)
            if k:
                print(
                    f"  {label}{' ' * (10 - cells(label))} {k:5,}  "
                    + "".join(f"{x:8,}" for x in cols)
                    + f"   {c[f'paid.{key}'] / k:,.0f}점"
                )
        print(
            "  행동당 방총  "
            + "  ".join(
                f"{label} {c[f'hits.{state}']}/{c[f'offers.{state}']} ({c[f'hits.{state}'] / c[f'offers.{state}']:.2%})"
                for state, label in SOURCES.items()
                if c[f"offers.{state}"]
            )
        )
        riichi = c["offers.declare"]
        if riichi:
            losses = c["hits.declare"] + c["hits.locked"]
            print(
                f"  내 리치 선언 {riichi / c['hands']:.2%}  선언패·리치 후 방총 {losses:,}/{riichi:,}회 ({losses / riichi:.2%})  "
                f"전체 좌석·국 기준 {losses / c['hands']:.2%}"
            )
    if "WU" in counts and name in counts:
        a, b = counts["WU"], counts[name]

        def gap(*keys):
            return 100 * sum(a[k] / a["hands"] - b[k] / b["hands"] for k in keys)

        print(
            f"화료율 차이 WU−{name}  {gap('wins'):+.2f}%p  "
            f"론 {gap('wins.ron'):+.2f}  쯔모 {gap('wins.tsumo'):+.2f}%p  /  "
            f"리치 {gap('wins.riichi'):+.2f}  멘젠 미리치 {gap('wins.dama'):+.2f}  "
            f"부로 {gap('wins.open'):+.2f}%p"
        )
        print(
            f"방총률 차이 WU−{name}  {gap('dealt'):+.2f}%p  "
            f"선언패 {gap('hits.declare'):+.2f}  리치 후 {gap('hits.locked'):+.2f}  "
            f"선택 {gap('hits.choice'):+.2f}  강제·창깡 {gap('hits.forced', 'hits.kan'):+.2f}%p"
        )
    if probes:
        if "sources" in probes:
            print(
                f"WU 타패 예측  저장값 {probes['sources']['saved']:,}  재추론 {probes['sources']['recomputed']:,}"
            )
        print(
            "리치 후·강제 타패 제외  안전패는 모든 리치자 기준  위험 순위는 세 상대 론 확률 합 기준"
        )
        print(
            "오판·적중은 론 가능패와 회피패가 모두 있을 때만 집계합니다. 최저 위험 동률에 둘 다 있으면 제외합니다."
        )
        for key, label in (
            ("no_safe", "리치 · 안전패 없음"),
            ("safe", "리치 · 안전패 있음"),
            ("quiet", "상대 리치 없음"),
        ):
            if key in probes:
                show_rank(label, probes[key])
        if "by_model" in probes:
            print(
                "  WU 예측기  대상 모델별 미확인 패종  같은 국면의 론 가능패가 더 위험하다고 본 비율 (동점 0.5)"
            )
            for rival, groups in probes["by_model"].items():
                for key, label in (
                    ("no_safe", "리치·공통 안전패 없음"),
                    ("safe", "리치·공통 안전패 있음"),
                    ("non_riichi", "비리치"),
                ):
                    c = groups.get(key)
                    if not c or not c["faces"]:
                        continue
                    n, pairs = c["faces"], c["pairs"]
                    rate = f"{c['ordered'] / pairs:.1%}" if pairs else "-"
                    print(
                        f"    {rival}  {label}  {n:,}패  예측 {c['predicted'] / n:.2%}  론 가능 {c['ron'] / n:.2%}  Brier {c['brier_sum'] / n:.4f}  순서 적중 {rate} ({pairs:,}쌍)"
                    )
                    if c["decisions"]:
                        m = c["decisions"]
                        print(
                            f"      미확인 후보 2종 이상 {m:,}건  론 가능패 선택률  균등 {c['uniform_sum'] / m:.2%}  스지·자패 {c['suji_sum'] / m:.2%}  예측 최저 {c['minimum_sum'] / m:.2%}"
                        )
                    if c["picked"]:
                        print(
                            f"      실제로 낸 미확인패 {c['picked']:,}타  평균 예측 론 {c['picked_prediction'] / c['picked']:.2%}"
                            f"  실제 론 가능 {c['picked_ron'] / c['picked']:.2%}  해당 자리 방총 {fraction(c['hits'], c['picked'])}"
                        )
                        print(
                            f"      미확인 대안 중 회피 가능 {c['avoidable_hits']}건  예측이 대안을 더 위험하게 봄 {c['safer_scored_higher']}건  동률 {c['tied']}건  더 낮게 봄 {c['lower_available']}건 (같은 샨텐 {c['same_lower_available']}건)"
                        )
        if "passage" in probes:
            c = probes["passage"]
            print("  WU 예측기  비리치 상대별 미확인 후보 패종  선택하지 않은 패 포함")
            for tag, label in tiles.PASSAGE.items():
                n = c[tag + ".n"]
                if n:
                    print(
                        f"    {label} {n:,}건  예측 론 {c[tag + '.predicted'] / n:.3%}  실제 론 가능 {c[tag + '.legal'] / n:.3%}"
                    )


def free_comparison(name, samples):
    """Resample complete seed pairs, keeping the two lineups together."""
    import numpy as np

    if len(samples) < 2:
        return {}
    x = np.asarray(samples)
    total = x.sum(0)
    if min(total[:, 0]) == 0:
        return {}
    weights = np.random.default_rng(1222).multinomial(
        len(x), np.full(len(x), 1 / len(x)), 2000
    )
    totals = (weights @ x.reshape(len(x), -1)).reshape(-1, 2, 3)
    totals = totals[(totals[:, :, 0] > 0).all(1)]
    if not len(totals):
        return {}
    result = {}
    for i, label, factor, unit in (
        (1, "방총률", 100, "%p"),
        (2, "방총 실점/타", 1, "점"),
    ):
        a, b = factor * total[:, i] / total[:, 0]
        rates = factor * totals[:, :, i] / totals[:, :, 0]
        lo, hi = np.percentile(rates[:, 0] - rates[:, 1], [2.5, 97.5])
        result["rate_pp" if i == 1 else "points"] = {
            "wu": float(a),
            "opponent": float(b),
            "ci": [float(lo), float(hi)],
        }
        suffix = "%" if i == 1 else "점"
        print(
            f"자유 선택 {label}  WU {a:.3f}{suffix}  {name} {b:.3f}{suffix}  차이 {a - b:+.3f}{unit}  시드 쌍 95% CI [{lo:+.3f}, {hi:+.3f}]{unit}"
        )
    return result


def analyze(
    folder,
    name,
    model=None,
    pairs=0,
    *,
    discard_pairs=None,
    riichi_pairs=None,
    audit_dir=None,
    load_model=None,
):
    from experiments.mahjong_wu_riichi import RiichiAudit

    def read(file):
        return json.loads((folder / file).read_text())

    meta = read("paired.json")
    if (
        len({item["seed"] for item in meta["seeds"]}) != len(meta["seeds"])
        or len(meta["seeds"]) != meta["pairs"]
    ):
        raise ValueError("paired seed count mismatch or duplicate")
    bot = read("config.json")["opponent"]
    counts = {"WU": Counter(), name: Counter()}
    probes = defaultdict(Counter)
    discards = {side: tiles.new_stats() for side in counts}
    n_discard = (
        min(discard_pairs or meta["pairs"], meta["pairs"])
        if discard_pairs is not None
        else 0
    )
    n_probe = min(pairs, meta["pairs"])
    n_riichi = (
        min(riichi_pairs or meta["pairs"], meta["pairs"])
        if riichi_pairs is not None
        else 0
    )
    riichi = RiichiAudit(predict=model is not None)
    digest = read("comparison.json")["A"].get("sha256")
    if n_riichi:
        print(f"{name}  리치 점검 패보 재생 시작  {n_riichi}쌍", flush=True)
    n_replay = max(n_probe, n_discard, n_riichi)
    free = []

    def snapshot():
        return [
            [c[k] for k in ("offers.choice", "hits.choice", "loss.choice")]
            for c in counts.values()
        ]

    for i, item in enumerate(meta["seeds"]):
        before = snapshot()
        for side in ("ppo", bot):
            path = folder / f"{item['seed']}-{side}.json"
            game = read(path.name)
            focal = item["focal"]
            if game["match"]["focal"] != focal or game["match"]["seed"] != item["seed"]:
                raise ValueError("paired seed or focal seat mismatch")

            def candidate(seat, focal=focal, side=side):
                return "WU" if (seat == focal) == (side == "ppo") else name

            samples = scan(game, candidate, counts, both=i < n_discard)
            if i < n_replay:
                saved = {}
                if i < n_probe or i < n_riichi:
                    from experiments import mahjong_wu_scores as scores

                    if digest:
                        saved = scores.load(path, game, digest)
                        if not saved and audit_dir:
                            archive = audit_dir / name / (path.stem + ".npz")
                            saved = {
                                id(game["moves"][k]): row
                                for k, row in scores.archived(
                                    archive, path, digest
                                ).items()
                            }
                    if (
                        model is None
                        and load_model
                        and any(
                            candidate(game["moves"][k]["seat"]) == "WU"
                            and id(game["moves"][k]) not in saved
                            for k in samples
                        )
                    ):
                        model = load_model()
                        load_model = None
                        riichi.predict = model is not None
                replay(
                    game,
                    model if i < n_probe else None,
                    samples,
                    probes,
                    discards=discards if i < n_discard else None,
                    candidate=candidate,
                    riichi=riichi.observer(game, candidate, saved)
                    if i < n_riichi
                    else None,
                    saved=saved,
                    inspect_scores=i < n_probe,
                )
                if len(riichi.pending) >= 128:
                    riichi.flush(model)
        free.append(
            [
                [x - y for x, y in zip(a, b, strict=True)]
                for a, b in zip(snapshot(), before, strict=True)
            ]
        )
        if i < n_replay and (i + 1) % 8 == 0:
            print(f"{name}  패보 재생 {i + 1}/{n_replay}쌍", flush=True)
    for side, key in (("WU", "A"), (name, "B")):
        original = read("comparison.json")[key]
        if (counts[side]["hands"], counts[side]["dealt"]) != (
            original["hands"],
            original["deal_in"],
        ):
            raise ValueError("arena totals mismatch")
        if "agari" in original and counts[side]["wins"] != original["agari"]:
            raise ValueError("arena win count mismatch")
    show(name, counts, probes)
    result = {
        "counts": counts,
        "free_comparison": free_comparison(name, free),
        "probe": probes,
        "pairs": meta["pairs"],
        "probe_pairs": n_probe,
    }
    if n_discard:
        print(
            f"타패 분석  {n_discard}쌍  리치 후·강제 타패 제외  균등은 국면별 후보 패종 기준"
        )
        for side, stats in discards.items():
            tiles.show(side, stats)
        result.update(discard_pairs=n_discard, discards=discards)
    if n_riichi:
        riichi.flush(model)
        result["riichi"] = riichi.show(name, n_riichi)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="WU run or a completed duel directory"
    )
    p.add_argument("--opponents", nargs="+")
    p.add_argument(
        "--step",
        type=int,
        help="use a saved interim arena milestone instead of the final arena",
    )
    p.add_argument(
        "--probe-pairs",
        type=int,
        default=0,
        help="number of paired seeds to replay for each opponent",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--riichi",
        type=int,
        nargs="?",
        const=0,
        metavar="N",
        help="audit opposing open and closed threats on N paired seeds (default all)",
    )
    p.add_argument(
        "--discards",
        type=int,
        nargs="?",
        const=0,
        metavar="N",
        help="compare both players' discards on the first N paired seeds (default all)",
    )
    p.add_argument(
        "--audit", type=Path, help="Reuse matching arena-audit records for older games"
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if min(args.probe_pairs, args.discards or 0, args.riichi or 0) < 0:
        p.error("negative pair count")
    if args.report and args.report.exists():
        p.error(f"{args.report} already exists")
    report = {}
    parent = (
        args.out / "arena"
        if args.step is None
        else args.out / "arena-progress" / f"{args.step:04}"
    )
    duel = (args.out / "comparison.json").is_file()
    if duel:
        config = json.loads((args.out / "config.json").read_bytes())
        if not config.get("checkpoint") or config.get("candidate"):
            p.error("저장된 대결의 A가 WU 체크포인트여야 합니다.")
        if args.step is not None or args.opponents:
            p.error("단일 대결 폴더에서는 --step과 --opponents를 생략하세요.")
        opponents = [config["opponent"]]
    else:
        opponents = args.opponents or ["mahjax", "epsilon"]
    for name in opponents:
        folder = args.out if duel else parent / name
        if not (folder / "comparison.json").is_file():
            p.error(f"저장된 결과 없음  {folder / 'comparison.json'}")
        info = json.loads((folder / "comparison.json").read_bytes())["A"]

        def fallback(info=info, name=name):
            from experiments import mahjong_wu_review as review
            from experiments.mahjong_mixed import load

            paths = [(args.out if duel else parent) / "model.pt"]
            if info.get("path"):
                original = Path(info["path"])
                paths.extend([args.out / "models" / original.name, original])
            paths.extend(sorted((args.out / "review").glob("*/model.pt")))
            path = next(
                (
                    f
                    for f in paths
                    if f.is_file() and review.digest(f) == info["sha256"]
                ),
                None,
            )
            if path is None and args.probe_pairs:
                p.error(f"{name} 대결 당시의 model.pt가 필요합니다")
            if path is None:
                print(f"{name} 대결 당시 모델 없음  저장되지 않은 예측은 생략")
                return None
            return load(path).to(args.device).eval()

        report[name] = analyze(
            folder,
            name,
            pairs=args.probe_pairs,
            audit_dir=args.audit
            or args.out / ("audit" if args.step is None else f"audit-{args.step:04}"),
            load_model=fallback,
            discard_pairs=args.discards,
            riichi_pairs=args.riichi,
        )
        report[name]["step"] = args.step
        if args.probe_pairs or args.riichi is not None:
            report[name]["sha256"] = info["sha256"]
    if args.report:
        archive = json.dumps(report, ensure_ascii=False, allow_nan=False)
        with args.report.open("x") as f:
            print(archive, file=f)


if __name__ == "__main__":
    main()
