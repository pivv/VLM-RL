"""Exposure to opposing seats before and after committing to riichi."""

from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class Opportunity:
    first: bool
    ready: tuple
    ron: set
    reached: bool
    opened: bool
    open_ready: bool
    silent_ready: bool
    paid: bool
    direct: bool = False
    rivals: tuple = ()


def opportunity(t, v, tiles, first, paid):
    """Truth for all three opponents, including the tile WU could have declared on."""
    ready, ron = [], set()
    reached = opened = open_ready = silent_ready = False
    for j in range(3):
        other = (v.seat + j + 1) % 4
        seat = v.seats[other]
        exposed = any(m[0] != "ankan" for m in seat.melds)
        tenpai = bool(t.board.check_player_is_tenpai(other))
        ready.append(tenpai)
        reached |= bool(seat.reached)
        opened |= exposed
        open_ready |= exposed and tenpai
        silent_ready |= tenpai and not exposed and not seat.reached
        player = t.board.players[other]
        if tenpai and not (player.is_furiten or player.is_temp_furiten):
            for tile in tiles:
                if t.board.compute_agari_availables(other, v.seat, tile, "ron"):
                    ron.add((j, tile))
    return Opportunity(
        first, tuple(ready), ron, reached, opened, open_ready, silent_ready, paid
    )


def rate(value, n):
    return f"{value / n:.2%}" if n else "-"


def threat(v):
    others = [seat for i, seat in enumerate(v.seats) if i != v.seat]
    if any(seat.reached for seat in others):
        return "reach"
    if any(m[0] != "ankan" for seat in others for m in seat.melds):
        return "open"
    return "closed"


def record_choice(counts, view, choice):
    """Main-game choices only. A pass on riichi can still break tenpai."""
    if choice.kind == "riichi":
        arm = "declare"
    elif choice.kind == "discard" and any(
        c.kind == "riichi" and c.tiles == choice.tiles for c in view.choices
    ):
        arm = "hold"
    else:
        arm = "other"
    prefix = f"riichi.choice.{threat(view)}.{arm}."
    counts[prefix + "offers"] += 1
    return prefix


class RiichiAudit:
    def __init__(self, *, predict=True):
        self.predict = predict
        self.exposure = defaultdict(Counter)
        self.decisions = defaultdict(Counter)
        self.forecasts = defaultdict(Counter)
        self.offers = defaultdict(Counter)
        self.gate = defaultdict(Counter)
        self.continuations = defaultdict(Counter)
        self.rival_scores = defaultdict(list)
        self.pending = []
        self.sources = Counter()

    def observer(self, data, owner, saved=None):
        seen = set()
        last = {
            m["deal"]: m for m in data["moves"] if m["action"][0] not in ("pass", "ron")
        }

        def inspect(t, row):
            kind = row["action"][0]
            if kind not in ("discard", "riichi"):
                return
            v = t.observation
            s = v.seat
            side = owner(s)
            tile = row["action"][1]
            declared = kind == "riichi"
            source = (
                "declare" if declared else "locked" if v.seats[s].reached else "free"
            )
            if source == "free" and row["forced"]:
                return
            tiles = {c.tiles[0] for c in v.choices if c.kind == "riichi"}
            can_declare = declared or (source == "free" and tile in tiles)
            deal = row["deal"]
            winners = {
                w["seat"]
                for w in data["match"]["rounds"][deal]["wins"]
                if w.get("from") == s
            }
            final = last[deal] is row
            targets = []
            for j in range(3):
                other = (s + j + 1) % 4
                if owner(other) == side:
                    continue
                seat = v.seats[other]
                opened = any(m[0] != "ankan" for m in seat.melds)
                tenpai = bool(t.board.check_player_is_tenpai(other))
                style = "riichi" if seat.reached else "open" if opened else "closed"
                hit = final and other in winners
                player = t.board.players[other]
                legal = bool(
                    tenpai
                    and not (player.is_furiten or player.is_temp_furiten)
                    and t.board.compute_agari_availables(other, s, tile, "ron")
                )
                c = self.exposure[f"{side}.{source}"]
                c["total"] += 1
                c[style + ".n"] += 1
                c[style + ".ready"] += int(tenpai)
                c[style + ".legal"] += int(legal)
                c[style + ".hit"] += int(hit)
                if can_declare and opened:
                    targets.append(
                        (
                            j,
                            other,
                            tenpai,
                            legal,
                            hit,
                            declared and not final and other in winners,
                        )
                    )
            if can_declare:
                c = self.decisions[side]
                key = "open" if targets else "other"
                c[key + ".n"] += 1
                c[key + ".declare"] += int(declared)
            if tiles and source != "locked":
                first = (deal, s) not in seen
                seen.add((deal, s))
                choice = (
                    "declare" if declared else "hold" if can_declare else "different"
                )
                c = self.offers[side]
                c["n"] += 1
                c[choice] += 1
                if first:
                    c["first"] += 1
                    c["first_declare"] += int(declared)
                if first and can_declare:
                    # One decision per seat/hand. A hold can still declare later.
                    result = data["match"]["rounds"][deal]
                    paid = bool(winners)
                    won = any(w["seat"] == s for w in result["wins"])
                    for group in ("all", threat(v)):
                        self.continuations[f"{side}.{group}.{choice}"].update(
                            n=1,
                            direct=int(final and paid),
                            later=int(not final and paid),
                            win=int(won),
                            delta=result["delta"][s],
                        )
                if side == "WU":
                    reading = (saved or {}).get(id(row))
                    if reading is None and not self.predict:
                        self.sources["missing"] += 1
                        return
                    event = opportunity(t, v, tiles, first, bool(winners))
                    event.direct = final and bool(winners)
                    event.rivals = tuple(
                        j for j in range(3) if owner((s + j + 1) % 4) != side
                    )
                    if reading is not None:
                        self.sources["saved"] += 1
                        self.assess(
                            v,
                            tile,
                            choice,
                            targets,
                            event,
                            reading.prob,
                            reading.logits,
                        )
                    else:
                        self.sources["recomputed"] += 1
                        self.pending.append((v, tile, choice, targets, event))

        return inspect

    def flush(self, model):
        if not self.pending:
            return
        import torch

        from vlm_rl.envs.mahjong import wt_batch

        with torch.inference_mode(), wt_batch.feature_backend("cpu"):
            rows = wt_batch.encode_batch(model, [v for v, *_ in self.pending])
            logits, _, pred, *_ = model(
                model._inputs(rows), actor_only=True, predictions=True
            )
            p = pred[..., :49].float().sigmoid().cpu().numpy()
            scores = (
                logits.float().cpu()
                if getattr(model, "decision_tokens", False)
                else [None] * len(self.pending)
            )
        for (v, tile, key, targets, event), prob, score in zip(
            self.pending, p, scores, strict=True
        ):
            self.assess(v, tile, key, targets, event, prob, score)
        self.pending.clear()

    def assess(self, v, tile, key, targets, event, prob, score):
        from vlm_rl.envs.mahjong.safety import face_safety

        slot = v.hand.index(tile)
        safe = face_safety(v)
        if score is not None:
            self.record_gate(v, key == "declare", event, score, prob, safe)
        for j, other, ready, legal, hit, later in targets:
            pt = float(prob[j, 0])
            pr = 0.0 if safe[other, tile // 4] else pt * float(prob[j, 35 + slot])
            self.forecasts[key].update(
                n=1,
                ready=int(ready),
                predicted=pt,
                brier=(pt - ready) ** 2,
                legal=int(legal),
                ron=pr,
                hit=int(hit),
                later=int(later),
                later_ready=int(later and ready),
                low=int(pt < 0.3),
                low_p=pt if pt < 0.3 else 0,
                low_ready=int(pt < 0.3 and ready),
            )

    def record_gate(self, v, declared, event, logits, pred, safe):
        """One observation per opportunity. Choose the declaration cut even on holds."""
        from vlm_rl.envs.mahjong import placement

        weights = logits[: len(v.choices)].softmax(-1).tolist()
        options = [i for i, c in enumerate(v.choices) if c.kind == "riichi"]
        mass = sum(weights[i] for i in options)
        hold = sum(w for i, w in enumerate(weights) if i not in options)
        matched = int(declared == (mass > hold))
        top = max(options, key=weights.__getitem__)
        tile = v.choices[top].tiles[0]
        p = v.hand.index(tile)
        # Each forecast is checked against its own most threatening seat.
        ready = max(range(3), key=lambda j: pred[j, 0])
        pt = float(pred[ready, 0])
        risks = [
            0.0
            if safe[(v.seat + j + 1) % 4, tile // 4]
            else float(pred[j, 0] * pred[j, 35 + p])
            for j in range(3)
        ]
        target = max(range(3), key=risks.__getitem__)
        pr = risks[target]
        if event.first:
            # Use observable seat groups, not just the highest forecast or the
            # seats subsequently revealed to have been ready.
            for j in event.rivals:
                seat_id = (v.seat + j + 1) % 4
                seat = v.seats[seat_id]
                opened = any(m[0] != "ankan" for m in seat.melds)
                style = "riichi" if seat.reached else "open" if opened else "closed"
                if not seat.reached:
                    self.rival_scores[style, "ready"].append(
                        (event.ready[j], float(pred[j, 0]))
                    )
                if not safe[seat_id, tile // 4]:
                    self.rival_scores[style, "ron"].append(
                        ((j, tile) in event.ron, risks[j])
                    )
        groups = ["전체", "상대 리치" if event.reached else "리치 없음"]
        if event.first:
            groups.append("국별 첫 기회")
        if not event.reached:
            groups.append("부로 있음" if event.opened else "전원 멘젠")
            if event.open_ready:
                groups.append("부로 텐파이")
            if event.silent_ready:
                groups.append("다마 텐파이")
            if not any(event.ready):
                groups.append("전원 노텐")
            groups.append(
                "텐파이 <30%"
                if pt < 0.3
                else "텐파이 30~70%"
                if pt < 0.7
                else "텐파이 ≥70%"
            )
        groups.append(
            "선언패 론 <2%"
            if pr < 0.02
            else "선언패 론 2~5%"
            if pr < 0.05
            else "선언패 론 ≥5%"
        )
        if v.round_index in (6, 7):
            rank = placement.index(v.scores, v.seat, (v.dealer - v.round_index) % 4)
            groups.append(f"남{v.round_index - 3}국 {rank + 1}위")
        for key in groups:
            self.gate[key].update(
                n=1,
                declared=int(declared),
                p=mass,
                matched=matched,
                close=int(declared and 0.5 <= mass < 0.6),
                strong=int(declared and mass >= 0.8),
                paid=int(declared and event.paid),
                direct=int(declared and event.direct),
                later=int(declared and event.paid and not event.direct),
                ready_pred=pt,
                ready=int(event.ready[ready]),
                ready_brier=(pt - event.ready[ready]) ** 2,
                ron_pred=pr,
                ron=int((target, tile) in event.ron),
                ron_brier=(pr - int((target, tile) in event.ron)) ** 2,
            )

    def show_rivals(self, name):
        from experiments.mahjong_opponent_probe import binary_metrics

        result = {}
        for (style, task), rows in sorted(self.rival_scores.items()):
            y, p = zip(*rows, strict=True)
            m = binary_metrics(y, p)
            m["mean"] = sum(p) / len(p)
            result[style + "." + task] = m
            label = {"riichi": "리치", "open": "부로", "closed": "미리치 멘젠"}[style]
            what = "텐파이" if task == "ready" else "미확인 선언패 론 가능"
            auc = f"{m['auc']:.3f}" if "auc" in m else "-"
            print(
                f"외부 예측  {name} {label} {what}  {m['positive']}/{len(p)}  "
                f"예측 {m['mean']:.2%}  실제 {m['positive'] / len(p):.2%}  "
                f"AUC {auc}  Brier {m['brier']:.4f}"
            )
        return result

    def show_gate(self, name):
        from experiments.mahjong_wu_display import cells

        if not self.gate:
            return
        total = self.gate["전체"]
        print(
            f"WU 리치 판단  {name}  선언 여부 재현 {total['matched']:,}/{total['n']:,}  "
            "세 상대 모두 포함  보류해도 최우선 선언패를 평가"
        )
        print(
            "조건                 기회  평균P   선언율  50~60%   ≥80%  직후  이후/통과  텐파이 예측/실제  론 예측/실제"
        )
        order = (
            "전체",
            "국별 첫 기회",
            "상대 리치",
            "리치 없음",
            "부로 있음",
            "전원 멘젠",
            "부로 텐파이",
            "다마 텐파이",
            "전원 노텐",
            "텐파이 <30%",
            "텐파이 30~70%",
            "텐파이 ≥70%",
            "선언패 론 <2%",
            "선언패 론 2~5%",
            "선언패 론 ≥5%",
        )
        for key in (*order, *sorted(self.gate.keys() - set(order))):
            if key not in self.gate:
                continue
            c = self.gate[key]
            n, d = c["n"], c["declared"]
            print(
                f"{key}{' ' * (18 - cells(key))} {n:5,} {c['p'] / n:6.1%} {d / n:7.1%} "
                f"{c['close']:6,} {c['strong']:6,} {c['direct']:4,} {c['later']:4,}/{d - c['direct']:<4,}  "
                f"{c['ready_pred'] / n:6.1%}/{c['ready'] / n:5.1%}   "
                f"{c['ron_pred'] / n:6.2%}/{c['ron'] / n:6.2%}"
            )
        print(
            "평균P는 선언 확률. 확률 구간은 실제 선언 건수. 직후는 선언패 방총 건수. 이후는 선언패 방총을 제외한 선언 중 이후 방총. 텐파이·론은 각각 예측 최고 한 자리 대조."
        )
        print(
            "부로·멘젠·텐파이 조건은 상대 리치 없는 타패. 조건 간 중복 및 같은 국 반복 포함. 상대 위협의 인과 효과는 미측정."
        )

    def show(self, name, pairs):
        print(
            f"리치 점검  {name} {pairs}쌍  다른 모델 좌석만 집계  타패×상대 좌석 기준"
        )
        for side in ("WU", name):
            o = self.offers[side]
            if o["n"]:
                print(
                    f"{side} 전체 리치 기회  선언 {o['declare']}/{o['n']} ({rate(o['declare'], o['n'])})  "
                    f"같은 패 보류 {o['hold']}  다른 타패 {o['different']}  "
                    f"국별 첫 기회 선언 {o['first_declare']}/{o['first']} ({rate(o['first_declare'], o['first'])})"
                )
            c = self.decisions[side]
            print(
                f"{side} 같은 패 리치 가능 시 선언  상대 부로 있음 "
                f"{c['open.declare']}/{c['open.n']} ({rate(c['open.declare'], c['open.n'])})  "
                f"없음 {c['other.declare']}/{c['other.n']} ({rate(c['other.declare'], c['other.n'])})"
            )
            for source, label in (
                ("free", "자유 선택"),
                ("declare", "선언패"),
                ("locked", "리치 후"),
            ):
                c = self.exposure[f"{side}.{source}"]
                print(
                    f"{side} {label}  상대 관측 {c['total']:,}회  멘젠 텐파이 중 미리치 "
                    f"{c['closed.ready']}/{c['riichi.ready'] + c['closed.ready']}  "
                    "텐파이/론 가능/실방총  "
                    + "  ".join(
                        f"{text} {c[key + '.ready']}/{c[key + '.legal']}/{c[key + '.hit']} "
                        f"({rate(c[key + '.legal'], c[key + '.ready'])})"
                        for key, text in (
                            ("riichi", "리치"),
                            ("closed", "다마"),
                            ("open", "부로"),
                        )
                    )
                )
        for key, label in (("declare", "선언"), ("hold", "보류")):
            c = self.forecasts[key]
            n = c["n"]
            if not n:
                continue
            print(
                f"WU {label} 당시 부로 상대 {n}건  텐파이 예측/실제 "
                f"{rate(c['predicted'], n)}/{rate(c['ready'], n)}  Brier {c['brier'] / n:.4f}  "
                f"30% 미만 {c['low']}건 {rate(c['low_p'], c['low'])}/{rate(c['low_ready'], c['low'])}  "
                f"해당 패 론 가능 예측/실제 {rate(c['ron'], n)}/{rate(c['legal'], n)} ({c['legal']}건)"
            )
            if key == "declare":
                print(
                    f"선언 당시 부로 상대에게 방총  선언패 {c['hit']}건  이후 {c['later']}건  "
                    f"이후 방총 중 선언 당시 텐파이 {c['later_ready']}건  당시 노텐 {c['later'] - c['later_ready']}건"
                )
        print(
            "유형별 괄호는 텐파이 관측 중 론 가능률. 다마는 미리치 멘젠 텐파이로 역 없음도 포함. 즉시 론 예측과 이후 방총은 별도."
        )
        print(
            f"WU 리치 예측  저장값 {self.sources['saved']:,}  재추론 {self.sources['recomputed']:,}  미측정 {self.sources['missing']:,}"
        )
        print(
            "국별 첫 리치 기회  실제 타패로 선언 가능한 경우  이후 방총은 첫 타패 방총 제외"
        )
        print(
            "모델      상대 상태   선택   기회   즉시방총   이후방총/통과    이후율   화료율   국당점수"
        )
        for side in ("WU", name):
            for group, label in (
                ("all", "전체"),
                ("reach", "리치"),
                ("open", "부로"),
                ("closed", "멘젠"),
            ):
                for key, choice in (("declare", "선언"), ("hold", "보류")):
                    c = self.continuations.get(f"{side}.{group}.{key}")
                    if not c:
                        continue
                    n, passed = c["n"], c["n"] - c["direct"]
                    print(
                        f"{side:<9} {label}        {choice} {n:6,} {c['direct']:8,} "
                        f"{c['later']:6,}/{passed:<5,} {rate(c['later'], passed):>8} "
                        f"{c['win'] / n:8.1%} {c['delta'] / n:+8,.0f}"
                    )
        print(
            "상대 리치를 우선 분류. 보류 후 재선언 포함. 서로 다른 실전 국면이라 선언 효과를 직접 추정할 수 없음."
        )
        self.show_gate(name)
        if self.rival_scores:
            print(
                "국별 WU 첫 리치 기회 × 외부 상대 자리. 보류해도 최우선 선언패 기준. 론은 해당 자리 안전패 제외."
            )
        return {
            "rival_scores": self.show_rivals(name),
            "continuations": self.continuations,
            "prediction_sources": self.sources,
            "pairs": pairs,
            "predictor": bool(self.predict or self.sources["saved"]),
            "exposure": self.exposure,
            "decisions": self.decisions,
            "opportunities": self.offers,
            "gate": self.gate,
            "forecasts": self.forecasts,
        }
