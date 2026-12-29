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


class RiichiAudit:
    def __init__(self, *, predict=True):
        self.predict = predict
        self.exposure = defaultdict(Counter)
        self.decisions = defaultdict(Counter)
        self.forecasts = defaultdict(Counter)
        self.offers = defaultdict(Counter)
        self.gate = defaultdict(Counter)
        self.pending = []

    def observer(self, data, owner):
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
                if side == "WU" and self.predict:
                    event = opportunity(t, v, tiles, first, bool(winners))
                    self.pending.append((v, tile, choice, targets, event))

        return inspect

    def flush(self, model):
        if not self.pending:
            return
        import torch

        from vlm_rl.envs.mahjong import wt_batch
        from vlm_rl.envs.mahjong.safety import face_safety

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
        self.pending.clear()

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
                ready_pred=pt,
                ready=int(event.ready[ready]),
                ready_brier=(pt - event.ready[ready]) ** 2,
                ron_pred=pr,
                ron=int((target, tile) in event.ron),
                ron_brier=(pr - int((target, tile) in event.ron)) ** 2,
            )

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
            "조건                 기회  평균P   선언율  50~60%   ≥80%  방총/선언  텐파이 예측/실제  론 예측/실제"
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
                f"{c['close']:6,} {c['strong']:6,} {c['paid']:4,}/{d:<4,}  "
                f"{c['ready_pred'] / n:6.1%}/{c['ready'] / n:5.1%}   "
                f"{c['ron_pred'] / n:6.2%}/{c['ron'] / n:6.2%}"
            )
        print(
            "평균P는 선언 확률. 확률 구간은 실제 선언 건수. 방총은 선언패와 이후 포함. 텐파이·론은 각각 예측 최고 한 자리 대조."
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
        self.show_gate(name)
        return {
            "pairs": pairs,
            "predictor": self.predict,
            "exposure": self.exposure,
            "decisions": self.decisions,
            "opportunities": self.offers,
            "gate": self.gate,
            "forecasts": self.forecasts,
        }
