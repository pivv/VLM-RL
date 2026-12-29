"""Exposure to opposing seats before and after committing to riichi."""

from collections import Counter, defaultdict


def rate(value, n):
    return f"{value / n:.2%}" if n else "-"


class RiichiAudit:
    def __init__(self, *, predict=True):
        self.predict = predict
        self.exposure = defaultdict(Counter)
        self.decisions = defaultdict(Counter)
        self.forecasts = defaultdict(Counter)
        self.pending = []

    def observer(self, data, owner):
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
            can_declare = declared or (
                source == "free"
                and any(c.kind == "riichi" and c.tiles[0] == tile for c in v.choices)
            )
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
                if targets and side == "WU" and self.predict:
                    self.pending.append(
                        (v, tile, "declare" if declared else "hold", targets)
                    )

        return inspect

    def flush(self, model):
        if not self.pending:
            return
        import torch

        from vlm_rl.envs.mahjong import wt_batch
        from vlm_rl.envs.mahjong.safety import face_safety

        with torch.inference_mode(), wt_batch.feature_backend("cpu"):
            rows = wt_batch.encode_batch(model, [v for v, *_ in self.pending])
            _, _, pred, *_ = model(
                model._inputs(rows), actor_only=True, predictions=True
            )
            p = pred[..., :49].float().sigmoid().cpu().numpy()
        for (v, tile, key, targets), prob in zip(self.pending, p, strict=True):
            slot = v.hand.index(tile)
            safe = face_safety(v)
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

    def show(self, name, pairs):
        print(
            f"리치 점검  {name} {pairs}쌍  다른 모델 좌석만 집계  타패×상대 좌석 기준"
        )
        for side in ("WU", name):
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
        return {
            "pairs": pairs,
            "predictor": self.predict,
            "exposure": self.exposure,
            "decisions": self.decisions,
            "forecasts": self.forecasts,
        }
