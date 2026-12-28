"""Read verified paired arena records. Optionally replay WU's own discard decisions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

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


def scan(data, candidate, counts):
    """Return the WU decisions to replay. Group multiple winners by source event."""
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
            state = (
                "kan"
                if kind in ("chakan", "ankan")
                else "locked"
                if s in ready
                else "declare"
                if kind == "riichi"
                else "forced"
                if row["forced"]
                else "choice"
            )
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
                c[f"{style}.{state}"] += 1
                c["with_threat" if threats else "no_threat"] += 1
                if threats and not any(w["seat"] in ready for w in wins):
                    c["other_winner"] += 1
            if side == "WU" and state in ("choice", "declare") and not row["forced"]:
                samples[i] = (
                    ready - {s},
                    style if hit else None,
                    [w["seat"] for w in wins] if hit else [],
                )
            if kind == "riichi":
                ready.add(s)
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


def replay(data, model, selected, stats):
    from experiments.mahjong_pairs import play_match
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import opponents

    wanted = {id(data["moves"][i]): info for i, info in selected.items()}
    cases = []

    def inspect(t, row):
        if id(row) not in wanted:
            return
        obs = t.observation
        if obs.choices[0].kind != "discard":
            return
        # Pre-discard legal ron labels include furiten and yaku checks.
        target = opponents.discard_targets(t.board, obs)
        cases.append((row, obs, target, *wanted[id(row)]))
        if len(cases) == 256:
            probe(model, cases, stats)
            cases.clear()

    seed = data["match"]["seed"]
    game = play_match(
        Table((), seed, 169), seed, 0, data["moves"], None, None, inspect_move=inspect
    )
    if game["scores"] != data["match"]["scores"]:
        raise ValueError("replay settlement mismatch")
    if cases:
        probe(model, cases, stats)


def probe(model, cases, stats):
    import torch

    from experiments.mahjong_vs_sl import choose_greedy
    from vlm_rl.envs.mahjong import wt_batch
    from vlm_rl.envs.mahjong.safety import face_safety

    with torch.inference_mode():
        with wt_batch.feature_backend("cpu"):
            encoded = wt_batch.encode_batch(model, [c[1] for c in cases])
            inputs = model._inputs(encoded)
            logits, _, pred, *_ = model(inputs, actor_only=True, predictions=True)
        p = pred[..., :49].float().sigmoid().cpu().numpy()
        logits = logits.float().cpu()
    for i, (row, obs, target, threats, style, winners) in enumerate(cases):
        enc = encoded[i]
        # Group duplicate copies and red fives for legality, not score.
        slots = {}
        for move in obs.choices:
            if move.kind == "discard":
                tile = move.tiles[0]
                slots.setdefault(tile // 4, obs.hand.index(tile))
        if not slots:
            continue
        actual = row["action"][1] // 4
        if threats:
            known = face_safety(obs)[list(threats)].all(0)
            group = "safe" if any(known[f] for f in slots) else "no_safe"
        else:
            group = "quiet"
        c = stats[group]
        c["replayed"] += 1
        c["matched"] += (
            choose_greedy(obs.choices, logits[i, : len(obs.choices)], model)
            == row["index"]
        )
        if len(slots) < 2:
            c["single"] += 1
            continue
        # The rank is based on all three seats, as in the training selector.
        risks = {
            f: float((p[i, :, 0] * p[i, :, 35 + j] * (enc.safety[j] == 0)).sum())
            for f, j in slots.items()
        }
        legal = {f: bool((target[:, 35 + j] == 1).any()) for f, j in slots.items()}
        shape = {f: enc.shape[j, 0] for f, j in slots.items()}
        record_rank(c, risks, legal, shape, actual, bool(style))
        if style:
            c["loss_" + style] += 1
            for winner in winners:
                j = (winner - obs.seat - 1) % 4
                pos = slots[actual]
                c["winners"] += 1
                c["ready_sum"] += float(p[i, j, 0])
                c["ready_miss"] += int(p[i, j, 0] < 0.5)
                c["risk_sum"] += (
                    0 if enc.safety[pos, j] else float(p[i, j, 0] * p[i, j, 35 + pos])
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
    print(f"\n{name}  방총자 기준  복수 론은 한 건  실점은 합산")
    for side, c in counts.items():
        n = c["dealt"]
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
                f"{label} {c[f'hits.{state}']}/{c[f'offers.{state}']}"
                for state, label in SOURCES.items()
                if c[f"offers.{state}"]
            )
        )
    if probes:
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


def analyze(folder, name, model=None, pairs=0):
    def read(file):
        return json.loads((folder / file).read_text())

    meta = read("paired.json")
    bot = read("config.json")["opponent"]
    counts = {"WU": Counter(), name: Counter()}
    probes = defaultdict(Counter)
    for i, item in enumerate(meta["seeds"]):
        for side in ("ppo", bot):
            game = read(f"{item['seed']}-{side}.json")
            focal = item["focal"]
            if game["match"]["focal"] != focal or game["match"]["seed"] != item["seed"]:
                raise ValueError("paired seed or focal seat mismatch")
            samples = scan(
                game,
                lambda seat, focal=focal, side=side: (
                    "WU" if (seat == focal) == (side == "ppo") else name
                ),
                counts,
            )
            if model is not None and i < pairs:
                replay(game, model, samples, probes)
        if model is not None and i < pairs and (i + 1) % 8 == 0:
            print(
                f"{name}  예측기 대조 {i + 1}/{min(pairs, meta['pairs'])}쌍", flush=True
            )
    for side, key in (("WU", "A"), (name, "B")):
        original = read("comparison.json")[key]
        if (counts[side]["hands"], counts[side]["dealt"]) != (
            original["hands"],
            original["deal_in"],
        ):
            raise ValueError("arena totals mismatch")
    show(name, counts, probes)
    return {
        "counts": counts,
        "probe": probes,
        "pairs": meta["pairs"],
        "probe_pairs": min(pairs, meta["pairs"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opponents", nargs="+", default=["mahjax", "epsilon"])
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
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.probe_pairs < 0:
        p.error("negative pair count")
    if args.report and args.report.exists():
        p.error(f"{args.report} already exists")
    report = {}
    parent = (
        args.out / "arena"
        if args.step is None
        else args.out / "arena-progress" / f"{args.step:04}"
    )
    for name in args.opponents:
        folder = parent / name
        if not (folder / "comparison.json").is_file():
            p.error(f"저장된 결과 없음  {folder / 'comparison.json'}")
        model = None
        if args.probe_pairs:
            from experiments import mahjong_wu_review as review
            from experiments.mahjong_mixed import load

            info = review.read(folder / "comparison.json")["A"]
            paths = [
                args.out / "models" / Path(info["path"]).name,
                Path(info["path"]),
                *sorted((args.out / "review").glob("*/model.pt")),
            ]
            path = next(
                (
                    f
                    for f in paths
                    if f.is_file() and review.digest(f) == info["sha256"]
                ),
                None,
            )
            if path is None:
                p.error(f"{name} 대결 당시의 model.pt가 필요합니다")
            model = load(path).to(args.device)
        report[name] = analyze(folder, name, model, args.probe_pairs)
        report[name]["step"] = args.step
        if model is not None:
            report[name]["sha256"] = info["sha256"]
    if args.report:
        archive = json.dumps(report, ensure_ascii=False, allow_nan=False)
        with args.report.open("x") as f:
            print(archive, file=f)


if __name__ == "__main__":
    main()
