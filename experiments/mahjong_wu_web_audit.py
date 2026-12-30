"""Compare WU and the web AI on the same external seats before WU discards."""

import argparse
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from experiments import mahjong_arena as arena
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_audit_diagnosis as diagnosis
from experiments import mahjong_wu_backfill as backfill
from experiments import mahjong_wu_evaluation as evaluation
from experiments import mahjong_wu_review as review
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import wt_batch
from vlm_rl.envs.mahjong.opponents import discard_targets
from vlm_rl.envs.mahjong.safety import face_safety

EXTERNAL = ("mahjax", "epsilon", "miai-c")


class Web:
    """Thrown 0 is independent per seat. Batch only rows with identical padding."""

    def __init__(self, device, batch):
        self.device = device
        self.batch = batch
        self.digest = review.digest(diagnosis.web_checkpoint())
        self.bot = None

    def inputs(self, table, offsets):
        if self.bot is None:
            self.bot = diagnosis.load_web(self.device)
            # Assemble the public inputs on CPU and transfer once per batch.
            self.bot.device = "cpu"
        xs, last, *_ = self.bot.thrown_inputs(table.turn, table.board)
        return tuple(x[offsets] for x in (*xs, last))

    def predict(self, items):
        groups = defaultdict(list)
        for i, xs in enumerate(items):
            groups[tuple(x.shape[1:] for x in xs)].append(i)
        result = [None] * len(items)
        for group in groups.values():
            for start in range(0, len(group), self.batch):
                ids = group[start : start + self.batch]
                *args, mask = (
                    torch.cat(col).to(self.device)
                    for col in zip(*(items[i] for i in ids), strict=True)
                )
                _, _, ready, wait, *_ = self.bot.netThrown0(*args)
                logits = torch.cat((ready.unsqueeze(-1), wait), -1)
                values = logits[mask].sigmoid().cpu().numpy()
                offset = 0
                for i in ids:
                    n = len(items[i][-1])
                    result[i] = values[offset : offset + n]
                    offset += n
                if len(values) != offset:
                    raise ValueError("웹 AI 상대별 최종 버림패 위치 불일치")
        return np.concatenate(result)


def rival_offsets(seat, focal, solo):
    """Relative seats 1..3. 'solo' means that the focal seat is the only WU."""
    if (seat == focal) != solo:
        return []
    return [j for j in (1, 2, 3) if (((seat + j) % 4 == focal) != solo)]


def labels(table, tile, offsets):
    v = table.observation
    others = [(v.seat + j) % 4 for j in offsets]
    safe = face_safety(v)
    threats = [i for i, s in enumerate(v.seats) if i != v.seat and s.reached]
    no_safe = bool(threats) and not any(
        safe[threats, c.tiles[0] // 4].all() for c in v.choices if c.kind == "discard"
    )
    # Use training's exact legal-copy mask, retaining red and ordinary fives.
    y = discard_targets(table.board, v, points=True)[np.array(offsets) - 1, :49]
    faces = [t // 4 for t in v.hand]
    return {
        "truth": y,
        "safe": safe[others].astype(bool),
        "reached": [v.seats[i].reached for i in others],
        "opened": [any(m[0] != "ankan" for m in v.seats[i].melds) for i in others],
        "no_safe": [no_safe] * len(others),
        "faces": [faces + [0] * (14 - len(faces))] * len(others),
        "chosen": [v.hand.index(tile)] * len(others),
    }


def measure(record, web, checkpoint, digest, batch):
    jobs, features, targets, selected = [], [], defaultdict(list), []
    moves = {id(r): i for i, r in enumerate(record.data["moves"])}

    def inspect(table, row):
        offsets = rival_offsets(row["seat"], record.item["focal"], record.solo)
        if not offsets or row["forced"]:
            return
        choice = table.choices[row["index"]]
        if choice.kind not in ("discard", "riichi"):
            return
        v = table.observation
        if v.seats[v.seat].reached:
            return
        i = moves[id(row)]
        if i not in record.readings:
            jobs.append((record, i, v))
        selected.append((i, np.array(offsets) - 1))
        features.append(web.inputs(table, offsets))
        for key, values in labels(table, choice.tiles[0], offsets).items():
            targets[key].append(values)

    arena.simulate(
        (),
        record.item["seed"],
        record.item["focal"],
        record.data,
        None,
        inspect_move=inspect,
    )
    if not selected:
        raise ValueError(f"WU 선택 타패 없음  {record.path}")
    if jobs:
        model = checkpoint.get(record.path.parent, digest)
        if model is None:
            raise ValueError(
                f"{record.path.name}  저장 예측 누락 {len(jobs)}타  당시 WU 모델을 --model 로 지정하세요"
            )
        backfill._infer(jobs, model, batch)
        record.readings.update(record.fresh)
    result = {k: np.concatenate(v) for k, v in targets.items()}
    result["wu"] = np.concatenate([record.readings[i].prob[js] for i, js in selected])
    result["web"] = web.predict(features)
    return result, len(selected), len(jobs)


def cached_game(record, web, checkpoint, digest, batch, folder, refresh):
    path = folder / (record.path.stem + ".npz")
    key = {
        "version": 1,
        "game": review.digest(record.path),
        "wu": digest,
        "web": web.digest,
        "solo": record.solo,
        "focal": record.item["focal"],
    }
    if not refresh and path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if audit.read(z, "meta") == key:
                return (
                    {k: z[k] for k in z.files if k not in ("meta", "cuts")},
                    int(z["cuts"]),
                    0,
                    True,
                )
    data, cuts, inferred = measure(record, web, checkpoint, digest, batch)
    if not all(np.isfinite(data[k]).all() for k in ("wu", "web")):
        raise ValueError(f"유효하지 않은 예측  {record.path}")
    audit.pack(path, meta=audit.encoded(key), cuts=cuts, **data)
    return data, cuts, inferred, False


def interval(draws):
    valid = draws[np.isfinite(draws)]
    return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None


def auc_matrix(y, scores, seed, count):
    """Positive-by-negative seed blocks, including ties and cross-seed pairs."""
    positive = y == 1
    p = scores[positive]
    result = np.empty((count, count))
    neg = scores[~positive]
    idx = seed[~positive]
    owners = seed[positive]
    for j in range(count):
        q = np.sort(neg[idx == j])
        wins = np.searchsorted(q, p, "left") + np.searchsorted(q, p, "right")
        result[:, j] = np.bincount(owners, wins * 0.5, minlength=count)
    return result


def binary(y, wu, web, seeds, draws, *, proxy=False):
    """One pooled AUC. Resample the two lineups of each starting seed together."""
    n = len(y)
    count = draws.shape[1]
    pos = int(y.sum())
    stats = {"n": n, "positive": pos, "proxy": proxy}
    aucs = []
    for name, p in (("wu", wu), ("web", web)):
        values = stats[name] = {"auc": None}
        if 0 < pos < n:
            matrix = auc_matrix(y, p, seeds, count)
            values["auc"] = float(matrix.sum() / (pos * (n - pos)))
            aucs.append(matrix)
        if not proxy:
            values.update(
                mean=float(p.mean(dtype=float)),
                brier=float(np.mean((p - y) ** 2, dtype=float)),
            )
    if aucs:
        stats["auc_delta"] = stats["wu"]["auc"] - stats["web"]["auc"]
        if count >= 2:
            pn = draws @ np.bincount(seeds[y == 1], minlength=count)
            nn = draws @ np.bincount(seeds[y == 0], minlength=count)
            valid = (pn > 0) & (nn > 0)
            weights = draws[valid]
            delta = ((weights @ (aucs[0] - aucs[1])) * weights).sum(axis=1)
            stats["auc_ci"] = interval(delta / (pn[valid] * nn[valid]))
    if not proxy:
        stats["brier_delta"] = stats["web"]["brier"] - stats["wu"]["brier"]
        if count >= 2:
            delta = np.bincount(seeds, (web - y) ** 2 - (wu - y) ** 2, minlength=count)
            totals = draws @ np.bincount(seeds, minlength=count)
            ok = totals > 0
            stats["brier_ci"] = interval((draws[ok] @ delta) / totals[ok])
    return stats


def hand_rank(y, p):
    """Each hand with both possible ron and escape tiles contributes one AUC."""
    rows, hits, misses = np.nonzero((y[:, :, None] == 1) & (y[:, None, :] == 0))
    a, b = p[rows, hits], p[rows, misses]
    n = np.bincount(rows, minlength=len(y))
    return np.bincount(rows, (a > b) + 0.5 * (a == b), minlength=len(y)) / np.maximum(
        n, 1
    )


def summarize(x, seed):
    unique, seeds = np.unique(seed, return_inverse=True)
    n = len(unique)
    draws = np.random.default_rng(1222).multinomial(n, np.full(n, 1 / n), size=2000)
    result = {}
    truth, wu, web = x["truth"], x["wu"], x["web"]
    reached, safe, faces = x["reached"], x["safe"], x["faces"]
    ready = truth[:, 0] == 1
    hand = truth[:, 35:49]
    ron = wu[:, 35:49]

    def at_hand(a):
        return np.take_along_axis(a, faces, axis=1)

    def add(key, mask, y, a, b, *, proxy=False):
        if mask.any():
            group = seeds[np.nonzero(mask)[0]]
            result[key] = binary(y[mask], a[mask], b[mask], group, draws, proxy=proxy)

    for name, mask in (
        ("tenpai", ~reached),
        ("closed", ~reached & ~x["opened"]),
        ("open", ~reached & x["opened"]),
    ):
        add(name, mask, truth[:, 0], wu[:, 0], web[:, 0])

    valid = (hand >= 0) & ~at_hand(safe)
    web_wait = at_hand(web[:, 1:35])
    for name, mask in (
        ("wait", ready),
        ("wait_quiet", ready & ~reached),
        ("wait_riichi", ready & reached),
    ):
        add(name, mask[:, None] & ~safe, truth[:, 1:35], wu[:, 1:35], web[:, 1:35])
    for name, mask in (("ron_quiet", ~reached), ("ron_riichi", reached)):
        add(name, mask[:, None] & valid, hand, ron, web_wait, proxy=True)

    row = np.arange(len(seed))
    cut = x["chosen"]
    face = faces[row, cut]
    # A duplicate physical copy can be played even when only the first was labelled.
    hit = ((faces == face[:, None]) & (hand == 1)).any(axis=1)
    add(
        "cut",
        ~safe[row, face],
        hit,
        wu[:, 0] * ron[row, cut],
        web[:, 0] * web_wait[row, cut],
        proxy=True,
    )

    y = np.where(valid, hand, -1)
    both = (y == 1).any(axis=1) & (y == 0).any(axis=1)
    for key, mask in (
        ("hand_ron", both),
        ("no_safe_riichi", both & reached & x["no_safe"]),
    ):
        if not mask.any():
            continue
        a, b = (hand_rank(y[mask], p[mask]) for p in (ron, web_wait))
        item = result[key] = {
            "n": len(a),
            "wu": {"auc": float(a.mean())},
            "web": {"auc": float(b.mean())},
            "auc_delta": float((a - b).mean()),
            "proxy": True,
        }
        if n >= 2:
            totals = draws @ np.bincount(seeds[mask], minlength=n)
            sums = draws @ np.bincount(seeds[mask], a - b, minlength=n)
            item["auc_ci"] = interval(sums[totals > 0] / totals[totals > 0])
    return result


NAMES = {
    "tenpai": "비리치 텐파이",
    "closed": "  멘젠",
    "open": "  부로",
    "wait": "텐파이 대기",
    "wait_quiet": "  비리치",
    "wait_riichi": "  리치",
    "ron_quiet": "비리치 론*",
    "ron_riichi": "리치 론*",
    "cut": "선택패 론*",
    "hand_ron": "손패 내 론*",
    "no_safe_riichi": "안전패 없는 리치*",
}


def difference(item, key):
    if key + "_delta" not in item:
        return "-"
    delta = item[key + "_delta"]
    ci = item.get(key + "_ci")
    fmt = "+.3f" if key == "auc" else "+.5f"
    return f"{delta:{fmt}}" + (f" [{ci[0]:{fmt}}, {ci[1]:{fmt}}]" if ci else "")


def label(k):
    from unicodedata import east_asian_width

    return NAMES[k].ljust(18 - sum(east_asian_width(c) in "WF" for c in NAMES[k]))


def brief(report):
    opponents = report["opponents"]
    print(f"\n{report['step']}회  WU / 웹  구간이 0을 벗어나면 우세한 쪽 표시")
    for metric in ("auc", "brier"):
        print(f"{metric.upper():18}" + "".join(f"{name:>20}" for name in opponents))
        for key in NAMES:
            cells = []
            for info in opponents.values():
                item = info["metrics"].get(key)
                if not item or item["wu"].get(metric) is None:
                    cells.append("-")
                    continue
                ci = item.get(metric + "_ci")
                winner = (
                    "WU" if ci and ci[0] > 0 else "웹" if ci and ci[1] < 0 else "  "
                )
                digits = 3 if metric == "auc" else 4
                cells.append(
                    f"{item['wu'][metric]:.{digits}f}/{item['web'][metric]:.{digits}f} {winner}"
                )
            if any(c != "-" for c in cells):
                print(
                    label(key)
                    + "".join(c.rjust(19 if "웹" in c else 20) for c in cells)
                )


def show(name, info):
    print(
        f"\n{name}  {2 * info['pairs']}반장  WU {info['cuts']:,}타  상대 {info['observations']:,}건"
    )
    print("항목                   표본   WU AUC  웹 AUC  WU−웹 [95% CI]")
    for k, v in info["metrics"].items():
        scores = [
            f"{v[m]['auc']:.3f}" if v[m]["auc"] is not None else "-"
            for m in ("wu", "web")
        ]
        print(
            f"{label(k)}{v['n']:>9,}  {scores[0]:>7}  {scores[1]:>6}  {difference(v, 'auc')}"
        )
    print(
        "확률(%)               실제      WU      웹   Brier WU/웹       웹−WU [95% CI]"
    )
    for k, v in info["metrics"].items():
        if not v["proxy"]:
            a, b = v["wu"], v["web"]
            print(
                f"{label(k)}{100 * v['positive'] / v['n']:>8.2f}{100 * a['mean']:>8.2f}{100 * b['mean']:>8.2f}"
                f"   {a['brier']:.5f}/{b['brier']:.5f}  {difference(v, 'brier')}"
            )


def matchup(args, step, name, source, web, checkpoint):
    folder = args.out / "arena-progress" / f"{step:04}" / name
    archive = args.out / f"audit-{step:04}" / name
    cache = args.out / "arena-forecast" / f"{step:04}" / name / "decisions"
    dest = args.out / "web-audit" / f"{step:04}" / name
    digest = source["result"]["A"]["sha256"]
    if source["config"]["opponent"] != name or name not in EXTERNAL:
        raise ValueError(f"외부 모델 설정 불일치  {name}")
    records = backfill._pairs(
        folder, source, digest, archive, cache, record_type=backfill.Record
    )
    pairs = min(args.pairs or source["result"]["pairs"], source["result"]["pairs"])
    parts = defaultdict(list)
    seeds = []
    cuts = inferred = reused = 0
    print(f"{step}회 {name}  {pairs}쌍  {args.device}", flush=True)
    for i, record in enumerate(islice(records, 2 * pairs), 1):
        data, moves, fresh, cached = cached_game(
            record, web, checkpoint, digest, args.batch, dest, args.refresh
        )
        cuts += moves
        inferred += fresh
        reused += cached
        for k, v in data.items():
            parts[k].append(v)
        seeds.append(np.full(len(data["truth"]), record.item["seed"]))
        if i == 1 or i % 8 == 0 or i == 2 * pairs:
            print(
                f"  {i}/{2 * pairs}반장  재사용 {reused}반장  WU {cuts:,}타 중 재추론 {inferred:,}타",
                flush=True,
            )
    seed = np.concatenate(seeds)
    metrics = summarize({k: np.concatenate(v) for k, v in parts.items()}, seed)
    return {
        "pairs": pairs,
        "cuts": cuts,
        "observations": len(seed),
        "metrics": metrics,
        "seeds": np.unique(seed).tolist(),
        "wu": digest,
        "web": web.digest,
    }


def common_step(sources, names, step):
    common = set.intersection(
        *({i for i, rival in sources if rival == name} for name in names)
    )
    if step is None:
        step = max(common, default=None)
    if step not in common:
        raise ValueError(
            f"요청한 상대의 대결이 모두 끝난 회차가 필요합니다. 공통 회차 {sorted(common)}"
        )
    if len({sources[step, name]["result"]["A"]["sha256"] for name in names}) != 1:
        raise ValueError("같은 회차의 WU 체크포인트 불일치")
    return step


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--out", type=Path)
    source.add_argument("--from-report", type=Path)
    parser.add_argument("--brief", action="store_true")
    parser.add_argument(
        "--step", type=int, help="Default: latest common completed checkpoint"
    )
    parser.add_argument("--opponents", choices=EXTERNAL, nargs="+", default=EXTERNAL)
    parser.add_argument("--pairs", type=int, help="Limit paired seeds per opponent")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--model", type=Path, help="Moved WU checkpoint for missing readings"
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.batch < 1 or (args.pairs is not None and args.pairs < 1):
        parser.error("positive --pairs and --batch required")
    print("WU 타패 직전 외부 모델 좌석만 평가. AUC와 Brier 모두 차이가 양수면 WU 우세.")
    print(
        "* 론은 WU 론 점수와 웹 대기 점수의 구별력 비교. 손패 내 두 항목은 국면별 AUC 평균."
    )
    print("95% CI는 같은 시드 두 반장을 묶어 재표집. 미측정 항목은 생략.")
    if args.from_report:
        report = review.read(args.from_report)
        if args.brief:
            return brief(report)
        print(f"저장 {report['step']}회")
        for name, info in report["opponents"].items():
            show(name, info)
        return
    names = list(dict.fromkeys(args.opponents))
    pointer = review.latest(args.out)
    if not pointer:
        parser.error("저장된 WU 실행 없음")
    sources = {}
    evaluation.arena_status(
        args.out,
        review.read(args.out / "run.json"),
        review.read(pointer)["step"],
        details=True,
        sources=sources,
    )
    try:
        step = common_step(sources, names, args.step)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    web = Web(args.device, args.batch)
    checkpoint = backfill.Checkpoint(args)
    report = {"step": step, "opponents": {}}
    with wt_batch.feature_backend("cpu"):
        for name in names:
            info = matchup(args, step, name, sources[step, name], web, checkpoint)
            report["opponents"][name] = info
            if not args.brief:
                show(name, info)
    if args.brief:
        brief(report)
    tag = "-".join(names) + (f"-{args.pairs}pairs" if args.pairs else "")
    path = args.report or args.out / "web-audit" / f"{step:04}" / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(f"결과 저장  {path}")


if __name__ == "__main__":
    main()
