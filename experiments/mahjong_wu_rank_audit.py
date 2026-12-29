"""South 3/4 entry to final placement, with optional frozen-WU paired continuations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_grp as grp
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_defense as defense
from experiments.mahjong_arena_stats import CALLS, ron_style
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import placement, wt_batch


def read_game(job):
    path, _, identity, _ = job
    data = json.loads(path.read_bytes())
    game = data["match"]
    if any(game[k] != identity[k] for k in ("seed", "focal")):
        raise ValueError(f"아레나 시드 또는 좌석 불일치  {path}")
    owners = [(s == game["focal"]) == (identity["side"] == "ppo") for s in range(4)]
    return data, owners


CAUSES = {
    "riichi": "리치자에 방총",
    "open": "부로자에 방총",
    "dama": "다마에 방총",
    "multiple": "복수 론 방총",
    "tsumo": "쯔모",
    "other": "타가 간 론",
    "draw": "유국",
}


def drop_cause(hand, seat):
    wins = hand["wins"]
    if not wins:
        return "draw"
    if "from" not in wins[0]:
        return "tsumo"
    if wins[0]["from"] != seat:
        return "other"
    ready = {a["seat"] for a in hand["actions"] if a["kind"] == "riichi"}
    called = {a["seat"] for a in hand["actions"] if a["kind"] in CALLS}
    return ron_style(wins, ready, called)


def payer_move(moves, deal, seat):
    if not moves:
        return "unknown"
    # The winning player's style is independent of the payer's declaration.
    # Use the same definitions as arena-defense, including forced draws.
    actions = [
        row
        for row in moves
        if row["deal"] == deal and row["action"][0] not in ("pass", "ron")
    ]
    if not actions or actions[-1]["seat"] != seat:
        raise ValueError("론 방총자와 패보의 마지막 행동 불일치")
    source = actions.pop()
    prior = {row["seat"] for row in actions if row["action"][0] == "riichi"}
    return defense.discard_source(source, prior)


def entries(game, owners, counts, moves=None, boards=None):
    """One observation per seat at first entry, even after multiple renchan."""
    seen = set()
    scores = [25000] * 4
    last = game["ranks"].index(4)
    # A player can recover and drop again. Attribute only the last transition
    # into fourth, including a West-round extension after South 4.
    dropped = None
    at_risk = []
    for deal, hand in enumerate(game["rounds"]):
        r = hand["round"]
        if r in (6, 7) and r not in seen:
            seen.add(r)
            if boards is not None:
                boards.append(([8, r, hand["honba"], *scores], owners, game["ranks"]))
            for s, final in enumerate(game["ranks"]):
                rank = placement.index(scores, s) + 1
                counts[owners[s], r, rank, final] += 1
                if s == last and rank != 4:
                    at_risk.append((r, rank))
        if (
            placement.index(scores, last) != 3
            and placement.index(hand["scores"], last) == 3
        ):
            dropped = deal
        scores = hand["scores"]
    if at_risk:
        if dropped is None or placement.index(scores, last) != 3:
            raise ValueError("최종 4위와 국별 점수가 일치하지 않습니다.")
        cause = drop_cause(game["rounds"][dropped], last)
        source = (
            payer_move(moves, dropped, last) if cause in defense.STYLES else "other"
        )
        for r, rank in at_risk:
            counts[owners[last], r, cause] += 1
            counts[owners[last], r, rank, cause, source] += 1


def fraction(x, n):
    return f"{x}/{n} ({x / n:.1%})" if n else "해당 없음"


def actual(jobs, boards=None):
    by_name = defaultdict(Counter)
    for job in jobs:
        data, owners = read_game(job)
        name = job[2]["opponent"]
        entries(
            data["match"],
            owners,
            by_name[name],
            data.get("moves"),
            boards[name] if boards is not None else None,
        )
    print("실전  각 국 첫 진입 → 반장 최종 순위  연장 중복 제외  도달한 좌석만 집계")
    rows = []
    for name, counts in by_name.items():
        for r in (6, 7):
            for wu in (True, False):
                matrix = [
                    [counts[wu, r, i, j] for j in range(1, 5)] for i in range(1, 5)
                ]
                causes = {k: counts[wu, r, k] for k in CAUSES}
                detail = [
                    {"entry_rank": rank, "cause": cause, "source": source, "count": n}
                    for rank in (1, 2, 3)
                    for cause in CAUSES
                    for source in (*defense.SOURCES, "unknown", "other")
                    if (n := counts[wu, r, rank, cause, source])
                ]
                rows.append(
                    {
                        "opponent": name,
                        "wu": wu,
                        "round": r,
                        "transitions": matrix,
                        "last_drop": causes,
                        "last_drop_by_rank": detail,
                    }
                )
                drops = sum(x[3] for x in matrix[:3])
                print(
                    f"{name} 남{r - 3}국 {'WU' if wu else '상대'}  "
                    f"4위 탈출 {fraction(sum(matrix[3][:3]), sum(matrix[3]))}  "
                    f"1~3→4위 {fraction(drops, sum(map(sum, matrix[:3])))}  "
                    f"3→4위 {fraction(matrix[2][3], sum(matrix[2]))}  "
                    f"1·2→4위 {fraction(drops - matrix[2][3], sum(map(sum, matrix[:2])))}"
                )
                if drops:
                    print(
                        "  마지막 4위 추락 국 정산  "
                        + "  ".join(f"{CAUSES[k]} {v}" for k, v in causes.items())
                    )
                src = Counter()
                for item in detail:
                    if item["entry_rank"] == 3:
                        src[item["source"]] += item["count"]
                fallen = matrix[2][3]
                if src.total() != fallen:
                    raise ValueError("3위 출발 후 최종 4위 집계 불일치")
                print(
                    f"{name} 남{r - 3}국 {'WU' if wu else '상대'}  3위 출발  "
                    f"추락 {fraction(fallen, sum(matrix[2]))}  본인 방총 {fallen - src['other']}  "
                    f"선언패 {src['declare']}  리치 후 {src['locked']}  자유 선택 {src['choice']}  "
                    f"강제 {src['forced']}  창깡 {src['kan']}  방총 외 {src['other']}"
                    + (f"  타패 기록 없음 {src['unknown']}" if src["unknown"] else "")
                )
    return rows


def sample(jobs, n, seed):
    """Stratify by the pre-action rank, never by the outcome of the recorded hand."""
    rng = Random(seed)
    order = list(jobs)
    rng.shuffle(order)
    ranks = (4, 3, 4, 3, 2, 4, 3, 4, 3, 1)
    remaining = Counter(ranks[i % len(ranks)] for i in range(n))
    chosen = []
    backup = []
    for job in order:
        if len(chosen) >= n:
            break
        data, owners = read_game(job)
        identity = job[2]
        saved = {}
        seen = Counter()

        def inspect(t, row, owners=owners, seen=seen, saved=saved):
            s = t.turn
            if (
                t.round not in (6, 7)
                or not owners[s]
                or row["forced"]
                or t.observation.seats[s].reached
                or t.choices[0].kind != "discard"
                or len({c.tiles[0] // 4 for c in t.choices if c.kind == "discard"}) < 2
            ):
                return
            rank = placement.index(t.scores(), s) + 1
            if not remaining[rank] and (rank < 3 or len(backup) >= n):
                return
            seen[rank] += 1
            if not rng.randrange(seen[rank]):
                saved[rank] = (cf.fork_table(t), row["deal"], row["index"])

        key = identity["seed"]
        result = play_match(
            Table((), key, 169), key, 0, data["moves"], None, None, inspect_move=inspect
        )
        if (
            result["ranks"] != data["match"]["ranks"]
            or result["scores"] != data["match"]["scores"]
        ):
            raise ValueError(f"패보 재생 결과 불일치  {job[0]}")
        if saved:
            rank = max(saved, key=lambda r: remaining[r])
            t, deal, action = saved[rank]
            info = {
                "opponent": identity["opponent"],
                "seed": key,
                "side": identity["side"],
                "deal": deal,
                "round": t.round,
                "seat": t.turn,
                "rank": rank,
                "scores": t.scores(),
                "turn": len(t.log),
                "recorded": action,
                "nonce": rng.getrandbits(53),
            }
            if not remaining[rank]:
                backup.append((t, info))
                continue
            remaining[rank] -= 1
            chosen.append((t, info))
            print(
                f"순위 검증  표본 {len(chosen)}/{n}  {info['opponent']} {key} 남{t.round - 3}국 {rank}위"
            )
    # With very small arenas one rank can be absent entirely. A decision
    # from the other side of the 3/4 boundary still tests last-place risk.
    for t, info in backup[: remaining[3] + remaining[4]]:
        chosen.append((t, info))
        print(
            f"순위 검증  표본 {len(chosen)}/{n}  3·4위 부족분 보충  {info['opponent']} {info['seed']} 남{t.round - 3}국 {info['rank']}위"
        )
    if not chosen:
        raise ValueError("남3·4국에서 비교할 수 있는 WU 타패가 없습니다.")
    return chosen


def evaluator(out, step):
    source = None
    path = out / "metrics.jsonl"
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row["iteration"] > step:
                    break
                if row.get("placement_source"):
                    source = row["placement_source"]
                if row["iteration"] == step:
                    break
    if source == grp.PROGRESS:
        return source, source
    if source and (out / source["file"]).is_file():
        return grp.frozen(str(out / source["file"]), source["sha256"]), source["file"]
    return None, "당시 GRP 없음"


@torch.inference_mode()
def calibration(boards, judge):
    """Out-of-sample fourth-place forecast at the first South 3/4 boundary."""
    if judge is None or judge == grp.PROGRESS:
        print("GRP 실전  학습된 순위 분포가 없어 확률 평가 생략")
        return []
    rows = []
    for name, observed in boards.items():
        if not observed:
            continue
        x = torch.tensor([b for b, _, _ in observed])
        p4 = judge(x).ranks[:, :, 3]
        # The linear proxy on a fourth-place indicator mixes the current
        # standing (averaged across ties) and a uniform 1/4 prior.
        baseline = grp.proxy(x, (0, 0, 0, 1))[1]
        groups = defaultdict(Counter)
        for i, ((_, r, _, *scores), owners, final) in enumerate(observed):
            for s, place in enumerate(final):
                rank = placement.index(scores, s) + 1
                c = groups[r, owners[s], rank]
                y = int(place == 4)
                prob = float(p4[i, s])
                c.update(
                    n=1,
                    last=y,
                    p=prob,
                    brier=(prob - y) ** 2,
                    proxy=(float(baseline[i, s]) - y) ** 2,
                )
        for (r, wu, rank), c in sorted(groups.items()):
            n = c["n"]
            rows.append(
                {
                    "opponent": name,
                    "wu": wu,
                    "round": r,
                    "rank": rank,
                    "n": n,
                    "last": c["last"],
                    "p4": c["p"] / n,
                    "brier": c["brier"] / n,
                    "progress_brier": c["proxy"] / n,
                }
            )
            if rank in (3, 4):
                print(
                    f"GRP 실전  {name} 남{r - 3}국 {'WU' if wu else '상대'} {rank}위  "
                    f"최종 4위 예상 {c['p'] / n:.1%}  실제 {fraction(c['last'], n)}  "
                    f"Brier {c['brier'] / n:.4f}  진행도 기준 {c['proxy'] / n:.4f}"
                )
    return rows


def candidates(tables, model, batch):
    views = [t.observation for t in tables]
    outputs = audit.predict(
        model,
        views,
        batch,
        oracle=[
            audit.oracle_state(t, v, model) for t, v in zip(tables, views, strict=True)
        ],
    )
    for i, t in enumerate(tables):
        legal = [
            j
            for j, c in enumerate(t.choices)
            if c.kind in ("riichi", "discard") and np.isfinite(outputs["actor"][i, j])
        ]
        q = outputs["q"][i, :, 0]
        actor = int(outputs["greedy"][i])
        if actor not in legal or not np.isfinite(q[legal]).all():
            raise ValueError("순위 비교 대상 행동 또는 Q 오류")
        order = sorted(legal, key=lambda j: -q[j])
        # Match the training proposal: top three ordinary discards by tile
        # type. Q1 and greedy Actor can also choose a riichi declaration.
        faces = {}
        for j in order:
            c = t.choices[j]
            if c.kind == "discard":
                faces.setdefault(c.tiles[0] // 4, j)
        yield {
            "actor": actor,
            "q": order[0],
            "top": list(faces.values())[:3],
            "actions": [
                {
                    "index": j,
                    "kind": t.choices[j].kind,
                    "tile": int(t.choices[j].tiles[0]),
                    "value": float(q[j]),
                }
                for j in order
            ],
        }


def branches(samples, trials):
    for t, info in samples:
        root = cf.Root(info["seed"], 0, "rank_audit", (), t, info["nonce"])
        info["trials"] = []
        for trial in range(trials):
            wall, key = cf.trial_wall(root, trial)
            arms = []
            info["trials"].append(arms)
            for a in info["actions"]:
                fork = cf.fork_table(t)
                game = fork._state.game
                game.mahjong_tiles[:] = wall
                # Future deals shuffle the same complete permutation on every
                # arm, with the same independent RNG for each paired trial.
                game.rng.seed(key & 0xFFFFFFFF)
                fork.play(a["index"])
                result = {"action": a["index"]}
                arms.append(result)
                yield fork, info["seat"], result


@torch.inference_mode()
def finish(active, model, evaluator):
    """All seats continue with the frozen public policy. No oracle at later turns."""
    start = monotonic()
    while active:
        pending = []
        for t, s, result in active:
            while True:
                if t.phase == "end":
                    rank = placement.index(t.scores(), s) + 1
                    result.update(rank=rank, utility=model.rank_utility[rank - 1])
                    break
                if t.phase != "play":
                    if "boundary" not in result:
                        result["boundary"] = [
                            8,
                            t.board.current_round,
                            t.board.combo,
                            *t.scores(),
                        ]
                        if evaluator is not None:
                            result["grp"] = float(
                                grp.placement(
                                    evaluator,
                                    torch.tensor([result["boundary"]]),
                                    model.rank_utility,
                                )[0, s]
                            )
                    t.deal()
                elif len(t.choices) == 1:
                    t.play(0)
                else:
                    pending.append((t, s, result))
                    break
        active = pending
        if not active:
            break
        inputs = wt_batch.encode_batch(model, [t.observation for t, _, _ in active])
        scores = model.action_logits(inputs).float().cpu()
        for (t, _, _), logits in zip(active, scores, strict=True):
            t.play(choose_greedy(t.choices, logits[: len(t.choices)], model))
        if monotonic() - start > 15:
            print(f"종국 검증  진행 중 {len(active)}탁")
            start = monotonic()


def evaluate(samples, model, evaluator, trials, batch):
    with wt_batch.feature_backend("cpu"):
        tables = [t for t, _ in samples]
        for (_, info), row in zip(
            samples, candidates(tables, model, batch), strict=True
        ):
            info.update(row)
        queue = []
        done = 0
        for item in branches(samples, trials):
            queue.append(item)
            if len(queue) == batch:
                finish(queue, model, evaluator)
                done += len(queue)
                print(f"종국 검증  {done}반장 완료")
                queue = []
        if queue:
            finish(queue, model, evaluator)
    return [info for _, info in samples]


def outcomes(rows):
    stats = defaultdict(Counter)
    for row in rows:
        c = stats[row["rank"]]
        c["roots"] += 1
        for arms in row["trials"]:
            ranks = {a["action"]: a["rank"] for a in arms}
            q, actor = ranks[row["q"]], ranks[row["actor"]]
            c["walls"] += 1
            c["q_last"] += int(q == 4)
            c["actor_last"] += int(actor == 4)
            c["better"] += int(q < actor)
            c["worse"] += int(q > actor)
            if row["q"] != row["actor"]:
                pair = {a["action"]: a["grp"] for a in arms if "grp" in a}
                if row["q"] in pair and row["actor"] in pair:
                    diff = pair[row["q"]] - pair[row["actor"]]
                    c["paired"] += 1
                    if not diff:
                        c["estimate_tie"] += 1
                    elif q == actor:
                        c["final_tie"] += 1
                    else:
                        c["comparable"] += 1
                        c["agreement"] += int((diff > 0) == (q < actor))
            if 4 in ranks.values() and min(ranks.values()) < 4:
                c["pivotal"] += 1
                c["exit"] += int(any(ranks[j] < 4 for j in row["top"]))
            for a in arms:
                if "grp" in a:
                    c["predicted"] += 1
                    c["absolute"] += abs(a["grp"] - a["utility"])
                    c["signed"] += a["grp"] - a["utility"]
    for rank, c in sorted(stats.items(), reverse=True):
        n = c["walls"]
        label = "탈출" if rank == 4 else "추락"
        q, actor = (n - c[k] if rank == 4 else c[k] for k in ("q_last", "actor_last"))
        print(
            f"{rank}위 {c['roots']}지점  총 {n}패산  최종 {label}  Actor {fraction(actor, n)}  Q {fraction(q, n)}  "
            f"최종 순위 Q우세/Actor우세/동률 {c['better']}/{c['worse']}/{n - c['better'] - c['worse']}"
        )
        print(
            f"  최종 4위 여부가 갈린 패산에서 Q 상위 3패에 탈출·방어 성공 포함 {fraction(c['exit'], c['pivotal'])}  "
            f"밖에만 있음 {c['pivotal'] - c['exit']}"
        )
        if c["predicted"]:
            print(
                f"  첫 국 후 순위 보상 추정 {c['predicted']}건  종국 대비 MAE {c['absolute'] / c['predicted']:,.0f}점  "
                f"편향 {c['signed'] / c['predicted']:+,.0f}점"
            )
        if c["paired"]:
            print(
                f"  Q·Actor 선택이 다르고 양쪽 모두 속행 {c['paired']}패산  "
                f"추정 동률 {c['estimate_tie']}  추정이 갈리고 최종 동률 {c['final_tie']}  "
                f"양쪽 차이 시 우열 일치 {fraction(c['agreement'], c['comparable'])}"
            )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--opponents", nargs="+", default=["mahjax", "epsilon"])
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument(
        "--grp", action="store_true", help="check actual arena fourth-place forecasts"
    )
    p.add_argument(
        "--samples",
        type=int,
        default=0,
        help="number of WU decisions to fork, zero reads arena results only",
    )
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--report", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if min(args.step, args.trials, args.batch) < 1 or min(args.pairs, args.samples) < 0:
        p.error("invalid step, pairs, samples, batch or trials")
    if args.report and (args.report.exists() or not args.report.parent.is_dir()):
        p.error(f"기존 폴더에 새 결과 파일 이름을 지정하세요  {args.report}")
    args.arena = args.out / "arena-progress" / f"{args.step:04}"
    args.oracle = True
    try:
        jobs = list(audit._games(args))
        if not jobs:
            raise ValueError("완료된 아레나 쌍이 없습니다.")
        boards = defaultdict(list) if args.grp else None
        report = {
            "step": args.step,
            "model": jobs[0][2]["model"],
            "real": actual(jobs, boards),
        }
        if args.grp or args.samples:
            judge, source = evaluator(args.out, args.step)
            print(f"국 정산 후 순위 보상 추정  {source}")
            report["grp"] = source
        if args.grp:
            report["calibration"] = calibration(boards, judge)
        if args.samples:
            print(
                "가상 분기  첫 수 이후 전원 해당 WU로 진행  Q 상위 3패는 리치 선언 제외 패종 기준"
            )
            path = audit._checkpoint(args, jobs[0][3])
            model = audit._load_model(path, args.device, True).eval()
            samples = sample(jobs, args.samples, args.seed)
            rows = evaluate(samples, model, judge, args.trials, args.batch)
            report.update(branches=rows, summary=outcomes(rows))
        if args.report:
            with args.report.open("x") as stream:
                json.dump(
                    report, stream, ensure_ascii=False, allow_nan=False, default=int
                )
            print(f"결과 저장  {args.report}")
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
