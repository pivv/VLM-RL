"""South 3/4 entry to final placement, with optional frozen-WU paired continuations."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, prod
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


def sample(jobs, n, seed, *, audit_dir=None):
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
        move_numbers = {id(m): i for i, m in enumerate(data["moves"])}

        def inspect(
            t, row, owners=owners, seen=seen, saved=saved, move_numbers=move_numbers
        ):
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
                saved[rank] = (
                    cf.fork_table(t),
                    row["deal"],
                    row["index"],
                    move_numbers.get(id(row)),
                )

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
            t, deal, action, move = saved[rank]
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
                "move": move,
                "nonce": rng.getrandbits(53),
            }
            if audit_dir:
                from experiments.mahjong_wu_scores import archived

                path = audit_dir / identity["opponent"] / (job[0].stem + ".npz")
                frozen = archived(path, job[0], identity["model"], oracle=True).get(
                    move
                )
                if frozen is not None:
                    info["_frozen"] = frozen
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


def candidates(tables, model, batch, frozen=None):
    records = list(frozen) if frozen is not None else [None] * len(tables)
    missing = [i for i, x in enumerate(records) if x is None]
    if missing:
        views = [tables[i].observation for i in missing]
        outputs = audit.predict(
            model,
            views,
            batch,
            oracle=[
                audit.oracle_state(tables[i], v, model)
                for i, v in zip(missing, views, strict=True)
            ],
        )
        for j, i in enumerate(missing):
            records[i] = (outputs["actor"][j], outputs["q"][j], outputs["greedy"][j])
    for t, (logits, vectors, actor) in zip(tables, records, strict=True):
        legal = [
            j
            for j, c in enumerate(t.choices)
            if c.kind in ("riichi", "discard") and np.isfinite(logits[j])
        ]
        q = vectors[:, 0]
        actor = int(actor)
        if actor not in legal or not np.isfinite(q[legal]).all():
            raise ValueError("순위 비교 대상 행동 또는 Q 오류")
        order = sorted(legal, key=lambda j: -q[j])

        # Match the training proposal: top three ordinary discards by tile
        # type. Q1 and greedy Actor can also choose a riichi declaration.
        def top_discards(indices, choices=t.choices):
            faces = {}
            for j in indices:
                c = choices[j]
                if c.kind == "discard":
                    faces.setdefault(c.tiles[0] // 4, j)
            return list(faces.values())[:3]

        yield {
            "actor": actor,
            "q": order[0],
            "top": top_discards(order),
            "actor_top": top_discards(
                sorted(legal, key=logits.__getitem__, reverse=True)
            ),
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


def declarations(jobs, n, seed):
    """Uniform sample of actual declarations, without selecting for later payment."""
    from experiments.mahjong_wu_riichi import threat

    rng = Random(seed)
    options = []
    for i, job in enumerate(jobs):
        data, owners = read_game(job)
        options.extend(
            (i, k)
            for k, row in enumerate(data["moves"])
            if owners[row["seat"]] and row["action"][0] == "riichi"
        )
    if not options:
        raise ValueError("비교할 WU 리치 선언이 없습니다.")
    chosen = defaultdict(list)
    for i, k in rng.sample(options, min(n, len(options))):
        chosen[i].append(k)
    samples = []
    for i, moves in chosen.items():
        job = jobs[i]
        data, _ = read_game(job)
        seed = job[2]["seed"]
        selected = {id(data["moves"][k]): k for k in moves}

        def inspect(t, row, selected=selected, job=job, seed=seed):
            if id(row) not in selected:
                return
            index = row["index"]
            declared = t.choices[index]
            hold = next(
                (
                    j
                    for j, a in enumerate(t.choices)
                    if a.kind == "discard" and a.tiles == declared.tiles
                ),
                None,
            )
            if declared.kind != "riichi" or hold is None:
                raise ValueError("동일 실물 패 리치·보류 대조 실패")
            info = {
                "seed": seed,
                "opponent": job[2]["opponent"],
                "side": job[2]["side"],
                "deal": row["deal"],
                "round": t.round,
                "seat": t.turn,
                "move": selected[id(row)],
                "rank": placement.index(t.scores(), t.turn) + 1,
                "tile": int(declared.tiles[0]),
                "threat": threat(t.observation),
                "nonce": rng.getrandbits(53),
                "actions": [{"index": index}, {"index": hold}],
            }
            samples.append((cf.fork_table(t), info))

        game = play_match(
            Table((), seed, 169),
            seed,
            0,
            data["moves"],
            None,
            None,
            inspect_move=inspect,
        )
        if game["scores"] != data["match"]["scores"]:
            raise ValueError(f"패보 재생 결과 불일치  {job[0]}")
    print(
        f"WU 실전 선언 {len(options):,}건 중 {len(samples):,}건  같은 패로 선언·보류 비교"
    )
    return samples


@torch.inference_mode()
def visibility(samples, model):
    """Expose the Actor's own public wait estimates, indexed by physical face."""
    from vlm_rl.envs.mahjong import yaku_distance as yd

    if not model.plans or model.opponent_history:
        return
    x = model._inputs([model.encode(t.observation, followups={}) for t, _ in samples])
    if model.opponent_style:
        _, _, profile = model(x, actor_only=True, wait_predictions=True)
        raw = profile.matchup_logits[:, :, :2].float()
        outcomes = torch.cat(
            (
                raw[..., :2].sigmoid(),
                torch.nn.functional.softplus(raw[..., 2:3]) * 8000,
                torch.where(
                    (x[0][:, 5:8] > 0)[..., None, None],
                    raw.new_tensor([0, 1, 0, 0, 0]),
                    raw[..., 3:8].softmax(-1),
                ),
                raw[..., 8:10].sigmoid(),
            ),
            -1,
        ).cpu()
        if model.action_outcomes:
            reached = x[0][:, 5:8] > 0
            next_fold = raw[..., 22].sigmoid().masked_fill(reached[..., None], 0)
            draw = raw[..., 11].mean(1).sigmoid().cpu()
            switches = next_fold.cpu()
            for i, (_, info) in enumerate(samples):
                for arm, action in zip((1, 0), info["actions"], strict=True):
                    action["self_draw"] = draw[i, arm].item()
                    action["switch_after_push"] = switches[i, :, arm].tolist()
        for (_, info), prediction in zip(samples, outcomes, strict=True):
            # Relative seats. Conditional payment is separate from P(deal in).
            for arm, action in zip((1, 0), info["actions"], strict=True):
                action["later_by_seat"] = prediction[:, arm, :2].tolist()
                action["loss_if_hit"] = prediction[:, arm, 2].tolist()
                action["stance_by_seat"] = prediction[:, arm, 3:8].tolist()
                action["overtake_if_ron"] = prediction[:, arm, 8].tolist()
                action["overtaken_if_hit"] = prediction[:, arm, 9].tolist()
    values = model._visibility(x[0], x[1], x[2], None, x[5], x[7]).cpu()
    thresholds = placement.overtake_thresholds(x[0]).cpu()
    for (_, info), rows, scores, target in zip(
        samples, x[7].cpu(), values, thresholds, strict=True
    ):
        for a in info["actions"]:
            # Keep red copies separate and exclude tsumo-only waits.
            ron = (rows[:, yd.PARENT] == a["index"] + 1) & (rows[:, yd.MODE] == yd.RON)
            mass = rows[ron, yd.UNSEEN].float()
            enough = rows[ron, yd.POINTS, None] >= (target[:, 1] * 80).round()
            a["fixed_ron_waits"] = [
                {
                    "tile_code": int(r[yd.WAIT]),
                    "unseen": int(r[yd.UNSEEN]),
                    "points": 100 * int(r[yd.POINTS]),
                    "overtakes": (ok & (target[:, 0] > 0)).tolist(),
                }
                for r, ok in zip(rows[ron], enough, strict=True)
                if r[yd.UNSEEN] > 0
            ]
            a["fixed_ron_overtake"] = [
                float(p) if gap > 0 and mass.sum() > 0 else None
                for p, gap in zip(
                    (mass @ enough.float()) / mass.sum().clamp_min(1),
                    target[:, 0],
                    strict=True,
                )
            ]
            if "overtake_if_ron" in a:
                # A masked direction is inapplicable, not a prediction of zero.
                for seat, chasing in enumerate(target[:, 0] > 0):
                    key = "overtaken_if_hit" if chasing else "overtake_if_ron"
                    a[key][seat] = None
            selected = (rows[:, yd.PARENT] == a["index"] + 1) & scores[:, 0].bool()
            a["waits"] = {
                int((r[yd.WAIT] - 1) % 34): {
                    "ready": float(v[1]),
                    "wait": float(v[2]),
                    "pending": float(v[4]) if v[3] else None,
                }
                for r, v in zip(rows[selected], scores[selected], strict=True)
            }


def branches(samples, trials):
    for t, info in samples:
        root = cf.Root(info["seed"], 0, "rank_audit", (), t, info["nonce"])
        info["trials"] = []
        if "threat" in info:
            seat = info["seat"]
            initial = (t.dealer - t.round) % 4
            scores = t.scores()
            ours = placement.index(scores, seat, initial)
            info["was_ahead"] = [
                ours < placement.index(scores, (seat + j) % 4, initial)
                for j in (1, 2, 3)
            ]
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
                if "threat" in info:
                    result["_first"] = len(t.log)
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
                if t.phase != "play" and "_first" in result:
                    first = result.pop("_first")
                    wins = t.result["wins"]
                    paid = any(w.get("from") == s for w in wins)
                    direct = paid and all(
                        a["kind"] == "ron" for a in t.log[first + 1 :]
                    )
                    scores = t.scores()
                    initial = (t.dealer - t.round) % 4
                    ours = placement.index(scores, s, initial)
                    result.update(
                        ahead=[
                            ours < placement.index(scores, (s + j) % 4, initial)
                            for j in (1, 2, 3)
                        ],
                        direct=direct,
                        later=paid and not direct,
                        later_to=[
                            (w["seat"] - s - 1) % 4 for w in wins if w.get("from") == s
                        ]
                        if not direct
                        else [],
                        later_payments=[
                            [(w["seat"] - s - 1) % 4, int(w["payments"][s])]
                            for w in wins
                            if w.get("from") == s and "payments" in w and not direct
                        ],
                        ron_from=[
                            (w["from"] - s - 1) % 4
                            for w in wins
                            if w["seat"] == s
                            and w.get("from") in range(4)
                            and w["from"] != s
                        ],
                        redeclared=any(
                            a["kind"] == "riichi" and a["seat"] == s
                            for a in t.log[first + 1 :]
                        ),
                        won=any(w["seat"] == s for w in wins),
                        delta=int(t.result["delta"][s]),
                    )
                    break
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
            label = "리치 검증" if "_first" in active[0][2] else "종국 검증"
            print(f"{label}  진행 중 {len(active)}탁")
            start = monotonic()


def evaluate(samples, model, evaluator, trials, batch, *, riichi=False):
    with wt_batch.feature_backend("cpu"):
        if riichi:
            for i in range(0, len(samples), batch):
                visibility(samples[i : i + batch], model)
        else:
            tables = [t for t, _ in samples]
            frozen = [info.pop("_frozen", None) for _, info in samples]
            saved = sum(x is not None for x in frozen)
            print(
                f"순위 검증 첫 수 Actor·Q  저장값 {saved}  재추론 {len(samples) - saved}"
            )
            for (_, info), row in zip(
                samples, candidates(tables, model, batch, frozen), strict=True
            ):
                info.update(row)
        total = sum(len(info["actions"]) for _, info in samples) * trials
        label, unit = ("리치 검증", "국") if riichi else ("종국 검증", "반장")
        queue = []
        done = 0
        for item in branches(samples, trials):
            queue.append(item)
            if len(queue) == batch or done + len(queue) == total:
                finish(queue, model, evaluator)
                done += len(queue)
                print(f"{label}  {done:,}/{total:,}{unit} 완료")
                queue = []
    return [info for _, info in samples]


def riichi_outcomes(rows):
    stats = defaultdict(Counter)
    print(
        "실전 WU가 리치한 국면  첫 타패 후 전원 당시 WU로 국 종료까지 진행  보류 후 재선언 가능"
    )
    print(
        "이후 방총은 두 선택 모두 첫 타패가 통과한 패산 기준. 화료율·국당 순증감은 전체 패산 기준."
    )
    for row in rows:
        groups = [
            "전체",
            {
                "reach": "상대 리치",
                "open": "부로 있음·리치 없음",
                "closed": "전원 멘젠·리치 없음",
            }[row["threat"]],
        ]
        if row["round"] in (6, 7):
            groups.append(f"남{row['round'] - 3}국 {row['rank']}위")
        for group in groups:
            c = stats[row["opponent"] + " " + group]
            c["roots"] += 1
            if "actions" in row and "switch_after_push" in row["actions"][0]:
                c["forecast_n"] += 1
                for name, action in zip(
                    ("declare", "hold"), row["actions"], strict=True
                ):
                    c[name + "_draw_p"] += action["self_draw"]
                    c[name + "_fold_p"] += (
                        sum(p[2] for p in action["stance_by_seat"]) / 3
                    )
                    c[name + "_switch_p"] += sum(action["switch_after_push"]) / 3
                    c[name + "_seat_hit_p"] += (
                        sum(p[0] for p in action["later_by_seat"]) / 3
                    )
            # One observation per decision and rival we trail, independent
            # of the number of walls. None can also mean no legal silent ron.
            if "was_ahead" in row:
                reach, silent = row["actions"]
                for seat, leading in enumerate(row["was_ahead"]):
                    if leading or "fixed_ron_overtake" not in reach:
                        continue
                    declared = reach["fixed_ron_overtake"][seat]
                    held = silent["fixed_ron_overtake"][seat]
                    if declared is None:
                        continue
                    c["fixed_n"] += 1
                    for arm, share in (("declare", declared), ("hold", held)):
                        if share is not None and share > 0:
                            c[arm + ("_full" if share == 1 else "_partial")] += 1
                    # Riichi may make additional waits legal. Compare absolute
                    # copies, since both shares could be 100% on different sets.
                    if "fixed_ron_waits" in reach and "fixed_ron_waits" in silent:
                        declared_count, held_count = (
                            sum(
                                w["unseen"]
                                for w in a["fixed_ron_waits"]
                                if w["overtakes"][seat]
                            )
                            for a in (reach, silent)
                        )
                        if held_count > 0:
                            c["held_copy_n"] += 1
                            c["expanded"] += declared_count > held_count
                    if held is not None and held > 0:
                        c["held_enough"] += 1
                    elif declared > 0:
                        c["reach_only"] += 1
                        c["unlock"] += held is None
                    else:
                        c["neither"] += 1
            for declare, hold in row["trials"]:
                c["walls"] += 1
                for name, a in (("declare", declare), ("hold", hold)):
                    for key in ("direct", "won", "delta"):
                        c[name + "_" + key] += int(a[key])
                if declare["direct"] or hold["direct"]:
                    continue
                c["passed"] += 1
                if "ron_from" in hold:
                    c["tracked"] += 1
                    c["redeclared"] += int(hold["redeclared"])
                    for name, a, action in zip(
                        ("declare", "hold"),
                        (declare, hold),
                        row["actions"],
                        strict=True,
                    ):
                        c[name + "_ron"] += bool(a["ron_from"])
                        for key, result, leading in (
                            ("overtake_if_ron", "ron_from", False),
                            ("overtaken_if_hit", "later_to", True),
                        ):
                            if "was_ahead" not in row or "ahead" not in a:
                                continue
                            for seat in a[result]:
                                if row["was_ahead"][seat] != leading:
                                    continue
                                y = int(a["ahead"][seat] != leading)
                                field = name + "_" + key
                                c[field + "_n"] += 1
                                c[field + "_y"] += y
                                if key in action and action[key][seat] is not None:
                                    p = action[key][seat]
                                    c[field + "_measured"] += 1
                                    c[field + "_p"] += p
                                    c[field + "_brier"] += (p - y) ** 2
                        for seat, points in a.get("later_payments", ()):
                            c[name + "_paid"] += points
                            if "loss_if_hit" in action:
                                error = action["loss_if_hit"][seat] - points
                                c[name + "_hit_n"] += 1
                                c[name + "_hit_error"] += abs(error)
                                c[name + "_hit_bias"] += error
                        for seat, probs in enumerate(action.get("later_by_seat", ())):
                            if "loss_if_hit" in action:
                                c[name + "_expected"] += (
                                    probs[0] * action["loss_if_hit"][seat]
                                )
                            for key, p in zip(
                                ("later_to", "ron_from"), probs, strict=True
                            ):
                                y = int(seat in a[key])
                                field = name + "_" + key
                                c[field + "_p"] += p
                                c[field + "_y"] += y
                                c[field + "_brier"] += (p - y) ** 2
                            c[name + "_samples"] += 1
                c["declare_later"] += int(declare["later"])
                c["hold_later"] += int(hold["later"])
                c["declare_only"] += int(declare["later"] and not hold["later"])
                c["hold_only"] += int(hold["later"] and not declare["later"])
    for label, c in stats.items():
        n, k = c["walls"], c["passed"]
        diff = 100 * (c["declare_later"] - c["hold_later"]) / k if k else None
        gap = f"{diff:+.2f}%p" if k else "-"
        print(
            f"{label}  {c['roots']}지점 {n}패산  선언·보류 순  즉시 방총 {c['declare_direct']}건·{c['hold_direct']}건  "
            f"이후 방총 {fraction(c['declare_later'], k)} · {fraction(c['hold_later'], k)}  선언 시 차이 {gap}\n"
            f"  선언만 방총 {c['declare_only']}건  보류만 방총 {c['hold_only']}건  "
            f"화료 {c['declare_won'] / n:.1%} · {c['hold_won'] / n:.1%}  "
            f"국당 {c['declare_delta'] / n:+,.0f} · {c['hold_delta'] / n:+,.0f}점  "
            f"선언 시 차이 {(c['declare_delta'] - c['hold_delta']) / n:+,.0f}점"
        )
        if label.endswith(" 전체"):
            if c["forecast_n"]:
                print(
                    "  같은 국면 예측  선언 / 보류 / 차이  상대 반응과 이후 방총은 상대 한 자리 평균"
                )
                for suffix, title in (
                    ("draw_p", "내 쯔모"),
                    ("seat_hit_p", "이후 방총"),
                    ("fold_p", "상대 수비"),
                    ("switch_p", "상대 직전 밀기 후 수비"),
                ):
                    declared, held = (
                        c[name + "_" + suffix] / c["forecast_n"]
                        for name in ("declare", "hold")
                    )
                    print(
                        f"  {title}  {declared:.2%} / {held:.2%} / {100 * (declared - held):+.2f}%p"
                    )
            if c["fixed_n"]:
                print(
                    f"  현재 대기로 직격 시 역전선  앞선 상대 {c['fixed_n']}건  "
                    f"보류로도 가능 {c['held_enough']}  선언해야 가능 {c['reach_only']} "
                    f"(보류 론 불가 {c['unlock']})  양쪽 모두 부족 {c['neither']}"
                )
                print(
                    f"  합법 론패 중 직격 역전  보류 일부 {c['hold_partial']}건 전부 {c['hold_full']}건"
                    f"  선언 일부 {c['declare_partial']}건 전부 {c['declare_full']}건"
                )
                if c["held_copy_n"]:
                    print(
                        f"  보류로도 직격 역전 가능할 때 선언으로 역전패 장수 증가  "
                        f"{fraction(c['expanded'], c['held_copy_n'])}"
                    )
            for name, title in (("declare", "선언"), ("hold", "보류")):
                for key, task in (
                    ("overtake_if_ron", "내 론 시 역전"),
                    ("overtaken_if_hit", "방총 시 역전당함"),
                ):
                    field = name + "_" + key
                    size = c[field + "_n"]
                    if not size:
                        continue
                    estimate = ""
                    if measured := c[field + "_measured"]:
                        estimate = f"  예측 {c[field + '_p'] / measured:.2%}  Brier {c[field + '_brier'] / measured:.4f}  측정 {measured}건"
                    print(
                        f"  {title} 후 {task}  {fraction(c[field + '_y'], size)}{estimate}"
                    )
        if c["tracked"] and label.endswith(" 전체"):
            print(
                f"  이후 내 론 {fraction(c['declare_ron'], c['tracked'])} · {fraction(c['hold_ron'], c['tracked'])}  보류 후 재선언 {fraction(c['redeclared'], c['tracked'])}"
            )
            for name, title in (("declare", "선언"), ("hold", "보류")):
                count = c[name + "_samples"]
                if count:
                    if name + "_expected" in c:
                        print(
                            f"  {title} 후 방총 실점/국  예측 {c[name + '_expected'] / k:,.0f}점  분기 결과 {c[name + '_paid'] / k:,.0f}점"
                        )
                    hits = c[name + "_hit_n"]
                    if hits:
                        print(
                            f"  {title} 후 방총 시 실점  MAE {c[name + '_hit_error'] / hits:,.0f}점  편향 {c[name + '_hit_bias'] / hits:+,.0f}점  표본 {hits:,}건"
                        )
                    for key, task in (("later_to", "이후 방총"), ("ron_from", "내 론")):
                        field = name + "_" + key
                        print(
                            f"  상대 좌석별 {title} {task}  예측 {c[field + '_p'] / count:.2%}  분기 결과 {fraction(c[field + '_y'], count)}  Brier {c[field + '_brier'] / count:.4f}"
                        )
    pairs = []
    for row in rows:
        a, b = (x.get("waits", {}) for x in row["actions"])
        shared = [f for f in a if f in b and a[f]["pending"] is not None]
        if shared:
            pairs.append(
                np.mean(
                    [[a[f]["pending"], a[f]["wait"], b[f]["wait"]] for f in shared],
                    axis=0,
                )
            )
    if pairs:
        pending, declared, held = np.mean(pairs, axis=0)
        print(
            f"공개 정보로 본 내 대기  공통 대기패가 있는 {len(pairs)}지점  텐파이 조건부 평균  "
            f"선언 직후 {pending:.2%}  선언 타패 후 {declared:.2%}  보류 타패 후 {held:.2%}"
        )
        print(
            "각 지점의 공통 대기 패종을 균등 평균. 당시 WU의 공개 예측기 기준이며 실제 상대의 판단과 다를 수 있음."
        )
    return stats


def uniform_coverage(actions, ranks):
    """Choose up to three distinct faces, then one legal copy per face."""
    failures = defaultdict(list)
    for action in actions:
        if action["kind"] == "discard":
            failures[action["tile"] // 4].append(ranks[action["index"]] == 4)
    n = min(3, len(failures))
    if not n:
        return None
    # Sum probabilities of all-failure subsets, allowing different legal
    # discards of the same face (e.g. red five and ordinary five).
    probabilities = [sum(xs) / len(xs) for xs in failures.values()]
    misses = sum(prod(group) for group in combinations(probabilities, n))
    return 1 - misses / comb(len(failures), n)


def fourth_contrasts(row, arms, ranks, c):
    """One vote per pivotal wall. Never give terminal settlement credit to GRP."""
    c["pivotal"] += 1
    hit = any(ranks[j] < 4 for j in row["top"])
    c["exit"] += int(hit)
    c["q_saved"] += int(ranks[row["q"]] < 4)
    c["actor_saved"] += int(ranks[row["actor"]] < 4)
    c["q_missed_in_top"] += int(hit and ranks[row["q"]] == 4)
    if "actor_top" in row:
        c["actor_covered"] += int(any(ranks[j] < 4 for j in row["actor_top"]))
        c["actor_measured"] += 1
    if "actions" in row:
        uniform = uniform_coverage(row["actions"], ranks)
        if uniform is not None:
            c["uniform_sum"] += uniform
            c["uniform_n"] += 1
    good = [a["grp"] for a in arms if "grp" in a and a["rank"] < 4]
    bad = [a["grp"] for a in arms if "grp" in a and a["rank"] == 4]
    if not good or not bad:
        return
    gaps = [x - y for x in good for y in bad]
    c["grp_walls"] += 1
    c["grp_correct"] += sum(d > 0 for d in gaps) / len(gaps)
    c["grp_tied"] += sum(d == 0 for d in gaps) / len(gaps)


def outcomes(rows, source=None):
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
                fourth_contrasts(row, arms, ranks, c)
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
        if m := c["pivotal"]:
            print(
                f"  4위 여부가 갈린 {m}패산  최종 4위 회피  Actor {c['actor_saved']}  Q {c['q_saved']}  "
                f"Q 1위 실패·상위 3패에 성공 포함 {c['q_missed_in_top']}"
            )
            if c["uniform_n"] == m:
                actor_top = (
                    fraction(c["actor_covered"], m)
                    if c["actor_measured"] == m
                    else "기록 없음"
                )
                print(
                    f"  일반 타패 3종 중 성공 포함  Q {fraction(c['exit'], m)}  Actor {actor_top}  "
                    f"균등 추출 기대 {c['uniform_sum'] / m:.1%}"
                )
            if c["predicted"]:
                label = "진행도" if source == grp.PROGRESS else "GRP"
                k = c["grp_walls"]
                if k:
                    win = c["grp_correct"] / k
                    tie = c["grp_tied"] / k
                    print(
                        f"  {label} 양쪽 속행 후 4위 여부가 갈린 {k}/{m}패산  "
                        f"회피 수 우세 {win:.1%}  추정 동률 {tie:.1%}  4위 수 우세 {max(0, 1 - win - tie):.1%}  패산별 동일 가중"
                    )
                else:
                    print(f"  {label} 양쪽 속행 후 4위 여부가 갈린 패산 없음")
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
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--out", type=Path)
    inputs.add_argument(
        "--from-report",
        type=Path,
        help="recompute branch diagnostics from a previous JSON report",
    )
    p.add_argument(
        "--forecast",
        action="store_true",
        help="score the actor's per-action final placement forecast on recorded WU decisions",
    )
    p.add_argument("--step", type=int)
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
    p.add_argument(
        "--riichi",
        action="store_true",
        help="pair WU declarations with a hold on exactly the same tile through hand settlement",
    )
    p.add_argument(
        "--audit",
        type=Path,
        help="reuse matching arena-audit records, with --oracle required for Q",
    )
    args = p.parse_args()
    if args.from_report:
        if (
            args.step is not None
            or args.forecast
            or args.grp
            or args.samples
            or args.pairs
            or args.model
            or args.audit
            or args.riichi
            or args.report
        ):
            p.error("--from-report only summarizes existing trials")
        try:
            report = json.loads(args.from_report.read_bytes())
            if report.get("forecast"):
                from experiments.mahjong_wu_placement import display

                print(f"저장 {report['step']}회  {report['model'][:10]}")
                display(report["forecast"])
                return
            if report.get("riichi"):
                riichi_outcomes(report["riichi"])
                return
            if not report.get("branches"):
                p.error("종국 분기가 저장된 --samples 결과 파일이 필요합니다.")
            print(
                f"저장 {report['step']}회  국 정산 후 순위 보상 추정  {report.get('grp')}"
            )
            outcomes(report["branches"], report.get("grp"))
        except (OSError, ValueError, KeyError) as error:
            p.error(str(error))
        return
    if args.step is None:
        p.error("--out requires --step")
    if args.forecast and (args.samples or args.riichi):
        p.error(
            "--forecast measures recorded moves and cannot use --samples or --riichi"
        )
    if args.riichi and (not args.samples or args.grp or args.audit):
        p.error("--riichi requires --samples and cannot use --grp or --audit")
    if min(args.step, args.trials, args.batch) < 1 or min(args.pairs, args.samples) < 0:
        p.error("invalid step, pairs, samples, batch or trials")
    if args.report and (args.report.exists() or not args.report.parent.is_dir()):
        p.error(f"기존 폴더에 새 결과 파일 이름을 지정하세요  {args.report}")
    args.arena = args.out / "arena-progress" / f"{args.step:04}"
    args.oracle = not args.forecast
    try:
        jobs = list(audit._games(args))
        if not jobs:
            raise ValueError("완료된 아레나 쌍이 없습니다.")
        boards = defaultdict(list) if args.grp else None
        report = {
            "step": args.step,
            "model": jobs[0][2]["model"],
        }
        if args.forecast:
            from experiments.mahjong_wu_placement import evaluate as evaluate_forecasts

            print(
                f"저장 {args.step}회  {report['model'][:10]}  행동별 순위 예측",
                flush=True,
            )
            judge, source = evaluator(args.out, args.step) if args.grp else (None, None)
            if args.grp:
                print(f"국 시작 기준  {source}")
                report["grp"] = source
            report["forecast"] = evaluate_forecasts(args, jobs, read_game, judge)
        elif args.riichi:
            path = audit._checkpoint(args, jobs[0][3])
            model = audit._load_model(path, args.device, False).eval()
            samples = declarations(jobs, args.samples, args.seed)
            rows = evaluate(samples, model, None, args.trials, args.batch, riichi=True)
            report.update(riichi=rows, summary=riichi_outcomes(rows))
        else:
            report["real"] = actual(jobs, boards)
        if (args.grp and not args.forecast) or (args.samples and not args.riichi):
            judge, source = evaluator(args.out, args.step)
            print(f"국 정산 후 순위 보상 추정  {source}")
            report["grp"] = source
        if args.grp and not args.forecast:
            report["calibration"] = calibration(boards, judge)
        if args.samples and not args.riichi:
            print(
                "가상 분기  첫 수 이후 전원 해당 WU로 진행  Q 상위 3패는 리치 선언 제외 패종 기준"
            )
            path = audit._checkpoint(args, jobs[0][3])
            model = audit._load_model(path, args.device, True).eval()
            samples = sample(
                jobs,
                args.samples,
                args.seed,
                audit_dir=args.audit or args.out / f"audit-{args.step:04}",
            )
            rows = evaluate(samples, model, judge, args.trials, args.batch)
            report.update(branches=rows, summary=outcomes(rows, source))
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
