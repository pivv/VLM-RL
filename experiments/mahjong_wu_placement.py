"""Score final-rank probabilities on real WU moves."""

from collections import defaultdict
from functools import lru_cache
from itertools import pairwise

import numpy as np
import torch

from experiments import mahjong_grp as grp
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_review as review
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_display import cells
from experiments.mahjong_wu_scale import WU_UTILITY
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import placement, wt_batch
from vlm_rl.envs.mahjong.policy import FACE


def cached(path, job, moves):
    if not path.is_file():
        return None
    game, _, identity, _ = job
    with np.load(path, allow_pickle=False) as a:
        meta = audit.read(a, "meta")
        if any(meta.get(k) != v for k, v in identity.items() if k != "oracle") or (
            meta.get("game_sha256") != review.digest(game)
        ):
            raise ValueError(f"패보·모델과 다른 분석 기록  {path}")
        if "forecast.placement_features" not in a:
            return None
        positions = audit.read(a, "positions")
        rows = [i for i, p in enumerate(positions) if p["wu"]]
        if [positions[i]["move"] for i in rows] != list(moves):
            raise ValueError(f"WU 행동 순서 불일치  {path}")
        choices = [positions[i]["choices"] for i in rows]
        selected = [move["index"] for move in moves.values()]
        values = a["forecast.placement_features"][rows, selected]
        # Old archives do not record whether the last copy was drawn.
        # Replay before resolving a masked duplicate in such a record.
        if (~values.any(axis=1)).any():
            return None
        rivals = None
        if "forecast.rival_rank_logits" in a:
            raw = a["forecast.rival_rank_logits"][rows, selected]
            rivals = torch.as_tensor(raw).float().softmax(-1).numpy()
        orders = None
        if "forecast.rank_order_logits" in a:
            orders = a["forecast.rank_order_logits"][rows, selected, 0]
        return values, a["greedy"][rows], choices, selected, rivals, orders


def representative(view, index):
    """Use the same visible choice as policy.encode, preserving red and draw status."""
    drawn = view.hand[-1] if view.drawn else None

    def key(choice):
        return (
            choice.kind,
            sorted(FACE[t] for t in choice.tiles),
            choice.kind in ("discard", "riichi") and choice.tiles[0] == drawn,
        )

    actual = key(view.choices[index])
    return next(i for i, c in enumerate(view.choices) if key(c) == actual)


def replay_views(data, moves):
    """Recover selected observations in recorded action order."""
    views = []
    wanted = {id(row) for row in moves.values()}

    def inspect(table, move):
        if id(move) in wanted:
            views.append(table.observation)

    match = data["match"]
    seed = match["seed"]
    result = play_match(
        Table((), seed, 169), seed, 0, data["moves"], None, None, inspect_move=inspect
    )
    if any(result[k] != match[k] for k in ("scores", "ranks")) or len(views) != len(
        moves
    ):
        raise ValueError(f"패보 재생 결과 불일치  {seed}")
    return views


@torch.inference_mode()
def replay(data, moves, model, batch):
    """Replay recorded choices without simulating alternatives or using the critic."""
    views = replay_views(data, moves)
    selected = [
        representative(view, move["index"])
        for view, move in zip(views, moves.values(), strict=True)
    ]
    rows, greedy, rivals, orders = [], [], [], []
    with wt_batch.feature_backend("cpu"):
        for start in range(0, len(views), batch):
            part = views[start : start + batch]
            x = model._inputs(wt_batch.encode_batch(model, part))
            logits, _, forecast = model(x, actor_only=True, forecast_predictions=True)
            features = forecast.placement_features
            if features is None:
                raise ValueError("이 모델은 행동별 순위 확률을 출력하지 않습니다.")
            ix = torch.arange(len(part), device=features.device)
            rows.append(
                features[ix, selected[start : start + len(part)]].float().cpu().numpy()
            )
            if forecast.rival_rank_logits is not None:
                raw = forecast.rival_rank_logits[
                    ix, selected[start : start + len(part)]
                ]
                rivals.append(raw.float().softmax(-1).cpu().numpy())
            if forecast.rank_order_logits is not None:
                raw = forecast.rank_order_logits[
                    ix, selected[start : start + len(part)], 0
                ]
                orders.append(raw.float().cpu().numpy())
            greedy.extend(
                choose_greedy(v.choices, scores[: len(v.choices)], model)
                for v, scores in zip(part, logits.float().cpu(), strict=True)
            )
    choices = [[[c.kind, *map(int, c.tiles)] for c in v.choices] for v in views]
    return (
        np.concatenate(rows),
        greedy,
        choices,
        selected,
        np.concatenate(rivals) if rivals else None,
        np.concatenate(orders) if orders else None,
    )


def scoreboards(match):
    scores = [25000] * 4
    for hand in match["rounds"]:
        yield (8, hand["round"], hand["honba"], *scores)
        scores = hand["scores"]


def reward_rows(match, owners):
    """One row per WU seat per nonterminal hand, even without a decision."""
    for before, after in pairwise(scoreboards(match)):
        for seat, own in enumerate(owners):
            if own:
                yield match["seed"], seat, match["ranks"][seat] - 1, before, after


@torch.inference_mode()
def reward_accuracy(rows, judge):
    seeds, seats, ranks, before, after = map(np.asarray, zip(*rows, strict=True))
    boards, index = np.unique(np.vstack((before, after)), axis=0, return_inverse=True)
    utility = np.asarray(WU_UTILITY) / 1000
    expected = judge(torch.as_tensor(boards)).ranks.numpy() @ utility
    pre, post = (expected[i, seats] for i in np.split(index, 2))
    target = utility[ranks]
    # No advance leaves the prior expectation unchanged. Score both against
    # the same terminal utility, pairing the two lineups of every seed.
    a, b = (pre - target) ** 2, (post - target) ** 2
    return {
        "n": len(rows),
        "before": float(np.sqrt(a.mean())),
        "after": float(np.sqrt(b.mean())),
        "mse_gain": float((a - b).mean()),
        "mse_gain_ci": paired_interval(seeds, a - b),
    }


def extract(data, moves, forecasts):
    match = data["match"]
    rows, greedy, choices, selected, rivals, orders = forecasts
    if orders is not None:
        if orders.shape != (len(rows), 24) or not np.isfinite(orders).all():
            raise ValueError(f"순위 조합 로짓 오류  {match['seed']}")
        # Actor rows start at the acting seat. GRP rows start at initial East.
        ranks = list(match["ranks"])
        targets = [
            placement.ORDERS.index(tuple(ranks[k:] + ranks[:k])) for k in range(4)
        ]
        order_nll = -torch.as_tensor(orders).double().log_softmax(-1).numpy()
    if rivals is not None and (
        rivals.shape != (len(rows), 3, 2, 4) or not np.isfinite(rivals).all()
    ):
        raise ValueError(f"상대 순위 확률 오류  {match['seed']}")
    probs = rows[:, placement.WIDTH : placement.WIDTH + 4].astype(float)
    mass = probs.sum(-1)
    if (probs < 0).any() or not np.allclose(mass, 1, atol=0.005):
        raise ValueError(f"순위 확률 오류  {match['seed']}")
    probs /= mass[:, None]
    hand_probs = None
    if rows.shape[1] == placement.FEATURES + 4:
        hand_probs = rows[:, placement.FEATURES :].astype(float)
        mass = hand_probs.sum(1, keepdims=True)
        if (hand_probs < 0).any() or not np.allclose(mass, 1, atol=0.005):
            raise ValueError(f"국 정산 순위 확률 오류  {match['seed']}")
        hand_probs /= mass
    seen = set()
    boards = list(scoreboards(match))
    if rivals is not None:
        final = np.asarray(match["ranks"]) - 1
        settled = np.asarray(
            [
                [placement.index(h["scores"], s) for s in range(4)]
                for h in match["rounds"]
            ]
        )
    for i, move in enumerate(moves.values()):
        if choices[i][move["index"]] != move["action"]:
            raise ValueError("순위 예측과 실제 행동 불일치")
        if rows[i, placement.EXACT]:
            continue
        seat, deal = move["seat"], move["deal"]
        hand = match["rounds"][deal]
        board = boards[deal]
        scores = board[3:]
        after = boards[deal + 1] if deal + 1 < len(boards) else None
        tags = ["전체"]
        key = (seat, hand["round"])
        if hand["round"] in (6, 7) and key not in seen:
            seen.add(key)
            rank = placement.index(scores, seat) + 1
            tags.append(f"남{hand['round'] - 3}국 {rank}위")
        if move["action"][0] == "riichi":
            tags.append("리치 선언")
        elif (
            move["action"][0] == "discard"
            and ["riichi", *move["action"][1:]] in choices[i]
        ):
            tags.append("같은 패 보류")
        elif move["action"][0] in ("chi", "pon", "daiminkan"):
            tags.append("부로")
        yield (
            match["seed"],
            board,
            seat,
            match["ranks"][seat] - 1,
            probs[i],
            tags,
            greedy[i] == selected[i],
            (placement.index(hand["scores"], seat), hand_probs[i])
            if hand_probs is not None
            else None,
            after,
            (final, settled[deal], rivals[i]) if rivals is not None else None,
            (targets[0], order_nll[i, targets[seat]]) if orders is not None else None,
        )


def metrics(p, y):
    target = np.eye(4)[y]
    last = y == 3
    return {
        "n": len(y),
        "top1": float((p.argmax(1) == y).mean()),
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
        "brier": float(((p - target) ** 2).sum(1).mean()),
        "predicted": p.mean(0).tolist(),
        "actual": target.mean(0).tolist(),
        "brier4": float(((p[:, 3] - last) ** 2).mean()),
        "auc4": auc(last, p[:, 3]) if last.any() and not last.all() else None,
    }


def paired_interval(seeds, differences):
    """Resample both lineups of each seed together, retaining all moves of that seed."""
    _, index = np.unique(seeds, return_inverse=True)
    counts = np.bincount(index)
    if len(counts) < 2:
        return None
    sums = np.bincount(index, weights=differences)
    # A fresh GRP cohort can span 8192+ seeds. Bound bootstrap scratch space
    # while preserving the exact resampling sequence for historical audits.
    rng = np.random.default_rng(1222)
    delta = np.empty(2000)
    batch = max(1, 1_000_000 // len(counts))
    for start in range(0, len(delta), batch):
        chunk = delta[start : start + batch]
        draws = rng.integers(len(counts), size=(len(chunk), len(counts)))
        chunk[:] = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(delta, [0.025, 0.975]).tolist()


def boundaries(seeds, seats, y, before, action, after, judge, current=None, joint=None):
    """One common set of actions. Never reveal a terminal result to the GRP."""
    ix = np.array([i for i, board in enumerate(after) if board is not None], dtype=int)
    if not len(ix):
        return {}
    boards, inv = np.unique([after[i] for i in ix], axis=0, return_inverse=True)
    settled = judge(torch.as_tensor(boards))
    post = settled.ranks.numpy()[inv, seats[ix]].astype(float)
    truth = y[ix]
    utility = np.asarray(WU_UTILITY) / 1000
    errors = {}
    report = {}
    if joint is not None:
        pre, pre_indices, targets, actor_nll = joint
        targets = targets[ix]
        a = -pre.double().log_softmax(-1).numpy()[pre_indices[ix], targets]
        b = -settled.order_logits.double().log_softmax(-1).numpy()[inv, targets]
        p = actor_nll[ix]
        report["orders"] = {
            "n": len(ix),
            "before": float(a.mean()),
            "action": float(p.mean()),
            "after": float(b.mean()),
            "action_minus_before_ci": paired_interval(seeds[ix], p - a),
            "after_minus_action_ci": paired_interval(seeds[ix], b - p),
        }
    for key, pred in (("before", before[ix]), ("action", action[ix]), ("after", post)):
        errors[key] = (pred[:, 3] - (truth == 3)) ** 2
        report[key] = dict(
            metrics(pred, truth),
            rmse=float(np.sqrt(np.mean((pred @ utility - utility[truth]) ** 2))),
        )
    # Compare both rank-persistence baselines with the same final outcome.
    post_order = (-boards[:, 3:]).argsort(kind="stable").argsort()
    report["post_rank_top1"] = float((post_order[inv, seats[ix]] == truth).mean())
    if current is not None:
        report["current_top1"] = float((current[ix] == truth).mean())
    for key in ("action", "before"):
        report[key]["after_delta4_ci"] = paired_interval(
            seeds[ix], errors["after"] - errors[key]
        )
    return report


def hand_accuracy(pred, truth, current, seeds):
    result = metrics(pred, truth)
    baseline = metrics(current, truth)
    result["current_top1"] = baseline["top1"]
    result["current_brier4"] = baseline["brier4"]
    hit = (pred.argmax(1) == truth).astype(float)
    result["gain_ci"] = paired_interval(seeds, hit - (current.argmax(1) == truth))
    return result


@torch.inference_mode()
def summarize(observations, judge):
    seeds, boards, seats, y, p, tags, matched, hand, after, rivals, orders = zip(
        *observations, strict=True
    )
    has_hand = np.array([row is not None for row in hand])
    seeds, seats, y, p = map(np.asarray, (seeds, seats, y, p))
    boards, inv = np.unique(boards, axis=0, return_inverse=True)
    x = torch.as_tensor(boards)
    current = (-x[:, 3:]).argsort(stable=True).argsort()
    estimates = {
        "현재 순위": torch.eye(4)[current],
        "진행도": torch.stack([grp.proxy(x, u.tolist())[1] for u in torch.eye(4)], -1),
    }
    joint = None
    if judge is not None and judge != grp.PROGRESS:
        prediction = judge(x)
        estimates["GRP"] = prediction.ranks
        if any(o is not None for o in orders):
            if any(o is None for o in orders):
                raise ValueError("한 대결에 좌석별 순위와 24조합 기록이 섞여 있습니다")
            targets, nll = zip(*orders, strict=True)
            joint = prediction.order_logits, inv, np.asarray(targets), np.asarray(nll)
    baseline = {k: v.numpy()[inv, seats].astype(float) for k, v in estimates.items()}
    groups = defaultdict(list)
    for i, names in enumerate(tags):
        for name in names:
            groups[name].append(i)
    result = {}
    for key, ix in groups.items():
        row = metrics(p[ix], y[ix])
        row["baseline"] = {}
        for name, predictions in baseline.items():
            base = metrics(predictions[ix], y[ix])
            diff = (p[ix, 3] - (y[ix] == 3)) ** 2 - (
                predictions[ix, 3] - (y[ix] == 3)
            ) ** 2
            base["delta4_ci"] = paired_interval(seeds[ix], diff)
            row["baseline"][name] = base
        now = baseline["현재 순위"][ix, 3]
        if "GRP" in baseline:
            gain = (baseline["GRP"][ix, 3] - (y[ix] == 3)) ** 2 - (
                now - (y[ix] == 3)
            ) ** 2
            row["baseline"]["GRP"]["vs_current_ci"] = paired_interval(seeds[ix], gain)
        if has_hand[ix].any():
            indices = np.asarray(ix)[has_hand[ix]]
            truth, pred = zip(*(hand[i] for i in indices), strict=True)
            row["hand_end"] = hand_accuracy(
                np.asarray(pred),
                np.asarray(truth),
                baseline["현재 순위"][indices],
                seeds[indices],
            )
        result[key] = row
    report = {"groups": result, "matched": int(sum(matched)), "pairs": len(set(seeds))}
    if "GRP" in baseline:
        report["boundaries"] = boundaries(
            seeds,
            seats,
            y,
            baseline["GRP"],
            p,
            after,
            judge,
            current=baseline["현재 순위"].argmax(1),
            joint=joint,
        )
    if any(v is not None for v in rivals):
        if any(v is None for v in rivals):
            raise ValueError("같은 대결에 내 좌석과 네 좌석 순위 기록이 섞여 있습니다")
        final, settled, pred = (np.asarray(x) for x in zip(*rivals, strict=True))
        other = (seats[:, None] + np.arange(1, 4)) % 4
        indices = np.arange(len(seats))[:, None], other
        now = estimates["현재 순위"].numpy()[inv[:, None], other]
        truth, end = final[indices], settled[indices]

        def rival_scores(cols):
            scores = pred[:, cols].reshape(-1, 2, 4)
            base = now[:, cols].reshape(-1, 4)
            target = truth[:, cols].ravel()
            outcome = metrics(scores[:, 0], target)
            outcome["current_top1"] = float((base.argmax(1) == target).mean())
            return {
                "final": outcome,
                "hand_end": hand_accuracy(
                    scores[:, 1], end[:, cols].ravel(), base, seeds.repeat(len(cols))
                ),
            }

        report["rivals"] = rival_scores([0, 1, 2])
        report["relative_seats"] = {
            label: rival_scores([i]) for i, label in enumerate(("하가", "대면", "상가"))
        }
    return report


def display(reports):
    print("실제 WU 선택 → 반장 최종 순위  강제·순위 확정 화료 제외  전체는 행동 기준")
    print("남3·4국은 시작 순위별로 좌석당 첫 평가 행동만 집계  기준은 국 시작 점수판")
    for name, report in reports.items():
        rows = report["groups"]
        all_moves = rows["전체"]
        reference = "GRP" if "GRP" in all_moves["baseline"] else "진행도"
        print(
            f"\n{name}  {report['pairs']}쌍  행동 재현 {report['matched']:,}/{all_moves['n']:,}  저장값 사용 {report['cached_games']}반장"
        )
        if report["matched"] != all_moves["n"]:
            print("재현 불일치 포함. 점수는 패보에서 실제로 선택한 행동 기준.")
        rates = "  ".join(
            f"{rank}위 {expected:.1%}/{observed:.1%}"
            for rank, (expected, observed) in enumerate(
                zip(all_moves["predicted"], all_moves["actual"], strict=True), 1
            )
        )
        print(f"전체 예상/실제  {rates}")
        late = {f"남{r}국 {s}위": s for r in (3, 4) for s in (3, 4)}
        print(
            "현재는 국 시작 순위 유지. 고정 Brier4는 각 행의 실제 4위 비율로 고정한 표본 내 최저 오차"
        )
        print(
            f"조건              건수  WU적중  현재적중   NLL   4위 예상/실제    AUC4   Brier4  {reference} Brier4  현재 Brier4  고정 Brier4"
        )
        for kind in ["전체", "리치 선언", "같은 패 보류", "부로", *late]:
            if kind not in rows:
                continue
            r = rows[kind]
            rate = r["actual"][3]
            current = r["baseline"].get("현재 순위")
            if current is not None:
                hit, brier = current["top1"], current["brier4"]
            elif kind in late:
                # Also works with archived summaries without per-move boards.
                hit = r["actual"][late[kind] - 1]
                brier = 1 - rate if late[kind] == 4 else rate
            else:
                hit = brier = None
            hit_text = "-" if hit is None else f"{hit:.1%}"
            brier_text = "-" if brier is None else f"{brier:.4f}"
            score = "-" if r["auc4"] is None else f"{r['auc4']:.3f}"
            print(
                f"{kind}{' ' * (16 - cells(kind))}{r['n']:6,}  {r['top1']:6.1%}  {hit_text:>7}  {r['nll']:5.3f}  "
                f"{r['predicted'][3]:6.1%}/{rate:6.1%}  {score:>5}   "
                f"{r['brier4']:.4f}   {r['baseline'][reference]['brier4']:.4f}   "
                f"{brier_text:>9}   {rate * (1 - rate):9.4f}"
            )
        base = all_moves["baseline"][reference]
        print(
            f"전체 4분류 Brier  WU {all_moves['brier']:.4f}  {reference} {base['brier']:.4f}"
        )
        now = all_moves["baseline"].get("현재 순위")
        if now and now["delta4_ci"] is not None:
            low, high = now["delta4_ci"]
            diff = all_moves["brier4"] - now["brier4"]
            print(
                f"4위 Brier 차이 WU−현재 순위  {diff:+.4f}  시드 쌍 95% CI [{low:+.4f}, {high:+.4f}]"
            )
        if base.get("vs_current_ci") is not None:
            low, high = base["vs_current_ci"]
            diff = base["brier4"] - all_moves["baseline"]["현재 순위"]["brier4"]
            print(
                f"4위 Brier 차이 GRP−현재 순위  {diff:+.4f}  시드 쌍 95% CI [{low:+.4f}, {high:+.4f}]"
            )
        if "hand_end" in all_moves:
            h = all_moves["hand_end"]
            print(
                f"국 정산 직후 순위  {h['n']:,}건  적중률 {h['top1']:.1%}  NLL {h['nll']:.3f}  4위 Brier {h['brier4']:.4f}  국 시작 순위 {h['current_brier4']:.4f}"
            )
            if "current_top1" in h:
                print(
                    f"국 정산 적중  국 시작 순위 유지 {h['current_top1']:.1%}  WU {h['top1']:.1%}  차이 {100 * (h['top1'] - h['current_top1']):+.2f}%p"
                )
        if b := report.get("boundaries"):
            if order := b.get("orders"):
                print(
                    f"반장 최종 24조합 NLL  마지막 국 제외 {order['n']:,}건  국 전 GRP {order['before']:.4f}  WU {order['action']:.4f}  국 후 GRP {order['after']:.4f}"
                )
            print(
                f"반장 최종 적중  마지막 국 제외 {b['action']['n']:,}건  국 전 GRP {b['before']['top1']:.1%}  WU {b['action']['top1']:.1%}  국 후 GRP {b['after']['top1']:.1%}"
            )
        if r := report.get("rivals"):
            for key, label in (("hand_end", "국 정산"), ("final", "반장 최종")):
                v = r[key]
                print(
                    f"상대 세 자리 {label}  {v['n']:,}건  국 시작 순위 유지 {v['current_top1']:.1%}  WU {v['top1']:.1%}  NLL {v['nll']:.3f}  4위 Brier {v['brier4']:.4f}"
                )
        ci = base["delta4_ci"]
        if ci:
            print(
                f"4위 Brier 차이 WU−{reference}  {all_moves['brier4'] - base['brier4']:+.4f}  시드 쌍 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            )
    print(
        "Brier·NLL은 낮을수록 좋음. 선언과 보류는 서로 다른 국면이므로 행동 효과는 미측정."
    )


def evaluate(args, jobs, read_game, judge, *, model_factory=None, display_results=True):
    @lru_cache(maxsize=1)
    def model():
        if model_factory is not None:
            return model_factory()
        path = audit._checkpoint(args, jobs[0][3])
        return audit._load_model(path, args.device, False).eval()

    folder = args.audit or args.out / f"audit-{args.step:04}"
    by_rival = defaultdict(list)
    for job in jobs:
        by_rival[job[2]["opponent"]].append(job)
    reports = {}
    for name, games in by_rival.items():
        observations, rewards = [], []
        hits = 0
        for j, job in enumerate(games):
            if j == 1 or j % 8 == 0:
                print(
                    f"{name} 순위 예측 점검  {j}/{len(games)}반장  저장값 {hits}",
                    flush=True,
                )
            data, owners = read_game(job)
            if judge is not None and judge != grp.PROGRESS:
                rewards.extend(reward_rows(data["match"], owners))
            moves = {
                i: r
                for i, r in enumerate(data["moves"])
                if owners[r["seat"]] and not r["forced"]
            }
            if not moves:
                continue
            forecasts = cached(folder / name / (job[0].stem + ".npz"), job, moves)
            if forecasts is None:
                forecasts = replay(data, moves, model(), args.batch)
            else:
                hits += 1
            observations.extend(extract(data, moves, forecasts))
        if not observations:
            raise ValueError(f"{name} 평가 가능한 WU 행동 없음")
        reports[name] = dict(summarize(observations, judge), cached_games=hits)
        if rewards:
            reports[name]["reward"] = reward_accuracy(rewards, judge)
    if display_results:
        display(reports)
    return reports
