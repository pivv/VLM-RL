"""Localize errors in WU discard forecasts using pre-discard arena archives."""

import numpy as np


def lowest(score, allowed, picked):
    """Retain the original discard on ties. No labels enter this rule."""
    best = np.where(allowed, score, np.inf).argmin(1)
    rows = np.arange(len(best))
    return np.where(score[rows, picked] <= score[rows, best] + 1e-6, picked, best)


def web_checkpoint():
    from play.mahjong.model import CHECKPOINTS, model_dir

    # Keep the original web player files intact. Newer readers require a ZIP archive.
    legacy = model_dir() / CHECKPOINTS[1]
    path = legacy.with_suffix(".pt")
    if not path.is_file() and legacy.is_file():
        path = legacy
    if not path.is_file():
        raise SystemExit(
            f"웹 AI 가중치 없음  {path}\n"
            "bash scripts/mahjong_wu.sh prepare-web 으로 받은 뒤 다시 실행하세요.\n"
            "다른 경로에 있다면 MAHJONG_MODEL_DIR을 설정하세요."
        )
    return path


def load_web(device):
    """Only Thrown 0 is needed for tenpai and the 34 waits."""
    import pickle

    import torch

    from play.mahjong.model import (
        CHECKPOINTS,
        SimpleDeepAIPlayer,
        ThrownModel,
        model_dir,
    )

    path = web_checkpoint()
    if device == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if path != model_dir() / CHECKPOINTS[1]:
            raise
        raise SystemExit(
            f"기존 웹 AI 가중치를 읽을 수 없습니다  {path}\n"
            "bash scripts/mahjong_wu.sh prepare-web 을 실행해 ZIP 형식 가중치를 설치하세요."
        ) from exc
    net = ThrownModel(0)
    net.load_state_dict(state)
    return SimpleDeepAIPlayer(device, None, net.eval().to(device), None)


def web_predictions(bot, game, positions, ids):
    """Run Thrown 0 before either player's archived voluntary cuts."""
    import torch

    from experiments.mahjong_pairs import play_match
    from play.mahjong.table import Table

    seed = game["match"]["seed"]
    at = {positions[i]["move"]: j for j, i in enumerate(ids)}
    result = np.empty((len(ids), 3, 35), dtype=np.float32)
    moves = game["moves"]
    step = 0
    seen = 0

    def inspect(table, row):
        nonlocal step, seen
        j = at.get(step)
        step += 1
        if j is None:
            return
        p = positions[ids[j]]
        if list(table.observation.hand) != p["hand"]:
            raise ValueError("changed hand during web replay")
        inputs, last, _, _ = bot.thrown_inputs(table.turn, table.board)
        _, _, ready, wait, *_ = bot.netThrown0(*inputs)
        # Row zero is the discarder. Select each seat's own last river event.
        logits = torch.cat((ready.unsqueeze(-1), wait), dim=-1)
        result[j] = logits[last][1:].sigmoid().cpu().numpy()
        seen += 1

    with torch.inference_mode():
        replay = play_match(
            Table((), seed, 169), seed, 0, moves, None, None, inspect_move=inspect
        )
    if seen != len(ids) or replay["scores"] != game["match"]["scores"]:
        raise ValueError("incomplete web comparison or changed settlement")
    if not np.isfinite(result).all():
        raise ValueError("nonfinite web forecast")
    return result


def suji_scores(safety, face):
    """Full suji and honors, half suji, then no suji. Only own discards count."""
    from vlm_rl.envs.mahjong.safety import RIVER

    river = safety == RIVER
    rank = face % 9
    lower = np.take_along_axis(river, (face - 3).clip(0), axis=2)
    upper = np.take_along_axis(river, (face + 3).clip(max=33), axis=2)
    full = (face >= 27) | (((rank < 3) | lower) & ((rank > 5) | upper))
    half = ((rank >= 3) & lower) | ((rank <= 5) & upper)
    return np.where(full, 1, np.where(half, 2, 3))


def rank_pairs(c, eligible, legal, scores):
    """Equal weight per decision/seat with both a hit and a miss among unknowns."""
    pairs = (eligible & legal)[..., :, None] & (eligible & ~legal)[..., None, :]
    n = pairs.sum((-2, -1))
    mixed = n > 0
    c["n"] += int(mixed.sum())
    size = eligible.sum(-1)
    compare = size > 1
    c["decisions"] += int(compare.sum())
    c["uniform"] += float(((eligible & legal).sum(-1)[compare] / size[compare]).sum())
    for key, values in scores.items():
        # Equal mass across ties, including the public rule with many ties.
        best = np.where(eligible, values, np.inf).min(-1, keepdims=True)
        chosen = eligible & (values <= best + 1e-6)
        c[key + "_min"] += float(
            ((chosen & legal).sum(-1)[compare] / chosen.sum(-1)[compare]).sum()
        )
        delta = values[..., :, None] - values[..., None, :]
        correct = ((delta > 0) + 0.5 * (delta == 0)) * pairs
        c[key] += float((correct.sum((-2, -1))[mixed] / n[mixed]).sum())


def calibration(c, forecast, truth):
    c["n"] += len(truth)
    c["predicted"] += float(forecast.sum(dtype=float))
    c["actual"] += float(truth.sum(dtype=float))
    c["absolute"] += float(np.abs(forecast - truth).sum(dtype=float))
    c["square"] += float(np.square(forecast.astype(float) - truth).sum())
    c["actual_square"] += float(np.square(truth.astype(float)).sum())


def ron_pairs(c, valid, price, paid, yaku):
    """One unordered pair per two legal tile types against the same player."""
    from vlm_rl.envs.mahjong.constants import YAKUS

    # A single wait contributes to point calibration, never to ranking.
    multi = valid.sum(-1) >= 2
    c["seats"] += int(multi.sum())
    if not multi.any():
        return
    left, right = np.triu_indices(valid.shape[-1], k=1)
    keep = valid[multi]
    row, pair = np.nonzero(keep[:, left] & keep[:, right])
    a, b = left[pair], right[pair]
    cost = paid[multi].astype(float)
    forecast = price[multi].astype(float)
    truth = cost[row, a] - cost[row, b]
    pred = forecast[row, a] - forecast[row, b]
    changed = truth != 0
    c["pairs"] += len(row)
    c["different_price"] += int(changed.sum())
    c["correct"] += int(((pred * truth) > 0).sum())
    c["tied"] += int(((pred == 0) & changed).sum())
    c["gap_absolute_error"] += float(np.abs(pred - truth).sum())
    c["gap_zero_error"] += float(np.abs(truth).sum())
    # Compare yaku presence only. Bonus tile counts may change the price
    # even when the actual yaku do not change.
    bits = yaku[multi]
    delta = (bits[row, a] ^ bits[row, b]) & ((1 << YAKUS.index("dora")) - 1)
    c["different_yaku"] += int(np.count_nonzero(delta))
    c["different_both"] += int(np.count_nonzero(changed & (delta != 0)))


def diagnose(
    out, x, selected, own, reached, view, p, ready_truth, safety, archived, web=None
):
    """Evaluate either player's hand. Always consider all seats in discard scores."""
    allowed, picked = x["allowed"][selected], x["picked"][selected]
    rows = np.arange(len(picked))
    legal, risk = x["legal"][selected], x["risk"][selected]
    price, paid = x["price"][selected], x["payment"][selected]
    face = x["faces"][selected, None]
    unknown = np.take_along_axis(safety, face, axis=2) == 0
    wait = np.take_along_axis(p[..., 1:35], face, axis=2)
    conditional = p[..., 35:49]
    # Use the archived physical action, including the played variant for a five.
    inputs = archived[rows[:, None], x["actions"][selected]].swapaxes(1, 2)
    check = out["inputs"]
    check["n"] += int(allowed.sum()) * 3
    for key, original, decoded in (
        ("risk", inputs[..., 0], risk),
        ("expected", inputs[..., 1], risk * price / 8000),
    ):
        errors = np.abs(original - decoded).transpose(0, 2, 1)[allowed]
        if not np.isfinite(errors).all():
            raise ValueError("nonfinite risk or cost in the archived input comparison")
        check[key] += int((errors > 1e-5).sum())
        check[key + "_max"] = max(check[key + "_max"], float(errors.max(initial=0)))
    check["safe_legal"] += int((~unknown & legal & allowed[:, None]).sum())

    # Keep ties at the observed action. Substituting true readiness is diagnostic
    # only. No alternative is selected using the actual waits, offers or points.
    total = risk.sum(1)
    shape = x["shanten"][selected]
    preserve = allowed & (shape <= shape[rows, picked, None])
    minimum = lowest(total, allowed, picked)
    cheapest = lowest((risk * price).sum(1), allowed, picked)
    offers = legal.any(1)
    actual = offers[rows, picked]
    rankings = {"suji": suji_scores(safety, face), "wait": wait, "ron": conditional}
    choices = [
        ("played", picked),
        ("wait", lowest((p[..., :1] * wait * unknown).sum(1), allowed, picked)),
        ("flat", lowest((conditional * unknown).sum(1), allowed, picked)),
        ("min", minimum),
        ("min_preserve", lowest(total, preserve, picked)),
        (
            "public",
            lowest(
                (
                    np.where(reached[..., None], 1, p[..., :1]) * conditional * unknown
                ).sum(1),
                allowed,
                picked,
            ),
        ),
        ("riichi", lowest((risk * reached[..., None]).sum(1), allowed, picked)),
        (
            "true_ready",
            lowest((ready_truth * conditional * unknown).sum(1), allowed, picked),
        ),
        ("price", cheapest),
    ]
    if web is not None:
        rankings["web"] = np.take_along_axis(web[..., 1:], face, axis=2)
        web_wait = rankings["web"] * unknown
        for key, ready in (
            ("web", web[..., :1]),
            ("web_public", np.where(reached[..., None], 1, web[..., :1])),
            ("web_wu", np.where(reached[..., None], 1, p[..., :1])),
        ):
            web_risk = (ready * web_wait).sum(1)
            choices.append((key, lowest(web_risk, allowed, picked)))
            if key == "web":
                choices.append(("web_preserve", lowest(web_risk, preserve, picked)))
    for key, slot in choices:
        active = reached.any(1) if key == "riichi" else np.ones_like(actual)
        hit = legal[rows, :, slot] & active[:, None]
        internal, external = (hit & own).any(1), (hit & ~own).any(1)
        danger = internal | external
        c = out[key]
        c["n"] += int(active.sum())
        c["changed"] += int((active & (slot != picked)).sum())
        c["exposed"] += int(danger.sum())
        c["riichi"] += int((hit & reached).any(1).sum())
        c["rival_only"] += int((external & ~internal).sum())
        c["wu_only"] += int((internal & ~external).sum())
        c["both"] += int((external & internal).sum())
        c["avoided"] += int((active & actual & ~danger).sum())
        c["new"] += int((~actual & danger).sum())
        c["points"] += float(paid[rows, :, slot][active].sum())
        if key in ("played", "min", "price"):
            # Same unit as the sum of seat risks, even with simultaneous offers.
            calibration(out[key + "_offers"], total[rows, slot], hit.sum(1))
    before, after = offers[rows, minimum], offers[rows, cheapest]
    switch = out["price_switch"]
    switch["n"] += int((minimum != cheapest).sum())
    switch["avoided"] += int((before & ~after).sum())
    switch["new"] += int((~before & after).sum())

    for key, seats in (
        ("rival_riichi", ~own & reached),
        ("wu_riichi", own & reached),
        ("rival_other", ~own & ~reached),
        ("wu_other", own & ~reached),
    ):
        mask = seats[..., None] & allowed[:, None] & unknown
        rank_pairs(out[key], mask, legal, rankings)
    valid = view[..., None] & allowed[:, None] & legal
    calibration(out["cost"], price[valid], paid[valid])
    if "ron_yaku" in x:
        ron_pairs(out["ron_pairs"], valid, price, paid, x["ron_yaku"][selected])
    for key, lo, hi in BANDS:
        keep = valid & (price >= lo) & (price < hi)
        calibration(out[key], price[keep], paid[keep])


BANDS = (
    ("<4000", 0, 4000),
    ("4000~5999", 4000, 6000),
    ("6000~7999", 6000, 8000),
    ("8000+", 8000, np.inf),
)


def show_diagnosis(out, name, target):
    if not out["played"]["n"]:
        print("해당 WU 타패 없음")
        return
    check = out["inputs"]
    print(
        f"행동별 입력 대조  {check['n']:,}건  불일치 확률 {check['risk']:,}  "
        f"기대 실점 {check['expected']:,}  안전 표시 중 론 가능 {check['safe_legal']:,}"
    )
    print("WU 타패  세 자리 전체의 즉시 론 가능  외부는", name, "  WU는 다른 WU 좌석")
    print(
        "선택 기준       타패   노출   외부만   WU만   양쪽   리치자 포함   회피   신규   점/타"
    )
    for key, title in (
        ("played", "실제 타패"),
        ("wait", "대기 최저"),
        ("flat", "텐파이 제외"),
        ("min", "론 최저"),
        ("public", "리치 확정"),
        ("riichi", "리치자만"),
        ("true_ready", "실제 텐파이"),
        ("price", "실점 최저"),
        ("web", "웹 대기"),
        ("web_public", "웹 리치 확정"),
        ("web_wu", "웹 대기+WU"),
    ):
        c = out.get(key)
        if c and c["n"]:
            print(
                f"{title:<9} {c['n']:6,} {c['exposed']:6,} {c['rival_only']:6,} "
                f"{c['wu_only']:6,} {c['both']:6,} {c['riichi']:10,} {c['avoided']:6,} "
                f"{c['new']:6,} {c['points'] / c['n']:7.1f}"
            )
    print("리치 확정은 선언자의 텐파이만 1로 고정. 리치자만은 리치 중에만 집계.")
    print("실제 텐파이는 텐파이 확률에만 정답을 대입. 점/타는 즉시 론 노출액.")
    if "web" in out:
        print(
            "웹 대기는 웹 AI의 텐파이 × 대기. 웹 대기+WU는 리치 확정 후 비리치에 WU 텐파이를 적용."
        )
    c = out["price_switch"]
    print(
        f"론 최저 → 실점 최저  변경 {c['n']:,}타  노출 회피 {c['avoided']:,}  신규 {c['new']:,}"
    )
    print("론 가능 좌석 수 합계  예측 / 실제", end="")
    for key, title in (
        ("played", "실제 타패"),
        ("min", "론 최저"),
        ("price", "실점 최저"),
    ):
        c = out[key + "_offers"]
        print(f"  {title} {c['predicted']:.1f}/{c['actual']:.0f}", end="")
    print(
        "\n상대 한 명씩 미확인패 2종 이상  최저 선택 시 그 상대의 론 가능률  동률 균등"
    )
    print("같은 손패 안의 AUC는 론 가능패와 회피패가 모두 있는 경우  동률 0.5")
    methods = [("suji", "스지·자패"), ("wait", "WU 대기"), ("ron", "WU 론")]
    if "web" in out:
        methods.append(("web", "웹 대기"))
    for key, title in (
        ("rival_riichi", name + " 리치"),
        ("wu_riichi", "WU 리치"),
        ("rival_other", name + " 비리치"),
        ("wu_other", "WU 비리치"),
    ):
        c = out[key]
        n = c["n"]
        if m := c["decisions"]:
            print(
                f"  {title} {m:,}건  균등 {c['uniform'] / m:.2%}  "
                + "  ".join(f"{label} {c[k + '_min'] / m:.2%}" for k, label in methods)
            )
        if n:
            print(
                f"    손패 내 AUC {n:,}건  "
                + "  ".join(f"{label} {c[k] / n:.2%}" for k, label in methods)
            )
    print(
        f"론 가능 후보 실점  대상 {target}  예상 점수로 구간 분류  표본 / 예상 / 실제 / MAE"
    )
    for key in ["cost", *(k for k, _, _ in BANDS)]:
        c = out[key]
        if n := c["n"]:
            print(
                f"  {'전체' if key == 'cost' else key}  {n:,}  {c['predicted'] / n:,.0f}점  "
                f"{c['actual'] / n:,.0f}점  {c['absolute'] / n:,.0f}점"
            )
    c = out["cost"]
    if c["n"] and (sst := c["actual_square"] - c["actual"] ** 2 / c["n"]) > 0:
        print(f"실점 R²  {1 - c['square'] / sst:.3f}  0은 이 표본 평균으로 고정한 경우")
    elif not c["n"]:
        print("  론 가능 표본 없음")
    pairs = out.get("ron_pairs")
    if pairs is not None:
        n = pairs["pairs"]
        diff = pairs["different_price"]
        print(
            f"동일 상대 복수 론패  {pairs['seats']:,}자리·국면  {n:,}쌍  "
            f"실점 차이 {diff:,}쌍  역 구성 차이(도라 제외) {pairs['different_yaku']:,}쌍  "
            f"둘 다 {pairs['different_both']:,}쌍"
        )
        if n:
            accuracy = (
                f"{(pairs['correct'] + 0.5 * pairs['tied']) / diff:.1%}"
                if diff
                else "-"
            )
            print(
                f"실점이 다른 쌍의 고점 판별률 {accuracy}  전체 실점 차이 MAE "
                f"{pairs['gap_absolute_error'] / n:,.0f}점  차이 0점으로 고정 시 {pairs['gap_zero_error'] / n:,.0f}점"
            )


MATCHED = {
    "played": "실제 타패",
    "wait": "WU 대기",
    "min": "WU 론",
    "min_preserve": "WU 론·제한",
    "public": "WU 리치 확정",
    "price": "WU 실점",
    "web": "웹 대기",
    "web_preserve": "웹 대기·제한",
    "web_public": "웹 리치 확정",
    "web_wu": "웹 대기+WU",
}


def snapshot(out):
    """Cumulative counts after both games of one seat-swapped seed."""
    return {
        "n": out["played"]["n"],
        **{key: out[key]["exposed"] for key in MATCHED if key in out},
    }


def matched_stats(snapshots):
    """Paired exposure differences on the same hands, clustered by seed pair."""
    totals = snapshots[-1]
    if not totals["n"]:
        return {}
    counts = np.diff(
        np.array([[s.get(k, 0) for k in totals] for s in snapshots]), axis=0, prepend=0
    )
    n = len(counts)
    result = {
        "totals": totals,
        "pairs": counts.tolist(),
        "columns": list(totals),
        "ci_pp": {},
    }
    if np.count_nonzero(counts[:, 0]) < 2:
        return result
    weights = np.random.default_rng(1222).multinomial(n, np.full(n, 1 / n), 5000)
    draws = weights @ counts
    draws = draws[draws[:, 0] > 0]
    played = result["columns"].index("played")
    for j, key in enumerate(totals):
        if key not in ("n", "played"):
            pp = 100 * (draws[:, j] - draws[:, played]) / draws[:, 0]
            result["ci_pp"][key] = np.percentile(pp, [2.5, 97.5]).tolist()
    return result


def show_matched(matched):
    print(
        "같은 손패에서 세 상대 중 한 명 이상 론 가능  실제 선택 대비 차이와 시드 쌍 95% CI"
    )
    for side, data in matched.items():
        if not data:
            print(f"  {side} 해당 타패 없음")
            continue
        totals = data["totals"]
        n = totals["n"]
        print(
            f"  {side} 차례  실제 {totals['played']:,}/{n:,} ({totals['played'] / n:.2%})"
        )
        for key, title in MATCHED.items():
            if key == "played" or key not in totals:
                continue
            interval = ""
            if bounds := data["ci_pp"].get(key):
                interval = f"  [{bounds[0]:+.2f}, {bounds[1]:+.2f}]"
            diff = 100 * (totals[key] - totals["played"]) / n
            print(
                f"    {title:<10} {totals[key]:6,} ({totals[key] / n:6.2%})  {diff:+.2f}%p{interval}"
            )
    print(
        "제한은 실제 타패보다 샨텐을 악화시키지 않는 후보만 비교. 동률은 실제 선택 우선.\n"
        "즉시 론 가능만 비교하며 타점·유효패 손실과 최종 순위는 미반영."
    )


class ForecastScores:
    """Pool scores before ranking. Averaging per-game AUC loses cross-game pairs."""

    def __init__(self):
        self.rows = {}
        self.strata = {}

    def add(self, group, task, keep, truth, wu, web=None, *, strata=None):
        valid = keep & ((truth == 0) | (truth == 1))
        if valid.any():
            if strata is not None:
                self.strata.setdefault((group, task), []).append(strata[valid])
            columns = [truth[valid], wu[valid]]
            if web is not None:
                columns.append(web[valid])
            self.rows.setdefault((group, task), []).append(
                np.stack(columns).astype(np.float32, copy=False)
            )

    def summarize(self):
        from experiments.mahjong_opponent_probe import auc

        result = {}
        for (group, task), parts in self.rows.items():
            y, *scores = np.concatenate(parts, axis=1)
            positive = int(y.sum())
            item = {"n": len(y), "positive": positive}
            strata = self.strata.get((group, task))
            comparisons = []
            if strata and len(strata) == len(parts):
                codes = np.concatenate(strata)
                for code in np.unique(codes):
                    within = codes == code
                    n = int(y[within].sum())
                    pairs = n * (int(within.sum()) - n)
                    if pairs:
                        comparisons.append((within, pairs))
                item["matched_pairs"] = sum(k for _, k in comparisons)
            for key, score in zip(("wu", "web"), scores):
                if not np.isfinite(score).all():
                    raise ValueError(f"nonfinite {group} {task} {key} forecast")
                base = positive / len(y) * (1 - positive / len(y))
                brier = float(np.mean((score - y) ** 2, dtype=float))
                item[key] = {
                    "auc": auc(y, score) if base else None,
                    "brier": brier,
                    "skill": 1 - brier / base if base else None,
                    "mean": float(score.mean(dtype=float)),
                }
                if task == "tenpai" and group.endswith("_other"):
                    predicted = score >= 0.5
                    item[key]["predicted"] = int(predicted.sum())
                    item[key]["hits"] = int(y[predicted].sum())
                    if comparisons:
                        item[key]["matched_auc"] = (
                            sum(
                                k * auc(y[take], score[take]) for take, k in comparisons
                            )
                            / item["matched_pairs"]
                        )
            result.setdefault(group, {})[task] = item
        return result


def collect_scores(
    scores, x, selected, own, reached, view, p, y, safety, web, detailed, *, strata=None
):
    """Same public inputs and labels for both predictors at WU decisions only."""
    allowed = x["allowed"][selected, None]
    face = x["faces"][selected, None]
    unknown = np.take_along_axis(safety, face, axis=2) == 0
    ready = y[..., :1] == 1
    wait = p[..., 1:35]
    ron = p[..., 35:49]
    wu_wait = np.take_along_axis(wait, face, axis=2)
    web_wait = None if web is None else np.take_along_axis(web[..., 1:], face, axis=2)
    groups = {"target": view}
    if detailed:
        groups.update(
            {
                "rival_riichi": ~own & reached,
                "wu_riichi": own & reached,
                "rival_other": ~own & ~reached,
                "wu_other": own & ~reached,
            }
        )
    for group, seats in groups.items():
        mask = seats[..., None]
        scores.add(
            group,
            "tenpai",
            seats,
            y[..., 0],
            p[..., 0],
            None if web is None else web[..., 0],
            strata=strata if group.endswith("_other") else None,
        )
        scores.add(
            group,
            "wait_ready",
            mask & ready & (safety == 0),
            y[..., 1:35],
            wait,
            None if web is None else web[..., 1:],
        )
        scores.add(group, "ron_ready", mask & ready & allowed, y[..., 35:49], ron)
        scores.add(
            group,
            "ron_unknown",
            mask & allowed & unknown,
            x["legal"][selected],
            x["risk"][selected],
        )
        if detailed:
            # Directly compare 34-face waits with the 14 hand slots on one outcome.
            valid = mask & ready & allowed & unknown
            scores.add(group, "ron_ready_unknown", valid, y[..., 35:49], ron)
            scores.add(group, "wait_vs_ron", valid, y[..., 35:49], wu_wait, web_wait)


def show_scores(summary, name, target):
    print(
        "WU 타패 시점  양성/표본  평균 예측 · AUC / Brier / BSS  단일 정답은 AUC·BSS 생략"
    )
    print("BSS는 각 행의 실제 양성률로 고정한 예측 대비 Brier 개선율")
    for group, label in (
        ("target", f"선택 대상 {target}"),
        ("rival_riichi", name + " 리치"),
        ("wu_riichi", "WU 리치"),
        ("rival_other", name + " 비리치"),
        ("wu_other", "WU 비리치"),
    ):
        if group not in summary:
            continue
        print(" ", label)
        for key, title in (
            ("tenpai", "텐파이"),
            ("wait_ready", "텐파이 대기·미확인 34종"),
            ("ron_ready", "텐파이 론·전체 후보"),
            ("ron_unknown", "합산 전 론·미확인 후보"),
            ("ron_ready_unknown", "텐파이 론·미확인 후보"),
            ("wait_vs_ron", "같은 론 정답에 대기 점수"),
        ):
            c = summary[group].get(key)
            if not c or (group != "target" and key == "ron_ready"):
                continue
            parts = []
            for k, title_model in (("wu", "WU"), ("web", "웹")):
                if k in c:
                    a = c[k]["auc"]
                    order = "-" if a is None else f"{a:.3f}"
                    skill = "-" if a is None else f"{c[k]['skill']:+.1%}"
                    parts.append(
                        f"{title_model} {c[k]['mean']:.2%} · {order} / {c[k]['brier']:.4f} / {skill}"
                    )
            print(f"    {title}  {c['positive']:,}/{c['n']:,}  " + "  ".join(parts))
            if key == "tenpai" and group.endswith("_other"):
                for k, model in (("wu", "WU"), ("web", "웹")):
                    stats = c.get(k, {})
                    if "hits" not in stats:
                        continue
                    print(
                        f"      {model} 50% 이상  적중 {stats['hits']:,}  "
                        f"오탐 {stats['predicted'] - stats['hits']:,}  "
                        f"놓침 {c['positive'] - stats['hits']:,}"
                    )
                    if "matched_auc" in stats:
                        print(
                            f"      {model} 타패 수·부로 여부 동일  "
                            f"AUC {stats['matched_auc']:.3f}  "
                            f"양성·음성 비교 {c['matched_pairs']:,}회"
                        )
