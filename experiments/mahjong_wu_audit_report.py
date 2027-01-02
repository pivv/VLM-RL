"""Summarize archived WU decisions and optionally replay the web observer."""

import json
from collections import Counter, defaultdict

import numpy as np

from experiments import mahjong_arena_discards as tiles
from experiments.mahjong_wu_audit_diagnosis import (
    ForecastScores,
    collect_scores,
    diagnose,
    load_web,
    lowest,
    matched_stats,
    show_diagnosis,
    show_matched,
    show_scores,
    snapshot,
    web_predictions,
)
from experiments.mahjong_wu_display import DORA_AMOUNTS, YAKU_PROFILES
from vlm_rl.envs.mahjong import event_forecast as ef
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong.constants import AKADORAS, YAKUS


def read(z, key):
    return json.loads(z[key].tobytes())


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def contrasts(risk, legal, allowed, shanten, picked, hit, cost, predicted_cost):
    """Change only the current discard. Total risk = expected number of ron offers."""
    if not (
        np.isfinite(risk[allowed]).all() and np.isfinite(predicted_cost[allowed]).all()
    ):
        raise ValueError("non-finite prediction")
    rows = np.arange(len(picked))
    if not allowed[rows, picked].all():
        raise ValueError("missing original action")
    actual = legal[rows, picked]
    if (hit & ~actual).any():
        raise ValueError("actual deal-in missing in pre-discard ron labels")
    same = allowed & (shanten == shanten[rows, picked, None])
    safer = lowest(risk, allowed, picked)
    same_best = lowest(risk, same, picked)
    cheaper = lowest(predicted_cost, allowed, picked)
    exits = allowed & ~legal
    alternative = exits.any(1)
    lower_risk = risk + 1e-6 < risk[rows, picked, None]
    # Restrict both the oracle comparison and the predictor to the same
    # alternatives as same_best. A slower exit is a different decision.
    same_exit = same & exits
    same_ranked = same_exit & lower_risk
    same_tie = same_exit & (np.abs(risk - risk[rows, picked, None]) <= 1e-6)
    result = {
        "n": np.ones(len(picked), int),
        "hits": hit,
        "legal": actual,
        "avoidable": hit & alternative,
        "unavoidable": hit & ~alternative,
        "picked_min": safer == picked,
        "can_compare": allowed.sum(1) > 1,
        "safer_exists": hit & (lower_risk & exits).any(1),
        "same_exit": hit & same_exit.any(1),
        "same_safer_exists": hit & same_ranked.any(1),
        "same_best_exit_tied": hit & ~same_ranked.any(1) & same_tie.any(1),
        "only_slower_exit": hit
        & alternative
        & ~(exits & (shanten <= shanten[rows, picked, None])).any(1),
        "points": cost[rows, picked],
    }
    for key, index in (("min", safer), ("same", same_best), ("price", cheaper)):
        new = legal[rows, index]
        result.update(
            {
                key + "_legal": new,
                key + "_avoided": hit & ~new,
                key + "_new": ~actual & new,
                key + "_changed": picked != index,
                key + "_more_shanten": shanten[rows, index] > shanten[rows, picked],
                key + "_points": cost[rows, index],
            }
        )
    return result


def shortlist(scores, allowed, danger):
    """Can the three best distinct discards avoid all immediate ron offers?"""
    order = np.argsort(-np.where(allowed, scores, -np.inf), axis=1, kind="stable")
    return np.take_along_axis(allowed & ~danger, order[:, :3], axis=1).any(1)


def declaration_groups(positions, moves, threats):
    """Classify voluntary cuts by actual declaration and same-tile riichi option."""
    declared = np.array([m["action"][0] == "riichi" for m in moves], dtype=bool)
    declined = np.array(
        [
            m["action"][0] == "discard" and ["riichi", m["action"][1]] in p["choices"]
            for p, m in zip(positions, moves, strict=True)
        ],
        dtype=bool,
    )
    return {
        "declare": declared,
        "first_riichi": declared & ~threats,
        "chase": declared & threats,
        "dama_choice": declined,
    }


def fold_groups(reached, option, chosen, best):
    """Observable retreat against riichi, independent of outcome and predicted risk."""
    fold = reached & (chosen > best)
    return {"fold": fold, "no_safe_fold": fold & ~option}


def exposure(z):
    game = read(z, "game")
    views = read(z, "positions")
    selected = [i for i, x in enumerate(views) if x["voluntary"]]
    ids = np.array(selected, int)
    positions = [views[i] for i in ids]
    moves = [game["moves"][p["move"]] for p in positions]
    n = len(ids)
    rows = np.arange(n)
    picked = np.empty(n, int)
    allowed = np.zeros((n, 14), bool)
    faces = np.zeros((n, 14), int)
    actions = np.zeros_like(faces)
    actor = z["actor"][ids]
    own = z["q"][ids, :, 0] if "q" in z else None
    # Preserve the highest score across physical variants, as in PRISM.
    favorites = np.full((n, 14), -np.inf)
    oracle = np.full_like(favorites, -np.inf)
    # One candidate per face. Use the played copy for red/ordinary fives.
    for i, (p, m) in enumerate(zip(positions, moves, strict=True)):
        tile = m["action"][1]
        choices = {c[1] // 4: c[1] for c in reversed(p["choices"]) if c[0] == "discard"}
        choices[tile // 4] = tile
        # Duplicate non-red copies have one supervised slot.
        for f, t in choices.items():
            action, slot = next(
                (k, p["hand"].index(c[1]))
                for k, c in enumerate(p["choices"])
                if c[0] == "discard"
                and c[1] // 4 == f
                and (c[1] in AKADORAS) == (t in AKADORAS)
            )
            allowed[i, slot] = True
            faces[i, slot] = f
            actions[i, slot] = action
            if f == tile // 4:
                picked[i] = slot
        by_face = {f: j for j, f in enumerate(faces[i]) if allowed[i, j]}
        for k, c in enumerate(p["choices"]):
            if c[0] != "discard" or not np.isfinite(actor[i, k]):
                continue
            j = by_face[c[1] // 4]
            favorites[i, j] = max(favorites[i, j], actor[i, k])
            if own is not None:
                if not np.isfinite(own[i, k]):
                    raise ValueError("nonfinite oracle Q on a legal discard")
                oracle[i, j] = max(oracle[i, j], own[i, k])
    if not np.isfinite(favorites[allowed]).all():
        raise ValueError("missing Actor score on a legal tile type")
    safe = np.take_along_axis(z["safe"][ids, :3], faces[:, None, :], axis=2) > 0
    threats = z["reached"][ids, :3]
    common = ((~threats[..., None]) | safe).all(1)
    ready = threats.any(1)
    known = common[rows, picked]
    option = (allowed & common).any(1)
    labels = z["labels"][ids, :3]
    ron = labels[:, :, 35:49]
    if ((ron < 0) & (labels[:, :, :1] != 0) & allowed[:, None]).any():
        raise ValueError("missing legal ron label")
    legal = ron == 1
    pred = z["opponents"][ids]
    risk = sigmoid(pred[:, :, :1]) * sigmoid(pred[:, :, 35:49]) * (~safe)
    payment = np.maximum(0, labels[:, :, 49:63]).astype(float) * 100
    price = np.logaddexp(0, pred[:, :, 49:63]) * 8000
    hit = np.array([bool(p["winners"]) for p in positions])
    shape = z["shanten"][ids]
    score = contrasts(
        risk.sum(1),
        legal.any(1),
        allowed,
        shape,
        picked,
        hit,
        payment.sum(1),
        (risk * price).sum(1),
    )
    danger = legal.any(1)
    dilemma = (allowed & danger).any(1) & (allowed & ~danger).any(1)
    if own is not None:
        # Only compare the two rankings on identical real decision points.
        best = lowest(-oracle, allowed, picked)
        qhit = danger[rows, best]
        a3 = shortlist(favorites, allowed, danger)
        q3 = shortlist(oracle, allowed, danger)
        # With fewer than three distinct dangerous cuts any full shortlist
        # contains an exit. Report the discriminating subset separately.
        hard = dilemma & ((allowed & danger).sum(1) >= 3)
        best_shape = np.where(allowed, shape, np.inf).min(1, keepdims=True)
        loses_tempo = shape > best_shape
        efficient = dilemma & (allowed & ~danger & ~loses_tempo).any(1)
        score.update(
            q_rows=np.ones(n, int),
            q3_hard=hard,
            q3_hard_exit=hard & q3,
            actor3_hard_exit=hard & a3,
            q3_efficient=efficient,
            q3_efficient_exit=efficient
            & shortlist(oracle, allowed, danger | loses_tempo),
            actor3_efficient_exit=efficient
            & shortlist(favorites, allowed, danger | loses_tempo),
            q_dilemmas=dilemma,
            q3_exit=dilemma & q3,
            actor3_exit=dilemma & a3,
            q3_only=dilemma & q3 & ~a3,
            actor3_only=dilemma & a3 & ~q3,
            q_changed=best != picked,
            q_legal=qhit,
            q_avoided=hit & ~qhit,
            q_new=~score["legal"] & qhit,
            q_missed_exit=qhit & (allowed & ~legal.any(1)).any(1),
            q_more_shanten=shape[rows, best] > shape[rows, picked],
        )
    score["reproduced"] = z["greedy"][ids] == np.array([m["index"] for m in moves])
    score["riichi_hit"] = np.array(
        [
            any(threats[i, (s - m["seat"] - 1) % 4] for s in p["winners"])
            for i, (p, m) in enumerate(zip(positions, moves, strict=True))
        ]
    )
    for style in ("dama", "open", "multiple"):
        score[style] = np.array([p["style"] == style for p in positions])
    peak = payment.max((1, 2))
    late = np.array([game["match"]["rounds"][m["deal"]]["round"] == 7 for m in moves])
    rank_drop = labels[:, :, op.RISK_COLUMNS].reshape(n, 3, 14, 2)[..., 1]
    # Single ron, no possible double payer and no dealer continuation.
    dealer = np.array([p["dealer"] for p in positions])
    nondealer = (
        np.array([m["seat"] for m in moves])[:, None] + np.arange(1, 4)
    ) % 4 != dealer[:, None]
    cheap = (legal & (payment <= 3900) & (rank_drop == 0) & nondealer[..., None]).any(1)
    cheap &= allowed & (legal.sum(1) == 1)
    score["cheap_selected"] = late & cheap[rows, picked]
    score["cheap_hit"] = score["cheap_selected"] & hit
    posture = np.rint(3 * np.where(allowed, shape, np.inf).min(1))
    groups = {
        "all": np.ones(n, bool),
        "riichi": ready,
        "unconfirmed": ready & ~known,
        "no_safe": ready & ~option,
        **fold_groups(ready, option, np.rint(3 * shape[rows, picked]), posture),
        "bypass": ready & ~known & option,
        "confirmed": ready & known,
        "quiet": ~ready,
        **declaration_groups(positions, moves, ready),
        "ready_hand": posture == 0,
        "one_away": posture == 1,
        "far": posture >= 2,
        "low": (peak > 0) & (peak <= 3900),
        "mid": (peak > 3900) & (peak < 8000),
        "high": peak >= 8000,
        "south4": late,
        "south4_low": late & cheap.any(1),
        "price_miss": ((payment >= 8000) & (price < 0.6 * payment)).any((1, 2)),
        "price_high": ((payment > 0) & (payment <= 3900) & (price >= 8000)).any((1, 2)),
    }
    flags = z["actual.ron_yaku"][ids]
    for key, yakus in (
        ("flush", ef.FLUSH_YAKU),
        ("outside", ef.OUTSIDE_YAKU),
        ("sanshoku", ("sanshoku doujun", "sanshoku doukou")),
        ("toitoi", ("toitoi",)),
    ):
        bits = sum(1 << YAKUS.index(k) for k in yakus)
        groups[key] = ((flags & bits) != 0).any((1, 2))
    return {
        "ids": ids,
        "wu": np.array([p["wu"] for p in positions]),
        "score": score,
        "groups": groups,
        "allowed": allowed,
        "picked": picked,
        "shanten": shape,
        "legal": legal,
        "ron_yaku": flags,
        "risk": risk,
        "price": price,
        "payment": payment,
        "faces": faces,
        "actions": actions,
        "seats": (np.array([m["seat"] for m in moves])[:, None] + np.arange(1, 4)) % 4,
    }


def aggregate_score(c, items, mask):
    for key, v in items.items():
        c[key] += int(v[mask].sum())


def observe(c, prob, actual, keep):
    actual = np.broadcast_to(actual, prob.shape)
    keep = keep & (actual >= 0)
    x = prob[keep].astype(float)
    y = actual[keep].astype(float)
    c["n"] += len(y)
    c["actual"] += float(y.sum())
    c["predicted"] += float(x.sum())
    c["square"] += float(np.square(x - y).sum())
    c["absolute"] += float(np.abs(x - y).sum())


def evaluate(z, x, selected, sections, target, out, web=None, scores=None):
    ids = x["ids"][selected]
    if not len(ids):
        return
    # Target filters never remove a threat from a combined risk.
    reached = z["reached"][ids, :3]
    opened = z["open_hand"][ids, :3]
    own = z["owners"][x["seats"][selected]]
    view = {
        "wu": own,
        "rival": ~own,
        "all": np.ones_like(own),
        "riichi": reached,
        "open": opened,
        "closed": ~opened & ~reached,
    }[target]
    y = z["labels"][ids, :3]
    f = z["opponents"][ids]
    p = sigmoid(f)
    safety = z["safe"][ids, :3]
    safe = safety != 0
    if scores is not None:
        collect_scores(
            scores,
            x,
            selected,
            own,
            reached,
            view,
            p,
            y,
            safety,
            web,
            "diagnosis" in sections,
            strata=(
                2 * z["discard_count"][ids, :3].astype(np.int32) + opened
                if "discard_count" in z and "diagnosis" in sections
                else None
            ),
        )
    if "diagnosis" in sections:
        diagnose(
            out["diagnosis"],
            x,
            selected,
            own,
            reached,
            view,
            p,
            y[..., :1] == 1,
            safety,
            z["discard_risks"][ids],
            web,
        )
    if "predictor" in sections:
        c = out["predictor"]
        observe(c["텐파이"], p[..., 0], y[..., 0], view)
        ready = view & (y[..., 0] == 1)
        observe(c["대기|텐파이"], p[..., 1:35], y[..., 1:35], ready[..., None])
        if "actual.shape" in z:
            from vlm_rl.envs.mahjong import rival_shape

            # Use the same conditional bins and missing-label masks as training.
            labels = z["actual.shape"][ids]
            bins = np.split(f[..., op.SHAPE], np.cumsum(rival_shape.BINS)[:-1], -1)
            for label, column, limit in (
                ("노텐 1샨텐", 0, 0),
                ("노텐 2샨텐 이하", 0, 1),
                ("노텐 유효패 ≤8장", 1, 1),
                ("텐파이 대기 ≤2장", 2, 1),
                ("텐파이 대기 ≤4장", 2, 2),
            ):
                logits = bins[column]
                weights = np.exp(logits - logits.max(-1, keepdims=True))
                prob = weights[..., : limit + 1].sum(-1) / weights.sum(-1)
                target = labels[..., column]
                observe(c[label], prob, target <= limit, view & (target >= 0))
        counts = z["counts"][ids, 1:]
        distribution = np.exp(
            counts - np.logaddexp.reduce(counts, axis=-1, keepdims=True)
        )
        actual = y[..., op.COUNT_START : op.ROUTE_START]
        observe(
            c["보유"],
            1 - distribution[..., 0],
            actual > 0,
            view[..., None] & (actual >= 0),
        )
        observe(
            c["34패 보유 장수"],
            distribution @ np.arange(5, dtype=distribution.dtype),
            actual,
            view[..., None],
        )
        turns = z["actual.turn"][ids, :3]
        future = z["p.turn"][ids]
        for j in range(3):
            observe(
                c[f"{j + 1}타후 텐파이"],
                future[..., j, 1],
                turns[..., j],
                view & (turns[..., j] < 2),
            )
        mask = view[..., None] & x["allowed"][selected, None]
        picked = np.arange(14) == x["picked"][selected, None, None]
        ron = x["legal"][selected]
        risk = x["risk"][selected]
        unknown = ~np.take_along_axis(safe, x["faces"][selected, None], axis=2)
        observe(c["론 가능·미확인"], risk, ron, mask & unknown)
        observe(c["론 가능·선택"], risk, ron, mask & unknown & picked)
        observe(c["론 가능·대안"], risk, ron, mask & unknown & ~picked)
        price = x["price"][selected]
        actual = x["payment"][selected]
        observe(c["론 실점"], price, actual, mask & ron)
        observe(c["저점 실점"], price, actual, mask & ron & (actual <= 3900))
        observe(c["고점 실점"], price, actual, mask & ron & (actual >= 8000))
        labels = y[..., -42:].reshape(len(ids), 3, 14, 3)
        called = z["p.call"][ids].reshape(len(ids), 14, 3, 3).sum(-1).transpose(0, 2, 1)
        observe(c["울기"], called, labels.max(-1), view[..., None])
    if "river" in sections:
        ready = view & (y[..., 0] == 1)
        if "river.keys" in z:
            # Same as train: count a face once per opponent, even if it
            # neighbours several discards. Seat zero is the observing seat.
            keys = z["river.keys"][ids]
            for distance, offsets in ((1, keys[..., 1:3]), (2, keys[..., ::3])):
                near = np.zeros((len(ids), 4 * 34 + 1), bool)
                near[np.arange(len(ids))[:, None], offsets.reshape(len(ids), -1)] = True
                mask = near[:, 34:-1].reshape(-1, 3, 34) & ~safe & ready[..., None]
                observe(
                    out["river"][f"전체 버림패 ±{distance} 대기|텐파이"],
                    p[..., 1:35],
                    y[..., 1:35],
                    mask,
                )
        # Last discard only, one observation per target and offset. No suit wrap.
        last = z["last_discard"][ids, :3]
        for d in (-2, -1, 1, 2):
            face = last + d
            ok = view & (last >= 0) & (last < 27) & (face // 9 == last // 9)
            i, j = np.where(ok)
            face = face[i, j]
            a = y[i, j, 1 + face]
            observe(
                out["river"][f"옆패 {d:+} 대기|텐파이"],
                p[i, j, 1 + face],
                a,
                ready[i, j] & ~safe[i, j, face],
            )
            have = x["allowed"][selected][i] & (
                x["faces"][selected][i] == face[:, None]
            )
            observe(
                out["river"][f"옆패 {d:+} 론 가능"],
                x["risk"][selected][i, j],
                x["legal"][selected][i, j],
                have & ~safe[i, j, face, None],
            )
    if not sections.intersection({"yaku", "meld"}):
        return
    truth = z["actual.outcomes"][ids, :3]
    win = truth[..., 0] == 1
    code = truth[..., 8]
    if "yaku" in sections:
        c = out["yaku"]
        if "p.hidden_dora" in z and "actual.bonus" in z:
            from vlm_rl.envs.mahjong import dora_forecast

            codes = z["actual.bonus"][ids]
            valid = view & (y[..., 0] >= 0) & (codes >= 0)
            for field in ("hidden_dora", "count_dora"):
                observe(
                    c[DORA_AMOUNTS["rival_" + field]],
                    z["p." + field][ids],
                    codes & 31,
                    valid,
                )
            red = z["p.hidden_red"][ids]
            held = (codes[..., None] >> np.arange(5, 8)) & 1
            valid &= codes < 256
            observe(
                c[DORA_AMOUNTS["rival_hidden_red"]], red.sum(-1), held.sum(-1), valid
            )
            for i, suit in enumerate("mps"):
                unseen = (
                    z["wait.dora"][ids, 1:, dora_forecast.BINS + i]
                    != dora_forecast.MASK
                )
                observe(
                    c[YAKU_PROFILES["rival_red_" + suit]],
                    red[..., i],
                    held[..., i],
                    valid & unseen,
                )
            for i, key in enumerate(("rival_win_dora", "rival_win_red")):
                observe(
                    c[DORA_AMOUNTS[key]],
                    z["p.win_bonus"][ids, :, i],
                    z["actual.win_bonus"][ids, :, i],
                    view & win,
                )
        if "p.concealed" in z and "actual.concealed" in z:
            kinds = z["actual.concealed"][ids]
            raw = z["forecast.players.meld.concealed"][ids, 1:]
            probs = z["p.concealed"][ids, 1:]
            valid = view & win & (kinds >= 0)
            san, pair, double = (valid & (raw[..., i] != -1e4) for i in range(3))
            observe(c["산안커"], probs[..., 0], kinds == 1, san)
            observe(c["이페코 계열"], probs[..., 1], kinds >= 2, pair)
            observe(c["이페코"], probs[..., 2], kinds == 2, pair)
            observe(c["량페코"], probs[..., 3], kinds == 3, double)
            observe(
                c["계열 중 량페코"],
                sigmoid(raw[..., 2]),
                kinds == 3,
                double & (kinds >= 2),
            )
        if "p.outside" in z:
            outside = z["p.outside"][ids, 1:]
            valid = (
                view
                & win
                & (code != -1)
                & (z["forecast.players.meld.outside"][ids, 1:, 0] != -1e4)
            )
            kind = (code >> 14) & 3
            for i, name in enumerate(("찬타 계열", "찬타", "준짱", "혼·청노두")):
                observe(c[name], outside[..., i], kind == i if i else kind > 0, valid)
        if "p.yakuman" in z and "actual.yakuman" in z:
            observe(
                c["역만·카조에"],
                z["p.yakuman"][ids],
                z["actual.yakuman"][ids],
                view & win,
            )
        if "forecast.players.scores.contribution" in z and "actual.pinfu" in z:
            from vlm_rl.envs.mahjong import score_forecast

            pinfu = score_forecast.GROUPS.index((7,))
            p_pinfu = sigmoid(z["forecast.players.scores.contribution"][ids, :, pinfu])
            observe(c["핑후"], p_pinfu, z["actual.pinfu"][ids], view & win)
        goals = z["p.yaku"][ids]
        profiles = "p.flush" in z
        for j, key in enumerate(("화료", *hf.SINGLE_GOALS)):
            valid = view
            if profiles and key == "yakuhai":
                valid = view & ~z["forecast.players.meld.allowed"][ids, 1:, :, 1].any(
                    -1
                )
            observe(c[key], goals[..., j], truth[..., j], valid)
        if "p.meld.seats" in z:
            honors = z["p.meld.seats"][ids, 1:, :4].reshape(*code.shape, 2, 2)
            raw_honors = z["forecast.players.meld.honors"][ids, 1:]
            for j, (name, big) in enumerate((("삼원", "대삼원"), ("사희", "대사희"))):
                kind = (code >> (5 + 2 * j)) & 3
                marginal = honors[..., j, :]
                total = marginal.sum(-1)
                logits = raw_honors[..., j, :]
                if logits.shape[-1] == 2:
                    unknown = np.abs(logits[..., 0]) != 1e4
                    both = np.abs(logits[..., 1]) != 1e4
                    conditional = sigmoid(logits[..., 1])
                else:
                    # Older three-way classifiers use none / small / big.
                    possible = logits != -1e4
                    unknown = possible[..., 0] & possible[..., 1:].any(-1)
                    both = possible[..., 1:].all(-1)
                    conditional = sigmoid(logits[..., 2] - logits[..., 1])
                valid = view & win & (code != -1)
                for k, label in enumerate(("소" + name, big)):
                    observe(c[label], marginal[..., k], kind == k + 1, valid)
                observe(c[name + " 계열"], total, kind > 0, valid & unknown)
                observe(
                    c[name + " 중 " + big],
                    conditional,
                    kind == 2,
                    valid & (kind > 0) & both,
                )
        if profiles:
            flush = z["p.flush"][ids, 1:]
            raw = z["forecast.players.meld.flush"][ids, 1:]
            yes = (truth[..., 6:8] == 1).any(-1)
            observe(
                c["혼·청일색"], flush[..., 0], yes, view & win & (raw[..., 0] != -1e4)
            )
            conditional = view & win & yes
            observe(
                c["일색 중 청일"],
                flush[..., 1],
                truth[..., 7],
                conditional & (raw[..., 1] != -1e4),
            )
            unknown = (raw[..., 2:] != -1e4).all(-1) & (truth[..., 10] >= 0)
            for j, name in enumerate("만통삭"):
                observe(
                    c["일색 중 " + name + "수"],
                    flush[..., 2 + j],
                    truth[..., 10] == j,
                    conditional & unknown,
                )
        for j, suit in enumerate("만통삭"):
            c["염색 정산"][suit] += int((view & (truth[..., 10] == j)).sum())
        if "p.pattern" in z:
            pat = z["p.pattern"][ids, 1:]
            actual = (code >> 9) & 31
            for lo, hi, key in (
                (1, 8, "삼색동순"),
                (8, 17, "삼색동각"),
                (17, 20, "일기통관"),
            ):
                valid = view & win & (actual != 31)
                cases = (actual >= lo) & (actual < hi)
                observe(c[key], pat[..., lo:hi].sum(-1), cases, valid)
                c[key]["top"] += int(
                    (valid & cases & (pat[..., lo:hi].argmax(-1) + lo == actual)).sum()
                )
            last = z["last_discard"][ids, :3]
            for r, key in enumerate(("하단", "중앙", "상단")):
                k = view & win & (last >= 0) & (last < 27) & (last % 9 // 3 == r)
                observe(
                    c[key + " 버림→567~789 삼색"],
                    pat[..., 5:8].sum(-1),
                    (actual >= 5) & (actual <= 7),
                    k & (actual != 31),
                )
                c["외곽역 정산"][key] += int((k & (truth[..., 9] == 1)).sum())
                c["외곽역 정산"][key + "분모"] += int(k.sum())
    if "meld" in sections and "p.meld.members" in z:
        c = out["meld"]
        rel = z["p.meld.members"][ids, 1:]
        valid = z["forecast.players.meld.allowed"][ids, 1:]
        for i, g in enumerate(ef.MELD_GOALS):
            if g == 1 and "p.flush" in z:
                continue
            observe(
                c[hf.SINGLE_GOALS[g]],
                rel[..., i],
                (code[..., None] >> i) & 1,
                valid[..., i] & view[..., None] & win[..., None],
            )
        related = z["forecast.players.meld.related"][ids, 1:]
        for i, key in enumerate(ef.HONORS):
            observe(
                c[key],
                rel[..., 5 + i],
                (code[..., None] >> (5 + i)) & 1,
                related[..., i // 2] & view[..., None] & win[..., None],
            )
        routes = z["forecast.players.meld.routes"][ids, 1:]
        for i, key in enumerate(ef.PATTERNS):
            route = routes[..., i]
            actual = (code[..., None] >> 9) & 31
            observe(
                c[key],
                rel[..., 9 + i],
                route == actual,
                (route != 0) & (actual != 31) & view[..., None] & win[..., None],
            )


GROUPS = {
    "all": "전체",
    "riichi": "리치 중",
    "unconfirmed": "미확인패 선택",
    "no_safe": "안전패 없음",
    "fold": "내림 추정",
    "no_safe_fold": "안전패 없이 내림 추정",
    "bypass": "안전패 보유 후 미사용",
    "confirmed": "안전패 선택",
    "quiet": "리치 없음",
    "declare": "내 리치 선언패",
    "first_riichi": "내 선제 리치 선언패",
    "chase": "내 추격 리치 선언패",
    "dama_choice": "동일 패 리치 가능·다마 선택",
    "ready_hand": "텐파이 가능",
    "one_away": "최선 1샨텐",
    "far": "최선 2샨텐 이상",
    "low": "최고 ~3900",
    "mid": "최고 4000~7900",
    "high": "최고 8000+",
    "south4": "남4국",
    "south4_low": "남4국 순위 유지 저점 후보",
    "price_miss": "고점 60% 미만 예측",
    "price_high": "저점 8000+ 예측",
    "flush": "혼일·청일",
    "outside": "찬타·준짱·혼노두·청노두",
    "sanshoku": "삼색",
    "toitoi": "또이또이",
}
PROFILES = {
    "predictor": "상대 예측",
    "river": "상대의 최근 타패 주변",
    "yaku": "화료와 역",
    "meld": "부로별 역 관련성",
}


def complete(folder, version):
    pairs = defaultdict(dict)
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = read(z, "meta")
        if meta["version"] != version or meta["opponent"] != folder.name:
            raise ValueError(f"archive version or opponent mismatch in {path}")
        index = meta["side"] == "ppo"
        seed = meta["seed"]
        if meta["side"] not in ("ppo", meta["bot"]) or index in pairs[seed]:
            raise ValueError(f"duplicate or unknown lineup {path}")
        pairs[seed][index] = (meta, path)
    for pair in pairs.values():
        if len(pair) < 2:
            print("한쪽만 저장된 시드 제외", next(iter(pair.values()))[0]["seed"])
            continue
        a, b = pair[True][0], pair[False][0]
        if any(a[k] != b[k] for k in ("model", "bot", "focal", "oracle")):
            raise ValueError(f"paired metadata mismatch at {a['seed']}")
        yield a, pair[True][1], pair[False][1]


def interval(pairs):
    """Paired seed bootstrap of aggregate legal-ron rates, in percentage points."""
    if len(pairs) < 2:
        return {}
    counts = np.array(pairs)
    weights = np.random.default_rng(1222).multinomial(
        len(pairs), np.full(len(pairs), 1 / len(pairs)), 2000
    )
    sums = weights @ counts
    sums = sums[(sums[:, 0] > 0) & (sums[:, 3] > 0)]
    if not len(sums):
        return {}
    other = sums[:, 4] / sums[:, 3]
    return {
        key: np.percentile(
            100 * (sums[:, col] / sums[:, 0] - other), [2.5, 97.5]
        ).tolist()
        for key, col in (("actual", 1), ("min", 2))
    }


def rate(a, n):
    return f"{a / n:.2%}" if n else "-"


def show_q(c):
    if c["q_rows"]:
        print(
            f"  오라클 내 Q 최대  {c['q_rows']:,}타  변경 {c['q_changed']:,}  론 가능 {rate(c['q_legal'], c['q_rows'])}  실방총 회피 {c['q_avoided']:,}  신규 론 가능 {c['q_new']:,}  회피패 있어도 론 가능 {c['q_missed_exit']:,}  샨텐 악화 {c['q_more_shanten']:,}"
        )
        print(
            f"  론·회피 모두 가능한 {c['q_dilemmas']:,}타에서 상위 3패 중 회피 가능  "
            f"Q {rate(c['q3_exit'], c['q_dilemmas'])}  Actor {rate(c['actor3_exit'], c['q_dilemmas'])}  "
            f"Q에만 있음 {c['q3_only']:,}  Actor에만 있음 {c['actor3_only']:,}"
        )
        for key, label in (
            ("hard", "론 가능 3패종 이상"),
            ("efficient", "최소 샨텐 유지하며 회피"),
        ):
            n = c[f"q3_{key}"]
            if n:
                print(
                    f"    {label}  {n:,}타 중 상위 3패에 포함  "
                    f"Q {rate(c[f'q3_{key}_exit'], n)}  Actor {rate(c[f'actor3_{key}_exit'], n)}"
                )


def show_defense(rows, name, group, ci):
    print("양쪽의 실제 선택과 WU 예측 최저 위험 선택  강제·리치 후 고정 타패 제외")
    print(
        "모델    상황              타패     실방총    론가능    최저시   동일샨텐  최소기대실점시"
    )
    for key in (
        [group]
        if group != "all"
        else ["all", "unconfirmed", "no_safe", "bypass", "quiet"]
    ):
        for side in ("WU", name):
            c = rows[side][key]
            n = c["n"]
            values = " ".join(
                f"{rate(c[k], n):>8}"
                for k in ("hits", "legal", "min_legal", "same_legal", "price_legal")
            )
            print(f"{side:<8} {GROUPS[key]:<10} {n:7,} {values}")
    print("WU 실방총 중 동일 샨텐 회피 분석  세 상대 모두 즉시 론 불가 기준")
    print(
        "상황                    방총  회피패 있음  더 낮게 예측  동률  최저로 회피  신규 노출  샨텐 악화 필수"
    )
    for key in (
        ["all", "no_safe", "bypass", "quiet", "declare"] if group == "all" else [group]
    ):
        c = rows["WU"][key]
        if c["n"]:
            print(
                f"{GROUPS[key]:<14} {c['hits']:5,} {c['same_exit']:11,} {c['same_safer_exists']:12,} "
                f"{c['same_best_exit_tied']:5,} {c['same_avoided']:10,} {c['same_new']:9,} {c['only_slower_exit']:14,}"
            )
    print(
        "동률은 더 낮게 본 회피패가 없는 경우만 집계. 신규 노출은 원래 론 불가였던 타패에서 발생."
    )
    c = rows["WU"][group]
    if not c["n"]:
        print("WU 표본 없음")
        return
    print(
        f"WU 방총 {c['hits']:,}  리치자 포함 {c['riichi_hit']:,}  다마 단독 {c['dama']:,}  부로 단독 {c['open']:,}  복수 론 {c['multiple']:,}"
    )
    print(
        f"회피 가능 {c['avoidable']:,}  전부 론 가능 {c['unavoidable']:,}  회피패를 더 낮게 예측 {c['safer_exists']:,}  최저 위험 유지 {rate(c['picked_min'], c['n'])}"
    )
    for prefix, label in (
        ("min", "합산 최저"),
        ("same", "같은 샨텐"),
        ("price", "기대 실점 최저"),
    ):
        print(
            f"  {label}  변경 {c[prefix + '_changed']:,}  실방총 회피 {c[prefix + '_avoided']:,}  신규 론 가능 {c[prefix + '_new']:,}  샨텐 악화 {c[prefix + '_more_shanten']:,}  타당 론 노출액 {c['points'] / c['n']:.1f} → {c[prefix + '_points'] / c['n']:.1f}점"
        )
    show_q(c)
    for key, label in (("actual", "실제 타패"), ("min", "WU만 최저 선택")):
        if key in ci:
            lo, hi = ci[key]
            print(
                f"  론 가능률 차이  {label} − {name} 실제 타패  시드 쌍 95% CI [{lo:+.2f}, {hi:+.2f}]%p"
            )
    print(f"WU 원래 선택 재현 {rate(c['reproduced'], c['n'])}  실제 타패는 패보 기준")
    print(
        "론 가능은 그 순간 한 명 이상이 론할 수 있는 비율. 실제 론 수락·이후 진행·최종 순위는 미추정."
    )


def show_profiles(profiles):
    for section, c in profiles.items():
        if section in ("safety", "diagnosis"):
            continue
        print(PROFILES[section] + "   표본 / 평균 예측 / 실제 / Brier 또는 실점 MAE")
        for label, row in c.items():
            if label == "염색 정산":
                print(
                    "  혼일·청일 화료 관측  "
                    + "  ".join(f"{s} {row[s]:,}" for s in "만통삭")
                    + (
                        "  무늬별 예측 별도 집계"
                        if "일색 중 만수" in c
                        else "  색 예측 없음"
                    )
                )
                continue
            if label == "외곽역 정산":
                print(
                    "  찬타 계열 정산  "
                    + "  ".join(
                        f"{k} {row[k]}/{row[k + '분모']}"
                        for k in ("하단", "중앙", "상단")
                    )
                    + ("" if "찬타 계열" in c else "  직접 예측 없음")
                )
                continue
            n = row["n"]
            if not n:
                print(f"  {label}  표본 없음")
                continue
            if label in DORA_AMOUNTS.values() or label == "34패 보유 장수":
                unit = "장" if label == "34패 보유 장수" else "판"
                detail = f"예측 {row['predicted'] / n:.3f}{unit}  실측 {row['actual'] / n:.3f}{unit}  MAE {row['absolute'] / n:.3f}  RMSE {(row['square'] / n) ** 0.5:.3f}"
            elif label.endswith("실점"):
                detail = f"{row['predicted'] / n:,.0f}점  {row['actual'] / n:,.0f}점  {row['absolute'] / n:,.0f}점"
            else:
                detail = f"{row['predicted'] / n:7.2%}  {row['actual'] / n:7.2%}  {row['square'] / n:.4f}"
            if "top" in row:
                detail += f"  해당 역 내 1순위 적중 {row['top']}/{row['actual']:.0f}"
            print(f"  {label}  {n:,}  {detail}")


def summarize(args, version, *, archives=None, display=True):
    names = args.opponents or sorted(
        d.name for d in args.out.iterdir() if d.is_dir() and any(d.glob("*.npz"))
    )
    sections = set(args.section)
    if "all" in sections:
        sections = set(PROFILES) | {"defense", "safety", "situations", "diagnosis"}
    web_bot = None
    if getattr(args, "web_device", None):
        sections.add("diagnosis")
        web_bot = load_web(args.web_device)
    report = {}
    for name in names:
        files = (
            archives[name]
            if archives is not None
            else list(complete(args.out / name, version))[: args.pairs or None]
        )
        if not files:
            raise ValueError(f"{name} 완성된 시드 쌍 없음")
        if len({m["model"] for m, _, _ in files}) != 1:
            raise ValueError("여러 체크포인트가 섞여 있습니다")
        digest = files[0][0]["model"]
        print(
            f"{name}  WU {digest[:10]}  {len(files):,}쌍  타패 {args.group}  예측 대상 {args.target}"
        )
        if args.group in ("fold", "no_safe_fold"):
            print(
                "내림 추정은 상대 리치 중 실제 선택이 최선 샨텐보다 후퇴한 타패. 수비 의도는 미확인."
            )
        rows = {s: defaultdict(Counter) for s in ("WU", name)}
        stats = {s: tiles.new_stats() for s in rows}
        counts = {s: Counter() for s in rows}
        profile = defaultdict(lambda: defaultdict(Counter))
        rival_profile = defaultdict(lambda: defaultdict(Counter))
        snapshots = {side: [] for side in rows}
        scores = ForecastScores() if sections & {"diagnosis", "predictor"} else None
        comparisons = []
        for meta, a, b in files:
            if web_bot is not None:
                print(
                    f"{name} 웹 AI 대조  시드 {meta['seed']}  {len(comparisons) + 1}/{len(files)}쌍",
                    flush=True,
                )
            pair, rival = Counter(), Counter()
            for path in (a, b):
                with np.load(path, allow_pickle=False) as z:
                    x = exposure(z)
                    base = x["groups"][args.group]
                    saved = read(z, "stats")
                    for side in rows:
                        counts[side].update(saved["counts"][side])
                        acted = x["wu"] == (side == "WU")
                        for key, mask in x["groups"].items():
                            if key not in (
                                "all",
                                "riichi",
                                "no_safe",
                                "bypass",
                                "quiet",
                                "confirmed",
                                "unconfirmed",
                            ):
                                mask = mask & base
                            aggregate_score(rows[side][key], x["score"], acted & mask)
                        aggregate_score(
                            pair if side == "WU" else rival, x["score"], base & acted
                        )
                        if "safety" in sections:
                            for field, entries in saved["discards"][side].items():
                                if field in ("riichi", "first_defense"):
                                    stats[side][field].update(entries)
                                else:
                                    for label, values in entries.items():
                                        stats[side][field][label].update(values)
                    web = None
                    if web_bot is not None and base.any():
                        web = web_predictions(
                            web_bot,
                            read(z, "game"),
                            read(z, "positions"),
                            x["ids"][base],
                        )
                    wu = x["wu"][base]
                    evaluate(
                        z,
                        x,
                        base & x["wu"],
                        sections,
                        args.target,
                        profile,
                        None if web is None else web[wu],
                        scores,
                    )
                    if "diagnosis" in sections:
                        evaluate(
                            z,
                            x,
                            base & ~x["wu"],
                            {"diagnosis"},
                            args.target,
                            rival_profile,
                            None if web is None else web[~wu],
                        )
            if "diagnosis" in sections:
                snapshots["WU"].append(snapshot(profile["diagnosis"]))
                snapshots[name].append(snapshot(rival_profile["diagnosis"]))
            comparisons.append(
                [
                    pair["n"],
                    pair["legal"],
                    pair["min_legal"],
                    rival["n"],
                    rival["legal"],
                ]
            )
        ci = interval(comparisons)
        quality = scores.summarize() if scores is not None else {}
        report[name] = {
            "model": digest,
            "seeds": [m["seed"] for m, _, _ in files],
            "group": args.group,
            "target": args.target,
            "defense": rows,
            "all_hand_counts": counts,
            "forecast_scores": quality,
            "ci": ci,
            "profiles": profile,
            "safety": stats,
        }
        if "diagnosis" in sections:
            report[name]["matched"] = {
                side: matched_stats(data) for side, data in snapshots.items()
            }
            report[name]["opponent_turn_diagnosis"] = rival_profile["diagnosis"]
        if display:
            show_report(name, report[name], sections)
    if not report:
        raise ValueError("no archived games")
    if args.report:
        with args.report.open("x") as f:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False), file=f)
    return report


def show_report(name, data, sections):
    """Render selected sections from one aggregation of the paired games."""
    rows, counts = data["defense"], data["all_hand_counts"]
    group, target, ci = data["group"], data["target"], data["ci"]
    stats, profile = data["safety"], data["profiles"]
    matched = data.get("matched")
    if "defense" in sections:
        if group == "all":
            from experiments.mahjong_wu_defense import show

            show(name, counts, None)
        show_defense(rows, name, group, ci)
    if "situations" in sections:
        print(
            "WU 상황별 타패  실방총 / 론 가능 / 예측 최저시 론 가능 / 같은 샨텐에서 회피한 실방총"
        )
        for key in (
            "first_riichi",
            "chase",
            "dama_choice",
            "ready_hand",
            "one_away",
            "far",
            "low",
            "mid",
            "high",
            "price_miss",
            "price_high",
            "flush",
            "outside",
            "sanshoku",
            "toitoi",
            "south4",
            "south4_low",
        ):
            c = rows["WU"][key]
            print(
                f"  {GROUPS[key]}  {c['n']:,}타  {c['hits']:,} / {c['legal']:,} / {c['min_legal']:,} / {c['same_avoided']:,}"
            )
        c = rows["WU"]["south4_low"]
        print(
            f"남4국  자 한 명에게 3900점 이하 단독 론 허용 시 순위 유지 후보 선택 {c['cheap_selected']:,}타  실제 방총 {c['cheap_hit']:,}건"
        )
        print(
            "타점대는 합법 타패 중 단일 상대 최고 실점 기준. 역·오판은 해당 후보 하나 이상. 우라·연장·고의성 미판정."
        )
    if "safety" in sections:
        print("양쪽 전체 자발적 타패 안전패 분석  필터 적용 전")
        for side, counters in stats.items():
            tiles.show(side, counters)
    if "diagnosis" in sections:
        show_matched(matched)
        show_diagnosis(profile["diagnosis"], name, target)
    if sections.intersection(PROFILES):
        print("WU 타패 시점마다 관측. 역·부로 관련성은 화료 좌석 기준. 반복 관측 포함.")
        show_profiles({k: v for k, v in profile.items() if k in sections})
        if (
            sections.intersection({"meld", "yaku"})
            and "meld" not in profile
            and "meld" in sections
        ):
            print("부로별 예측 미측정")
    quality = data["forecast_scores"]
    if quality and sections.intersection({"predictor", "diagnosis"}):
        show_scores(quality, name, target)
