import json
from collections import Counter, defaultdict

import numpy as np
import pytest

from experiments.mahjong_wu_audit_diagnosis import (
    diagnose,
    rank_pairs,
    show_diagnosis,
    suji_scores,
)
from vlm_rl.envs.mahjong.safety import AFTER_RIICHI, RIVER


def test_suji_uses_own_river_and_does_not_wrap_suits():
    safety = np.zeros((1, 3, 34), int)
    safety[:, 0, [0, 3, 6]] = RIVER
    safety[:, 1, 3] = AFTER_RIICHI
    safety[:, 2, [0, 6]] = RIVER
    scores = suji_scores(safety, np.array([[[0, 3, 6, 9, 27]]]))
    assert scores[0].tolist() == [[1, 1, 1, 3, 1], [3, 3, 3, 3, 1], [3, 1, 3, 3, 1]]
    safety[0, 2, 6] = 0
    assert suji_scores(safety, np.array([[[3]]]))[0, 2, 0] == 2


def test_rank_equal_weight_per_mixed_seat_and_tied_minima():
    c = Counter()
    eligible = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0]], bool)
    legal = np.array([[1, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], bool)
    scores = np.array(
        [[0.2, 0.2, 0.4, 0.0], [0.6, 0.1, 0.0, 0.0], [0.0] * 4, [0.0] * 4]
    )
    rank_pairs(c, eligible, legal, {"ron": scores})
    assert c["decisions"] == 3 and c["n"] == 2
    assert c["uniform"] == pytest.approx(1 / 3 + 1 / 2)
    assert c["ron"] == 1.25 and c["ron_min"] == 0.5


def test_discard_diagnosis_owners_costs_and_web_comparison(capsys):
    own = np.array([[False, True, True]])
    reached = np.array([[True, False, False]])
    p = np.zeros((1, 3, 49))
    p[0, :, 0] = [0.1, 0.5, 0.25]
    p[0, 0, 35:38] = [0.8, 0.1, 0.2]
    p[0, 1, 35:38] = [0, 0.2, 0.8]
    p[0, 0, 1:4] = [0.01, 0.05, 0.1]
    legal = np.zeros((1, 3, 14), bool)
    legal[0, 0, 0] = legal[0, 1, 0] = legal[0, 1, 2] = True
    price = np.full(legal.shape, 1000.0)
    price[0, 0, 0] = 8500
    risk = p[..., :1] * p[..., 35:49]
    x = {
        "allowed": np.arange(14)[None] < 3,
        "picked": np.array([0]),
        "shanten": np.array([[1, 2, 1] + [0] * 11]),
        "legal": legal,
        "risk": risk,
        "price": price,
        "payment": legal * 3900,
        "faces": np.arange(14)[None],
        "actions": np.array([[2, 0, 1] + [0] * 11]),
    }
    archived = np.zeros((1, 3, 3, 4))
    archived[0, [2, 0, 1], :, 0] = risk[0, :, :3].T
    archived[0, [2, 0, 1], :, 1] = (risk * price / 8000)[0, :, :3].T
    web = p[..., :35].copy()
    web[0, 0, 1:4] = [0.8, 0.1, 0.2]
    out = defaultdict(Counter)
    diagnose(
        out,
        x,
        np.array([True]),
        own,
        reached,
        ~own,
        p,
        reached[..., None],
        np.zeros((1, 3, 34), int),
        archived,
        web,
    )
    assert out["inputs"]["risk"] == out["inputs"]["expected"] == 0
    assert out["played"]["both"] == out["min"]["exposed"] == 1
    assert out["played_offers"]["actual"] == 2
    assert out["web_preserve"]["exposed"] == out["min_preserve"]["exposed"] == 1
    assert out["public"]["exposed"] == out["web"]["exposed"] == 0
    assert out["price_switch"]["avoided"] == 1
    assert out["cost"]["n"] == out["8000+"]["n"] == 1
    assert out["8000+"]["actual"] == 3900
    assert out["rival_riichi"]["wait"] == 0 and out["rival_riichi"]["web"] == 1
    show_diagnosis(out, "epsilon", "rival")
    assert "웹 리치 확정" in capsys.readouterr().out
    json.dumps(out, allow_nan=False)


def test_paired_choice_intervals_keep_swapped_seeds_together():
    from experiments.mahjong_wu_audit_diagnosis import (
        matched_stats,
        show_matched,
        snapshot,
    )

    c = defaultdict(Counter)
    pairs = [snapshot(c)]
    assert matched_stats(pairs) == {}
    for n in (2, 4):
        c["played"].update(n=n, exposed=n // 2)
        c["min"].update(n=n, exposed=0)
        c["web_public"].update(n=n, exposed=n)
        pairs.append(snapshot(c))
    result = matched_stats(pairs)
    assert result["pairs"] == [[0, 0, 0, 0], [2, 1, 0, 2], [4, 2, 0, 4]]
    assert result["ci_pp"] == {"min": [-50.0, -50.0], "web_public": [50.0, 50.0]}
    assert not matched_stats(pairs[:2])["ci_pp"]
    show_matched({"WU": result, "other": {}})
    json.dumps(result, allow_nan=False)


def test_pooled_auc_filters_missing_includes_ties_and_omits_one_class(capsys):
    from experiments.mahjong_wu_audit_diagnosis import ForecastScores, show_scores

    scores = ForecastScores()
    mask = np.ones(3, bool)
    scores.add(
        "target",
        "tenpai",
        mask,
        np.array([0, 0, -1]),
        np.array([0.1, 0.3, 0.5]),
        np.full(3, 0.5),
    )
    assert scores.summarize()["target"]["tenpai"]["wu"]["auc"] is None
    scores.add(
        "target",
        "tenpai",
        mask,
        np.array([1, 1, -1]),
        np.array([0.3, 0.4, 0.1]),
        np.full(3, 0.5),
    )
    result = scores.summarize()
    c = result["target"]["tenpai"]
    assert c["n"] == 4 and c["positive"] == 2
    assert c["wu"]["auc"] == pytest.approx(0.875)
    assert c["web"]["auc"] == 0.5 and c["web"]["skill"] == 0
    assert c["wu"]["brier"] == pytest.approx((0.01 + 0.09 + 0.49 + 0.36) / 4)
    show_scores(result, "mahjax", "wu")
    assert "0.875" in capsys.readouterr().out
    json.dumps(result, allow_nan=False)


def test_quiet_auc_compares_only_same_discard_count_and_open_status(capsys):
    from experiments.mahjong_wu_audit_diagnosis import ForecastScores, show_scores

    scores = ForecastScores()
    for y, p in [([1, 0, 1], [0.9, 0.8, 0.4]), ([0, -1, 1], [0.5, 0.9, 0.8])]:
        scores.add(
            "rival_other",
            "tenpai",
            np.ones(3, bool),
            np.array(y),
            np.array(p),
            strata=np.array([12, 13, 14]),
        )
    result = scores.summarize()
    c = result["rival_other"]["tenpai"]
    # Only the two rows at code 12 have both classes.
    assert c["matched_pairs"] == 1
    assert c["wu"]["matched_auc"] == 1
    assert c["wu"]["auc"] < 1
    assert (c["wu"]["hits"], c["wu"]["predicted"]) == (2, 4)
    show_scores(result, "epsilon", "rival")
    assert "적중 2  오탐 2  놓침 1" in capsys.readouterr().out


def test_auc_conditions_separate_known_safety_from_unseen_ron_and_wait():
    from experiments.mahjong_wu_audit_diagnosis import ForecastScores, collect_scores

    scores = ForecastScores()
    own = np.array([[True, False, False]])
    reached = np.array([[False, True, False]])
    allowed = np.arange(14)[None] < 3
    safe = np.zeros((1, 3, 34), int)
    safe[0, 1, 5] = RIVER
    y = np.zeros((1, 3, 49))
    y[0, 1, [0, 3, 36]] = 1
    p = y.copy()
    x = {
        "allowed": allowed,
        "faces": np.array([[5, 2, 1] + [0] * 11]),
        "legal": y[..., 35:49] == 1,
        "risk": p[..., 35:49],
    }
    collect_scores(
        scores, x, np.array([True]), own, reached, ~own, p, y, safe, p[..., :35], True
    )
    result = scores.summarize()
    target = result["target"]
    assert target["tenpai"]["n"] == 2
    assert target["wait_ready"]["n"] == 33
    assert target["ron_ready"]["n"] == 3
    assert target["ron_ready_unknown"]["n"] == 2
    assert target["ron_unknown"]["n"] == 5
    assert target["wait_vs_ron"]["web"]["auc"] == 1
    assert "ron_ready" not in result["wu_other"]
    assert result["rival_riichi"]["tenpai"]["wu"]["skill"] is None


def test_ron_pairs_never_mix_seats_and_exclude_dora_from_yaku_changes():
    from experiments.mahjong_wu_audit_diagnosis import ron_pairs
    from vlm_rl.envs.mahjong.constants import YAKUS

    valid = np.array([[[1, 1, 1, 0], [0, 1, 0, 0]], [[0, 0, 0, 0], [1, 0, 0, 0]]], bool)
    price = np.zeros(valid.shape)
    paid = np.zeros(valid.shape)
    yaku = np.zeros(valid.shape, np.int64)
    paid[0, 0] = [2000, 2000, 8000, 12000]
    price[0, 0] = [2000, 4000, 4000, 8000]
    yaku[0, 0] = [1, 1 | (1 << YAKUS.index("dora")), 1 | (1 << 8), 0]
    c = Counter()
    ron_pairs(c, valid, price, paid, yaku)
    assert c == Counter(
        seats=1,
        pairs=3,
        different_price=2,
        correct=1,
        tied=1,
        gap_absolute_error=12000,
        gap_zero_error=12000,
        different_yaku=2,
        different_both=2,
    )
    ron_pairs(c, valid & False, price, paid, yaku)
    assert c["pairs"] == 3
    json.dumps(c, allow_nan=False)
