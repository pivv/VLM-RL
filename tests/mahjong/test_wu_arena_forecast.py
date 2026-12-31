"""WU arena diagnostics use the original outputs and verified hands only."""

import gzip
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_arena_forecast as forecast
from experiments import mahjong_wu_evaluation as ev
from experiments.mahjong_arena_stats import Behavior
from experiments.mahjong_wu_diagnostics import Predictions
from experiments.mahjong_wu_scores import Scores
from experiments.run_storage import write_json
from vlm_rl.envs.mahjong import opponents

from .test_riichi_kan import READY, deal, discard_draw


def test_pooled_auc_including_ties_agrees_with_training():
    meter = Predictions()
    p = torch.tensor([0.01, 0.02, 0.2, 0.2, 0.95, 1.0])
    y = torch.tensor([1, 0, 1, 0, 0, 1])
    meter.binary("example", p, y)
    expected = meter.report()["example"]
    total = Counter()
    for label in (0, 1):
        single = Counter()
        for prob in p[y == label]:
            forecast.binary(single, "example", prob, label)
        total.update(single)
    forecast.binary(total, "one_class", 0.4, 0)
    forecast.finalize(total)
    assert not any(k.startswith("bin.") for k in total)
    assert "forecast.one_class.auc" not in total
    assert total["forecast.example.auc"] == expected["auc"]
    assert total["forecast.example.brier"] / len(y) == pytest.approx(expected["brier"])


def test_forecast_on_actual_legal_alternatives_only_for_rival():
    south = [3, 3, 4, 4, 6, 8, 10, 13, 15, 18, 20, 22, 24]
    t = deal(READY, [33, 32], south)
    discard_draw(t, 0, "riichi")
    while t.choices[0].kind == "pass":
        t.play(0)
    v = t.observation
    assert v.seat == 1
    hit = next(tile for tile in v.hand if tile // 4 == 20)
    probabilities = np.zeros((3, 49))
    probabilities[2, 0] = 0.9
    probabilities[2, 35 + v.hand.index(hit)] = 0.8
    truth = opponents.discard_targets(t.board, v, points=True)
    assert truth[2, 35 + v.hand.index(hit)] == 1
    stats = Counter()
    forecast.discard(t, hit, probabilities, 0, stats)
    forecast.finalize(stats)
    assert "forecast.tenpai.n" not in stats  # Only east is the rival and has declared.
    assert stats["forecast.ron_riichi.n"] == (truth[2, 35:49] >= 0).sum()
    assert stats["forecast.ron_riichi.auc"] == 1
    assert stats["forecast.no_safe_riichi.n"] == 1
    assert stats["forecast.hand_ron.sum"] == 1
    assert stats["forecast.ron.pred"] == pytest.approx(0.72)
    assert stats["forecast.ron.true"] == 1
    t.board.players[0].is_temp_furiten = True
    stats = Counter()
    forecast.discard(t, hit, probabilities, 0, stats)
    assert stats["forecast.ron.true"] == 0
    assert "forecast.hand_ron.n" not in stats


def test_reach_and_hold_denominators_are_separate_from_choice_rates():
    t = deal(READY, [33])
    v = t.observation
    declare = next(c for c in v.choices if c.kind == "riichi")
    hold = next(
        c for c in v.choices if c.kind == "discard" and c.tiles == declare.tiles
    )
    other = next(
        c
        for c in v.choices
        if c.kind == "discard"
        and not any(a.kind == "riichi" and a.tiles == c.tiles for a in v.choices)
    )
    observer = Behavior(0)
    for move in (hold, other, declare):
        observer.inspect(
            t, {"seat": 0, "deal": 0, "index": v.choices.index(move), "forced": False}
        )
    stats = observer.seats[0]
    assert stats["riichi.first"] == 1 and stats["riichi.first_declared"] == 0
    for arm in ("declare", "hold", "other"):
        assert stats[f"riichi.choice.closed.{arm}.offers"] == 1

    p = np.full((3, 2, 3), 0.1)
    p[:, 1] = 0.3
    reading = Scores(None, None, np.zeros(14), p)
    cuts = [(0, v, hold, reading), (1, v, declare, reading)]
    seats = [Counter() for _ in range(4)]
    wins = [{"seat": 2, "from": 0}, {"seat": 3, "from": 0}]
    forecast.outcomes(cuts, 1, wins, 0, seats)
    # The earlier hold counts both winners. The declaration itself dealt in.
    assert seats[0]["forecast.response_hold_later_hit.n"] == 3
    assert seats[0]["forecast.response_hold_later_hit.true"] == 2
    assert seats[0]["forecast.response_hold_later_hit.pred"] == pytest.approx(0.3)
    assert "forecast.response_reach_later_hit.n" not in seats[0]
    seats = [Counter() for _ in range(4)]
    forecast.outcomes(cuts, 2, wins, 1, seats)
    # Only seat 1 is a rival. A loss to another WU is a negative, not censored.
    assert seats[0]["forecast.response_reach_later_hit.n"] == 1
    assert seats[0]["forecast.response_reach_later_hit.true"] == 0
    assert seats[0]["forecast.response_reach_later_hit.pred"] == pytest.approx(0.3)
    forecast.outcomes(cuts, 2, [{"seat": 0, "from": 1}], 1, seats)
    assert seats[0]["forecast.response_reach_later_ron.true"] == 1


def test_push_to_fold_requires_a_prior_push_and_uninterrupted_reply():
    v = deal(READY, [33]).observation
    observer = replace(v.seats[1], discards=(v.hand[0],))
    rival = replace(v, seats=(v.seats[0], observer, *v.seats[2:]))
    push = next(c for c in v.choices if c.kind == "discard" and c.tiles == v.hand[-1:])
    fold = next(c for c in v.choices if c.kind == "discard" and c.tiles == v.hand[:1])
    start = (1, replace(v, seat=1), push, None)
    before = (0, rival, push, None)
    reply = (3, rival, fold, None)
    assert forecast._switch([before, start, reply], 1, 1, 0) is True
    assert forecast._switch([before, start, before], 1, 1, 0) is False
    assert forecast._switch([reply, start, reply], 1, 1, 0) is None
    assert forecast._switch([before, start, start, reply], 1, 1, 0) is None
    intervening = (2, replace(v, seat=2), replace(push, kind="riichi"), None)
    assert forecast._switch([before, start, intervening, reply], 1, 1, 0) is None


def test_report_by_checkpoint_including_legacy_results_and_live_training(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("COLUMNS", "128")
    write_json(tmp_path / "run.json", {"schedule": ["normal", "yaku", "normal"]})
    write_json(tmp_path / "commit-0003.json", {"step": 3})
    with gzip.open(tmp_path / "metrics.jsonl.gz", "wt") as log:
        for i, start in enumerate(("normal", "yaku", "normal"), 1):
            print(
                json.dumps(
                    {
                        "iteration": i,
                        "start": start,
                        "offers.riichi": 10,
                        "actions.riichi": 7,
                        "predictor_metrics": {"tenpai_quiet": {"auc": i / 4, "n": 100}},
                    }
                ),
                file=log,
            )
        log.write('{"iteration":4')  # pending, outside the committed window
    stats = {
        "hands": 120,
        "offers.riichi": 10,
        "actions.riichi": 6,
        "riichi.choice.reach.declare.offers": 1,
        "riichi.choice.reach.hold.offers": 3,
        "riichi.choice.closed.declare.offers": 5,
        "riichi.choice.closed.other.offers": 1,
        "forecast.hand_ron.n": 4,
        "forecast.hand_ron.sum": 3,
        "forecast.tenpai.n": 2,
        "forecast.tenpai.auc": 1,
        "forecast.tenpai.true": 1,
        "forecast.tenpai.pred": 0.75,
        "forecast.tenpai.brier": 0.125,
        "forecast.ron.n": 4,
        "forecast.ron.pred": 0.75,
        "forecast.ron.true": 1,
        "forecast.ron.brier": 0.3,
        "forecast.response_reach_later_hit.n": 8,
        "forecast.response_reach_later_hit.true": 2,
        "forecast.response_reach_later_hit.pred": 1.5,
        "forecast.response_reach_later_hit.brier": 1.2,
    }
    for step, name in ((1, "epsilon"), (1, "mahjax"), (2, "mahjax")):
        ev.journal(
            tmp_path,
            {
                "id": [step, name],
                "type": "arena",
                "step": step,
                "opponent": name,
                "result": {"pairs": 32},
                "behavior": {
                    "ppo": stats if name == "mahjax" else {"hands": 200},
                    name: {"offers.riichi": 20, "actions.riichi": 7}
                    if name == "mahjax"
                    else {},
                },
            },
        )
    ev.show_results(tmp_path, predictor=True)
    text = " ".join(capsys.readouterr().out.split())
    assert (
        "대상 | 반장 WU기회 WU선언율 상대기회 상대선언율" in text and "wh" not in text
    )
    assert "자기3 |" in text and "자기1 |" in text and "epsilon@1 | 64" in text
    assert "mahjax@2 | 64 10 60.0% 20 35.0% 37.50/50.00 2 0.0625 18.75/25.00" in text
    assert "자기3 | - 10 70.0% - -" in text
    assert "mahjax@2 | 30.0% 10.0% 83.3% 25.0%" in text
    assert "자기3 | 0.750/100 - 자기1 | 0.250/100 -" in text
    assert "mahjax@2 | 1.000/2 0.750/4" in text.replace("/ ", "/")
    assert "선언 후 | 표본 방총 mahjax@2 | 8 18.75/25.00" in text
    assert "-/" not in text
    assert "mahjax@1" not in text and "miai-c" not in text
    ev.journal(
        tmp_path,
        {
            "id": [3, "epsilon"],
            "type": "arena_error",
            "step": 3,
            "opponent": "epsilon",
            "error": "cancelled",
        },
    )
    ev.show_results(tmp_path, predictor=True, last=3)
    text = " ".join(capsys.readouterr().out.split())
    assert "3회 epsilon 대결 실패" in text and "epsilon@3" not in text
    assert text.count("epsilon@1") == 1 and "mahjax@1" in text and "mahjax@2" in text
    ev.show_results(tmp_path, predictor=True, only_step=2, opponent="mahjax")
    text = " ".join(capsys.readouterr().out.split())
    assert (
        "자기1 |" in text
        and "mahjax@2 |" in text
        and "자기3" not in text
        and "epsilon" not in text
    )
