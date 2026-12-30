"""Public riichi responses, paired settlement and independent Actor diagnostics."""

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_wu_effect as effect
from experiments import mahjong_wu_prism as prism
from experiments import mahjong_wu_push_fold as response
from experiments.mahjong_wu_special import Specialty
from vlm_rl.envs.mahjong import wt_batch, wu_contrasts

from .test_riichi_kan import READY, deal
from .test_wu_tables import imported


def test_response_native():
    with wt_batch.feature_backend("cpu"):
        n = 12
        tables = imported([deal(READY, [33]) for _ in range(n)])
        pool = tables[0].pool
        slots = 2 * torch.arange(n)
        state = pool.states[::2]
        state[:, 38] = 17
        state[:, 0] = 7
        state[:, 4:8] = torch.tensor([100, 300, 200, 150])
        state[1:, 57 + 28] |= 4
        state[3, 57 + 56] |= 4  # one common-safe test fails
        state[5, 57] |= 4  # already declared
        state[6, 59] = 1
        state[6, 60] = 6
        state[7, 4:8] = torch.tensor([300, 100, 200, 150])
        sampler = {i: SimpleNamespace(rng=Random(i)) for i in range(n)}
        flow = SimpleNamespace(
            keys=[(i, 0) for i in range(n)], slots=slots, edges=torch.arange(n)
        )
        bank = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            sampler,
            {},
            {},
            {},
            True,
            None,
            (),
            prediction=False,
            push_fold=True,
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = slots.numpy()
        review = np.zeros((n, 32), np.int32)
        review[:, 6:13] = -1
        options = tables[0].choices
        h, r, b = len(options) - 2, len(options) - 1, 2
        x = np.zeros((n, len(options), 11), np.int64)
        for i in (h, r, b):
            x[:, i, 0] = 1
            x[:, i, 2] = tables[0].observation.hand.index(options[i].tiles[0]) + 1
        x[:, h, 1], x[:, r, 1] = -1, 1
        x[[6, 8, 9, 10], r, 0] = 0
        p, q = x[0, h, 2] - 1, x[0, b, 2] - 1
        risk = np.full((n, 14), 0.1, np.float32)
        risk[:, q] = 0.01
        safe = np.zeros((n, 14, 3), np.uint8)
        safe[:, q, 0] = 1
        safe[11, q, 0] = 0
        risk[11, q] = 0.099  # too close to count as risk reduction
        shape = np.zeros((n, 14, 6), np.float32)
        shape[:, q, 0] = 1
        shape[:, p, 4] = 0.25
        shape[4, q, 0] = 0
        shape[8:10, p, 0] = 1 / 3
        shape[10, p, 0] = 2 / 3
        candidates = np.zeros((n, len(options), 57), np.int64)
        candidates[8, h, 56] = 2
        quotes = np.zeros((n, 2, 232), np.int64)
        quotes[:, :, 0] = r + 1
        quotes[:, :, 2] = [1, 4]
        quotes[7, 1, 2] = 35
        quotes[:, :, 3] = 1
        quotes[:, :, 22] = [2, 3]
        quotes[:, :, 23] = 80
        quotes[6, :, 0] = h + 1
        quotes[6, :, 23] = 39
        labels = np.zeros((n, 926), np.int16)
        labels[2] = 1
        actions = np.full(n, b, np.int64)
        actions[2] = r
        best = np.zeros((n, 2), np.int64)
        best[2] = r
        keep = bank.step(
            specs,
            review,
            np.zeros((n, 8), np.int32),
            x,
            quotes,
            shape,
            labels,
            best,
            safety=safe,
            candidates=candidates,
            risk=risk,
            actions=actions,
        )
        _, report = bank.close(flow, None, [], tables)
        counts = Counter()
        found = {}
        for i, row in enumerate(report):
            bank.references[i][17] = (123, tables[i])
            folds = bank.bind(i, SimpleNamespace(saved=[], finals=[]), row, counts)[2]
            if folds:
                assert keep[i]
                found[i] = folds[0]
        assert set(found) == set(range(n)) - {0, 5, 11}
        assert found[1].actions == found[2].actions == (h, b, r)
        assert found[6].actions == (h, b)
        assert found[1].response_tags[:-1] == found[2].response_tags[:-1]
        assert {
            "fold",
            "ready",
            "chase",
            "s4",
            "reach",
            "wide",
            "high",
            "no_ron",
        } <= set(found[1].response_tags)
        assert "risk" in found[3].response_tags and "fold" not in found[3].response_tags
        assert "width" in found[4].response_tags
        assert {"open", "low"} <= set(found[6].response_tags)
        assert {"thin", "protect"} <= set(found[7].response_tags)
        assert {"one", "dora"} <= set(found[8].response_tags)
        assert {"one", "plain"} <= set(found[9].response_tags)
        assert "far" in found[10].response_tags
        assert counts["riichi.facing.no_safe"] == 2  # includes the filtered tiny gap
        assert counts["riichi.facing.push"] == 1
        assert counts["riichi.facing.safe_best"] == 1
        assert counts["riichi.facing.fold"] == 6
        assert counts["defense.response.offered.all"] == len(found)
        root = found[1]
        hint = [65535, 0, 1, 3, 4, 5, 6, 7, 0, -1, 3, 4, 5, 1, -1, -1, 0, 0]
        wu_contrasts.expand(root, hint)
        assert root.actions[:3] == (h, b, r)
        assert len(root.actions) <= 7
        assert prism.slot(root.kind) == "공수판단"
        assert not prism.retain([[root]], {"defense_sacrifice": 0}, counts)[0]


def test_response_reports_paired_results_and_protects_history(capsys):
    c = Counter()
    root = cf.Root(
        10,
        2,
        response.KIND,
        (0, 1, 2, 3),
        None,
        4,
        response_tags=("reach", "fold", "draw6"),
    )

    def record(back, reach, before, after, *, fold=True):
        root.response_tags = (
            ("reach", "fold", "draw6") if fold else ("reach", "risk", "draw7")
        )

        def arm(i, trials):
            return cf.Comparison(0, i, sum(trials) / len(trials), response.KIND, trials)

        pair = cf.Comparison(
            0,
            1,
            sum(back) / len(back),
            response.KIND,
            back,
            additional=(arm(2, reach), arm(3, (7000, 6000))),
            effect_tags=effect.tags(root),
        )
        response.record(c, pair, root.response_tags)
        effect.account(c, pair, 1, before, after)

    record((1200, 2800), (-2000, -4000), 2, 1)
    record((-2000, -2500), (1000, 1100), 1, 2)
    record((-2000, -1500), (1200, 1400), 0, 2)
    record((2500, 2500), (0, 0), 0, 3, fold=False)
    record((3000, -1), (0, 0), 0, 1)
    p = "defense.response."
    assert c[p + "reach_fold.points"] == -5000 + 3300 + 3050 - 1499.5
    assert c[p + "reach_risk.loss"] == 1
    assert c[p + "progress_fold.draw6.win"] == c[p + "progress_fold.draw6.loss"] == 2
    assert c[p + "reach_hold.draw6.win"] == 2
    assert c[p + "overfold.fixed"] == c[p + "overpush.fixed"] == 1
    assert c[p + "overreach.unknown"] == c[p + "underreach.fixed"] == 1
    assert c[p + "overpush.errors"] == 1
    old = {
        "start": "normal",
        "iteration": 1,
        "matches": 10,
        "learner_session": {"prism_layout": "q2"},
    }
    c[p + "matches"] = 10
    new = dict(old, iteration=2, prism_effect_declare_first=True, **c)
    prism.show([old, new], 10, effect="공수")
    output = capsys.readouterr().out
    assert "2~2회" in output and "선언−보류" in output and "과수비" in output
    prism.history([old, new])
    log = capsys.readouterr().out
    assert "1~1회" in log and "2~2회" in log and log.count("공수판단 v1") == 1


def test_selfplay_first_offer_does_not_move_when_redeclared(capsys):
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_wu_display as display
    from experiments.mahjong_wu_riichi import record_choice

    t = deal(READY, [33])
    v = t.observation
    d = next(c for c in t.choices if c.kind == "riichi")
    hold = next(c for c in t.choices if c.kind == "discard" and c.tiles == d.tiles)
    other = next(c for c in t.choices if c.kind == "discard" and c.tiles != d.tiles)
    c = Counter()
    first = record_choice(c, v, hold)
    assert record_choice(c, v, other) == "riichi.choice.closed.other."
    record_choice(c, v, d)
    log = [
        {"seat": 0, "kind": "discard"},
        {"seat": 0, "kind": "riichi"},
        {"seat": 2, "kind": "ron"},
    ]
    ppo._riichi_settlement(
        c, {0: (False, True, first, 0)}, log, [dict(seat=2, **{"from": 0})]
    )
    assert c[first + "later"] == c[first + "redeclaration"] == c["riichi.direct"] == 1
    assert c[first + "direct"] == 0
    display.show_riichi_choices([dict(c, start="normal", iteration=120)], 1)
    out = capsys.readouterr().out
    assert "1/1/1 (33.3%)" in out and "전원 멘젠 보류" in out
    display.show_riichi_choices(
        [
            {
                "start": "normal",
                "iteration": 116,
                "offers.riichi": 10,
                "actions.riichi": 8,
            }
        ],
        1,
    )
    out = capsys.readouterr().out
    assert "8/10 (80.0%)" in out and "상대별 리치 선택 기록 없음" in out


def test_noise_check_runs_frozen_actor_and_restores_clean_mode(capsys):
    from experiments import mahjong_mixed as mixed
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_wu_noise as noise

    from .test_wu_ftt import build, setup

    model = mixed.policy_from_config(
        ppo.training_config(build(setup("--ftt-model")))
    ).eval()
    t = deal(READY, [33])
    info = {"seed": 3, "threat": "closed", "recorded": 0}
    result = noise.evaluate([(t, info)], model, (0.01, 0.05, 0.02), 2, 1, 1222)
    assert model.event_training is None and not model.event_seed.item()
    assert len(result["rows"][0]["p"]) == 3
    assert all(0 <= p <= 1 for p in result["rows"][0]["p"])
    noise.display(result)
    assert "전원 멘젠  선언 여부 재현" in capsys.readouterr().out
    for rate, kind in (((1, 0, 0), 1), ((0, 1, 0), 2), ((0, 0, 1), 3)):
        probe = noise.evaluate([(t, info)], model, rate, 1, 1, 1222)
        assert probe["rows"][0]["attempts"] == [kind]
