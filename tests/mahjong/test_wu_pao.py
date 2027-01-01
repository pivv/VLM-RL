"""Use public responsibility quotes for one match-level rare PRISM draw."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_prism as prism
from experiments.mahjong_curriculum import pao_table
from experiments.mahjong_rare import RareReview, pao_contrast
from experiments.mahjong_wu_special import Specialty
from vlm_rl.envs.mahjong import wt_batch

from .test_t_inputs import policy
from .test_wu_tables import imported


@pytest.fixture(scope="module")
def model():
    return policy("WU").eval()


@torch.inference_mode()
@pytest.mark.parametrize("rate", [0, 0.5, 1])
def test_public_liability_native_matches_reference(model, rate):
    # Both directions of the same contrast, plus lookalike melds which do
    # not complete a family. Neither hidden targets nor an actual call is used.
    n = 32
    games = [
        pao_table(i // 8, 169, winds=bool(i & 1), control=bool(i & 2)) for i in range(n)
    ]
    actions = np.array([pair[(i >> 2) & 1] for i, (_, _, pair) in enumerate(games)])
    with wt_batch.feature_backend("cpu"):
        tables = imported([t for t, _, _ in games])
        pool = tables[0].pool
        pool.states[::2, 38] = 17
        rows = wt_batch.encode_batch(model, [t.observation for t in tables])
        inputs = model._inputs(rows)
        flow = SimpleNamespace(
            slots=2 * torch.arange(n),
            edges=torch.arange(n),
            keys=[(i, 0) for i in range(n)],
        )
        rare = {i: RareReview(i, 2, pao_rate=rate) for i in range(n)}
        sample = Specialty(
            SimpleNamespace(pool=pool, budget=2),
            flow,
            {},
            {},
            {},
            rare,
            False,
            None,
            (),
        )
        specs = np.zeros((n, 21), np.int32)
        specs[:, 0] = flow.slots.numpy()
        reviews = np.zeros((n, 32), np.int32)
        # An ordinary rare route stays available when the draw misses.
        reviews[:, 20] = 5
        reviews[:, 21] = [
            pair[1 - ((i >> 2) & 1)] for i, (_, _, pair) in enumerate(games)
        ]
        keep = sample.step(
            specs,
            reviews,
            np.zeros((n, 8), np.int32),
            inputs[2].contiguous().numpy(),
            inputs[7].contiguous().numpy(),
            inputs[4].contiguous().numpy(),
            None,
            None,
            situation=inputs[10].contiguous().numpy(),
            actions=actions,
            risk=None,
        )
        assert keep.all()
        _, reports = sample.close(flow, None, [], tables)
        counts, reference = Counter(), Counter()
        for i, ((t, _, pair), obs) in enumerate(zip(games, rows, strict=True)):
            a = int(actions[i])
            b = pao_contrast(t, obs, a)
            if i & 2:
                assert b is None
            else:
                assert b is not None
                assert (a == pair[0]) != (b == pair[0])
            rare[i].observe(t, obs, a, None, proposal=reviews[i])
            expected = rare[i].extra(set(), reference)
            sample.references[i][17] = (id(obs), t)
            sample.bind(
                i,
                SimpleNamespace(saved=[], finals=[]),
                reports[i],
                counts,
                expected=([], [], [], [], expected),
            )
        assert counts == reference
        assert counts["rare.added"] == n
        assert counts["rare.pao_matches"] == (n // 2 if rate else 0)
        assert counts["rare.pao_eligible"] == (n // 2 if rate else 0)
        if rate == 0.5:
            assert 0 < counts["rare.group.liability"] < n // 2
        else:
            assert counts["rare.group.liability"] == rate * (n // 2)


def test_liability_respects_exceptions_collisions_and_one_slot():
    game = SimpleNamespace(result={"wins": []})
    sample = RareReview(1, 2, pao_rate=1)
    sample.offer("yao9", game, 1, (0, 1))
    sample.offer("pao", game, 2, (1, 0))
    sample.offer("yakuman", game, 3, (0, 1))
    for used, wanted in [(set(), "yao9"), ({1}, "pao"), ({1, 2}, "yakuman")]:
        counts = Counter()
        (root,) = sample.extra(used, counts)
        assert root.kind == "rare_" + wanted
        assert counts["rare.pao_matches"] == 1
        assert counts["rare.yao9_matches"] == counts["rare.pao_with_yao9"] == 1
        assert counts["rare.pao_eligible"] == int(wanted == "pao")


def test_rare_frequency_before_and_after_selection(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "130")
    row = {
        "iteration": 10,
        "start": "normal",
        "matches": 100,
        "rounds": 1000,
        "rare.matches": 100,
        "rare.candidates.yao9": 21,
        "rare.hands.yao9": 20,
        "rare.yao9_matches": 18,
        "branch_kind.rare_yao9": 15,
        "rare.candidates.pao": 50,
        "rare.hands.pao": 10,
        "rare.pao_matches": 9,
        "rare.pao_with_yao9": 3,
        "branch_kind.rare_pao": 2,
    }
    prism.show([row], 10, effect="compare")
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "구종구패 21 20 2.000% 18.00% 15 1,228.8" in text
    assert "책임지불 위험 50 10 1.000% 9.00% 2 163.8" in text
    assert "동시 후보 3/100반장" in text
    legacy = {k: v for k, v in row.items() if not k.endswith(("_matches", "with_yao9"))}
    prism.show([legacy, row], 10, effect="compare")
    text = " ".join(capsys.readouterr().out.replace("|", " ").split())
    assert "희귀 유형 후보 건수 후보 국 국 비율 실행 실행/8192반장" in text
    assert "구종구패 42 40 2.000% 30 1,228.8" in text
    assert "동시 후보 3/100반장" in text


def test_pao_monitor_excludes_old_sampling_period(capsys):
    old = {"iteration": 380, "start": "normal", "rare.matches": 8192}
    new = {
        **old,
        "iteration": 381,
        "learner_session": {"pao_prism_rate": 0.5},
        "rare.candidates.pao": 400,
        "rare.pao_eligible": 100,
        "rare.group.liability": 51,
        "branch_kind.rare_pao": 50,
        "branch_kind.rare_dora": 150,
    }
    prism.show([old, new], 10)
    text = capsys.readouterr().out
    assert "381~381" in text and "책임지불 추첨 50.0%" in text
    assert (
        "후보 400타  추첨 대상 100/8,192반장  선정 51  실행 50지점 (전체 25.00%)"
        in text
    )
