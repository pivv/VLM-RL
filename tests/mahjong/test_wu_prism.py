"""Server-side PRISM sampling changes, selection collisions and history."""

import json
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu as wu
from experiments import mahjong_wu_prism as prism


def test_ftt_migrates_defaults_only_once_and_preserves_tuning(monkeypatch):
    monkeypatch.delenv("WU_PAO_PRISM_RATE", raising=False)
    for key in ("WU_PRISM_KEEP", "WU_PREDICTION_PRISM", "WU_PREDICTION_PRISM_RATE"):
        monkeypatch.delenv(key, raising=False)

    def launch(previous, **flags):
        args = SimpleNamespace(ftt_model=True, **flags)
        return prism.settings(args, previous, vrpo=True)

    old = {"prism_keep": {"wait_switch": 0.5}, "prediction_prism_rate": 0.5}
    expected = {
        "prism_keep": {"defense_sacrifice": 0.5, "hand_change": 0.5, "wait_switch": 1},
        "prediction_prism_rate": 0.25,
        "pao_prism_rate": 0.5,
        "prism_layout": "q2",
    }
    assert launch({}) == launch(old) == launch(expected) == expected
    tuned = launch(expected, prism_keep="wait_switch=0.8", prediction_prism_rate=0.35)
    assert tuned["prism_layout"] == "q2"
    assert launch(tuned) == tuned
    assert launch(tuned, prism_preset="q2") == expected
    classic = launch(tuned, prism_preset="classic")
    assert (
        launch(classic)
        == classic
        == dict(old, prism_layout="classic", pao_prism_rate=0.5)
    )
    custom = dict(old, prediction_prism_rate=0)
    assert launch(custom) == dict(custom, prism_layout="classic", pao_prism_rate=0.5)
    assert launch(launch(old, pao_prism_rate=0))["pao_prism_rate"] == 0
    for rate in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="pao-prism-rate"):
            launch(old, pao_prism_rate=rate)
    with pytest.raises(ValueError, match="VRPO"):
        prism.settings(SimpleNamespace(prism_preset="q2"), {})


def test_base_lottery_retains_belief_and_protects_all_finals():
    seen = set()
    for seed in range(50):
        roots = [
            SimpleNamespace(kind=k)
            for k in ("discard", "belief", "final_ron", "final_tsumo")
        ]
        repeats = roots.copy()
        prism.limit_base(roots, seed)
        prism.limit_base(repeats, seed)
        assert roots == repeats
        assert [r.kind for r in roots[1:]] == ["final_ron", "final_tsumo"]
        seen.add(roots[0].kind)
    assert seen == {"discard", "belief"}


def test_group_retention_covers_width_and_changes_with_individual_overrides():
    names = (
        "change_widen",
        "change_revive",
        "tactics_wide",
        "tactics_narrow",
        "defense_sacrifice",
        "tactics_riichi",
        "wait_switch",
        prism.EXTRA_GAP,
    )
    roots = [SimpleNamespace(kind=k, nonce=i, seed=9) for i, k in enumerate(names)]
    rates = prism.parse_keep(
        "hand_change=0,change_revive=1,defense_sacrifice=0,wait_switch=1"
    )
    (kept,) = prism.retain([roots], rates, Counter())
    assert [r.kind for r in kept] == [
        "change_revive",
        "tactics_riichi",
        "wait_switch",
        prism.EXTRA_GAP,
    ]
    assert prism.slot(prism.EXTRA_GAP) == "Q대조"


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_extra_q_uses_best_distinct_gap_after_rotation(monkeypatch, seed):
    monkeypatch.setattr(ppo.cf, "fork_table", lambda table: table)
    hints = []
    monkeypatch.setattr(
        ppo.wu_contrasts, "expand", lambda r, h: hints.append((r.nonce, h.item()))
    )
    picks = {}
    for i, score in enumerate([7, 20, 10, 5, 40, 100]):
        row = np.array([score, int(i != 5), 10 - i, 1, i, 1, i])
        ppo._offer_q(picks, seed, i, None, 0, row, 6, True)
        row[:] = -1
    groups = ([], [])
    counts = Counter()
    ppo._nominate_q(groups, seed, picks, counts)
    ppo._nominate_q(groups, seed, picks, counts, extra=True)
    first, second = groups[0]
    assert first.kind == "vrpo_" + ppo.vrpo.REASONS[seed % 3]
    assert second.kind == prism.EXTRA_GAP
    assert second.obs_id == (1 if first.obs_id == 4 else 4)
    assert first.nonce != second.nonce
    assert hints == [(r.nonce, r.obs_id) for r in groups[0]]
    assert counts["vrpo_nominated.policy_gap_extra"] == 1
    # A blocked runner-up cannot displace another review or duplicate a root.
    blocked = ([SimpleNamespace(obs_id=4)], [SimpleNamespace(obs_id=1)])
    ppo._nominate_q(blocked, seed, picks, counts, extra=True)
    assert list(map(len, blocked)) == [1, 1]


def test_exposure_is_paired_and_does_not_fill_missing_labels(capsys):
    prism.show_exposure({"defense.q_hit": 3})
    assert not capsys.readouterr().out
    prism.show_exposure(
        {
            "defense.exposure.belief.both": 1,
            "defense.exposure.discard.neither": 2,
            "defense.exposure.discard.unknown": 6,
            "defense.exposure.vrpo_policy_gap_extra.actor_only": 1,
            "defense.exposure.vrpo_other_down.q_only": 2,
        }
    )
    text = capsys.readouterr().out
    assert "전체 6지점  Q 1위 3 (50.00%)  Actor 1위 2 (33.33%)" in text
    assert "기본 3지점" in text and "미판정 제외 6" in text
    assert "Q대조 3지점  Q 1위 2" in text


def test_server_history_committed_boundaries_and_no_mixed_comparisons(
    tmp_path, monkeypatch, capsys
):
    old = {
        "prism_actions": "seven",
        "rank_prism_version": 5,
        "prediction_prism_rate": 0.5,
        "prism_keep": {"wait_switch": 0.5},
    }
    new = dict(old, prism_layout="q2")

    def row(i, session, start="normal"):
        return dict(
            iteration=i,
            start=start,
            start_unix=i,
            matches=100,
            env_steps=100,
            branch_steps=300,
            ppo_steps=99,
            ppo_prism_pairs=4,
            prism_rollin_rows=1,
            learner_session=session,
            **{"branch_kind.vrpo_policy_gap": 100, "branch_kind.chi": 100},
        )

    rows = [
        row(1, old),
        row(2, new, "tenpai"),
        row(3, new),
        row(4, dict(new, start_unix=40)),
        row(5, dict(new, prediction_prism_rate=0.25)),
        row(6, old),
    ]
    (tmp_path / "commit-0005.json").write_text('{"step":5}')
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def status(*flags):
        monkeypatch.setattr(
            sys, "argv", ["wu", "status", "--out", str(tmp_path), *flags]
        )
        wu.main()
        return capsys.readouterr().out

    text = status("--prism-history")
    assert "저장 1~1회  일반 1~100반장" in text
    assert "저장 3~4회  일반 101~300반장" in text
    assert "저장 5~5회  일반 301~400반장" in text
    assert "기본 2 · Q 1" in text and "기본 1 · Q 2" in text
    assert "분기 스텝 75.0%" in text and "PPO 비교·롤인 5.0%" in text
    assert "401~500" not in text and "오판 슬롯 25.0%" in text
    assert "오판 슬롯 25.0%" not in status("--prism-history", "--through", "4")
    assert "3~4회 중 2회" in status("--prism", "10", "--through", "4")
