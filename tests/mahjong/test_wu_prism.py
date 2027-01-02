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
        "pao_prism_rate": 1.0,
        "rare_prism_version": 2,
        "prism_layout": "q2",
    }
    assert launch({}) == launch(old) == launch(expected) == expected
    saved = dict(expected, pao_prism_rate=0.5)
    del saved["rare_prism_version"]
    assert launch(saved) == expected
    assert launch(dict(saved, pao_prism_rate=0.25))["pao_prism_rate"] == 0.25
    assert launch(launch(saved, pao_prism_rate=0.5))["pao_prism_rate"] == 0.5
    tuned = launch(expected, prism_keep="wait_switch=0.8", prediction_prism_rate=0.35)
    assert tuned["prism_layout"] == "q2"
    assert launch(tuned) == tuned
    assert launch(tuned, prism_preset="q2") == expected
    classic = launch(tuned, prism_preset="classic")
    assert (
        launch(classic)
        == classic
        == dict(old, prism_layout="classic", pao_prism_rate=1.0, rare_prism_version=2)
    )
    custom = dict(old, prediction_prism_rate=0)
    assert launch(custom) == dict(
        custom, prism_layout="classic", pao_prism_rate=1.0, rare_prism_version=2
    )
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


def test_post_riichi_ankan_reservoir_and_collision():
    choices = [SimpleNamespace(kind=k) for k in ("pass", "ankan")]
    seat = SimpleNamespace(reached=False)
    table = SimpleNamespace(
        turn=0, choices=choices, observation=SimpleNamespace(seats=[seat])
    )
    obs = [object() for _ in range(4)]
    selector = ppo.cf.Selector(55, 1, prism=True)
    state = selector.rng.getstate()
    selector.offer_riichi_ankan(table, obs[0], 0)
    assert selector.riichi_ankan is None
    seat.reached = True
    for i, o in enumerate(obs):
        selector.offer_riichi_ankan(table, o, i % 2)
    assert selector.rng.getstate() == state
    root = selector.riichi_ankan
    assert root.table is not table and root.obs_id in set(map(id, obs))
    counts = Counter()
    groups = ([], [])
    selector.add_riichi_ankan(groups, counts)
    assert groups == ([root], [])
    assert counts["riichi.ankan.eligible"] == counts["riichi.ankan.matches"] == 1
    assert prism.slot(root.kind) == "리치 후 안깡"
    assert prism.slot("ankan") == "기본"
    assert prism.retain(groups, prism.parse_keep("riichi_ankan=0"), counts) == ([], [])
    selector = ppo.cf.Selector(56, 1, prism=True)
    selector.offer_riichi_ankan(table, obs[0], 1)
    existing = SimpleNamespace(obs_id=id(obs[0]), kind=prism.EXTRA_GAP)
    groups = ([], [existing])
    selector.add_riichi_ankan(groups, counts)
    assert groups == ([], [existing]) and selector.riichi_ankan is None
    assert counts["riichi.ankan.collision"] == 1


def test_kan_and_liability_monitor_separates_occurrence_from_sampling(capsys):
    old = {
        "iteration": 423,
        "start": "normal",
        "matches": 8192,
        "learner_session": {"pao_prism_rate": 0.5},
        "rare.matches": 8192,
        "riichi.ankan.offers": 1234,
    }
    new = {
        **old,
        "iteration": 424,
        "matches": 1000,
        "branch_steps": 20000,
        "rare.matches": 1000,
        "rare.pao_matches": 100,
        "rare.pao_eligible": 50,
        "rare.group.liability": 25,
        "branch_kind.rare_pao": 25,
        "prism_kind.rare_pao.steps": 80,
        "riichi.ankan.matches": 1000,
        "riichi.ankan.offers": 90,
        "riichi.ankan.taken": 75,
        "riichi.ankan.eligible": 80,
        "riichi.ankan.collision": 3,
        "prism_selected.riichi_ankan": 77,
        "branch_kind.riichi_ankan": 76,
        "prism_kind.riichi_ankan.steps": 110,
        "riichi.ankan.better.kan": 30,
        "riichi.ankan.better.pass": 20,
        "riichi.ankan.better.tie": 26,
        "riichi.ankan.gap": -7600,
    }
    prism.show([old, new], 10, effect="brief")
    text = capsys.readouterr().out
    assert "424~424" in text and "후보 발생 100/1,000반장 (10.00%)" in text
    assert "추첨 대상 5.00%  실행 2.50%  분기 비용 0.40%" in text
    assert "기회 90회  대상 80/1,000반장 (8.00%)" in text
    assert "실행 76  비용 0.55%" in text and "기존 슬롯 중복 3" in text
    assert "안깡 우세 30  패스 우세 20  동률 26  안깡−패스 평균 -100.0점" in text
    prism.show([old, new], 10, effect="brief", compact=True)
    text = capsys.readouterr().out
    assert "리치 후 안깡" in text and "0.55%" in text and "0.40%" in text
    assert "안깡 우세" not in text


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
