"""Voluntary-discard audit and paired archive invariants."""

import numpy as np
import pytest

from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_audit_report as report

from .test_wu_scale import build, chi_table, cli, options, policy_from_config, ppo


def test_contrast_new_danger_vs_avoided_and_unchanged_shanten():
    risk = np.array([[0.3, 0.2, 0.001], [0.2, 0.1, 0.9], [0.1, 0.1, 0.9]])
    legal = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 1]], bool)
    allowed = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 0]], bool)
    shape = np.array([[0, 0, 1], [0, 1, 1], [0, 0, 0]])
    picked = np.array([0, 0, 1])
    hits = np.array([1, 0, 1], bool)
    score = report.contrasts(
        risk, legal, allowed, shape, picked, hits, legal * 8000, risk * 8000
    )
    assert score["min_avoided"].tolist() == [True, False, False]
    assert score["min_new"].tolist() == [False, True, False]
    assert score["min_more_shanten"].tolist() == [True, True, False]
    assert score["same_legal"].tolist() == [False, False, True]
    assert score["unavoidable"].tolist() == [False, False, True]
    assert score["picked_min"].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="actual deal-in"):
        report.contrasts(
            risk, legal, allowed, shape, picked, ~hits, legal * 8000, risk * 8000
        )


def test_pair_must_have_both_lineups_with_matching_model(tmp_path):
    dest = tmp_path / "mahjax"

    def write(side, model="one"):
        audit.pack(
            dest / (side + ".npz"),
            meta=audit.encoded(
                {
                    "opponent": "mahjax",
                    "version": audit.VERSION,
                    "model": model,
                    "seed": 88,
                    "side": side,
                    "bot": "mahjax",
                    "focal": 0,
                    "oracle": False,
                }
            ),
        )

    write("ppo")
    assert not list(report.complete(dest, audit.VERSION))
    write("mahjax", "two")
    with pytest.raises(ValueError, match="metadata mismatch"):
        list(report.complete(dest, audit.VERSION))
    write("mahjax")
    assert len(list(report.complete(dest, audit.VERSION))) == 1
    assert report.interval([[1, 0, 1, 1, 1], [1, 0, 1, 1, 1]]) == {
        "actual": [-100.0, -100.0],
        "min": [0.0, 0.0],
    }


def test_predictors_replay_mixed_legal_widths_without_oracle_leakage():
    model = policy_from_config(
        ppo.training_config(
            build(options.settings(cli("--critic-mode", "vrpo", "--reader-passage"), 2))
        )
    ).eval()
    t = chi_table()
    views = [t.observation]
    hidden = [audit.oracle_state(t, views[-1], model)]
    t.play(1)
    views.append(t.observation)
    hidden.append(audit.oracle_state(t, views[-1], model))
    public = audit.predict(model, views, 1)
    both = audit.predict(model, views, 1, oracle=hidden)
    assert both["q"].shape == (2, both["actor"].shape[1], 4)
    for key in ("actor", "opponents", "p.call", "p.yaku", "greedy"):
        np.testing.assert_allclose(public[key], both[key], atol=1e-5)
    assert not np.isfinite(public["actor"][0, len(views[0].choices) :]).any()


def test_top_three_do_not_count_masked_exit_or_unranked_fourth_option():
    allowed = np.array([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], bool)
    danger = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], bool)
    q = np.array([[4, 3, 2, 1, 8], [1, 2, 3, 4, 5]], float)
    assert report.shortlist(q, allowed, danger).tolist() == [False, False]
    assert report.shortlist(-q, allowed, danger).tolist() == [True, False]
