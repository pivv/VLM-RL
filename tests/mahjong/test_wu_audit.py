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


def test_oracle_can_read_the_second_and_third_ron_offer(monkeypatch):
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import wu_table
    from .test_riichi_kan import multiple_ron

    model = policy_from_config(
        ppo.training_config(build(options.settings(cli("--critic-mode", "vrpo"), 2)))
    ).eval()
    assert model.oracle_forecast
    views, hidden = [], []
    play = Table.play

    def observe(table, index, **kwargs):
        if len(table.choices) == 2 and table.choices[1].kind == "ron":
            view = table.observation
            views.append(view)
            accepted = table._state.accepted_wins
            assert len(accepted) == len(views) - 1
            if accepted:
                with pytest.raises(ValueError, match="partially settled"):
                    wu_table.Lane.from_table(table)
            hidden.append(audit.oracle_state(table, view, model))
            assert table._state.accepted_wins == accepted
            snap = hidden[-1][1]
            assert snap[17] == view.seat
            if not accepted:
                np.testing.assert_array_equal(
                    snap[40:152], wu_table.Lane.from_table(table)._snap[40:152]
                )
            else:
                np.testing.assert_array_equal(snap[40:152], hidden[0][1][40:152])
        return play(table, index, **kwargs)

    monkeypatch.setattr(Table, "play", observe)
    t = multiple_ron("tenhou", (1, 2))
    assert len(views) == 3 and len(t.result["wins"]) == 2
    scores = audit.predict(model, views, 2, oracle=hidden)
    assert scores["q"].shape == (3, 2, 4)
    assert np.isfinite(scores["q"]).all()
    np.testing.assert_allclose(
        scores["actor"], audit.predict(model, views, 2)["actor"], atol=1e-5
    )


def test_record_resumes_after_partial_pair(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from experiments import mahjong_mixed, mahjong_wu_review as review

    args = SimpleNamespace(
        arena=tmp_path / "arena",
        out=tmp_path / "audit",
        model=tmp_path / "model.pt",
        device="cpu",
        batch=4,
        oracle=True,
        pairs=2,
        opponents=["mahjax"],
    )
    args.model.write_bytes(b"wu")
    digest = review.digest(args.model)
    folder = args.arena / "mahjax"
    folder.mkdir(parents=True)

    def save(name, data):
        (folder / f"{name}.json").write_text(json.dumps(data))

    save("config", {"checkpoint": digest, "opponent": "mahjax"})
    save("comparison", {"A": {"sha256": digest}, "pairs": 2})
    items = [dict(seed=i, focal=0) for i in (100, 101)]
    save("paired", {"pairs": 2, "seeds": items})
    for item in items:
        for side in ("ppo", "mahjax"):
            save(f"{item['seed']}-{side}", {"match": item})
    model = SimpleNamespace(decision_tokens=True, central=object())
    monkeypatch.setattr(
        mahjong_mixed, "load", lambda p: SimpleNamespace(to=lambda device: model)
    )
    calls = []

    def replay(game, name, side, *argv):
        calls.append((game["match"]["seed"], side))
        if len(calls) == 4:
            raise RuntimeError("interrupted")
        return {"example": np.array([1])}

    monkeypatch.setattr(audit, "replay", replay)
    with pytest.raises(RuntimeError, match="interrupted"):
        audit.record(args)
    audit.record(args)
    assert len(calls) == 5 and calls[-2:] == [(101, "mahjax")] * 2
    args.oracle = False
    with pytest.raises(ValueError, match="입력 불일치"):
        audit.record(args)
