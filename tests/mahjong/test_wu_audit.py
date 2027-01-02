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
    assert public["p.flush"].shape == (2, 4, 5)
    assert public["p.flush"][1, 0, 2:].tolist() == [1, 0, 0]
    np.testing.assert_allclose(
        public["p.yaku"][..., 6:8].sum(-1), public["p.flush"][:, 1:, 0], atol=1e-6
    )
    for key in ("actor", "opponents", "p.call", "p.yaku", "p.flush", "greedy"):
        np.testing.assert_allclose(public[key], both[key], atol=1e-5)
    assert not np.isfinite(public["actor"][0, len(views[0].choices) :]).any()


def test_matchup_archive_pads_calls_after_fixed_arms_for_each_rival():
    from .test_wu_responses import build_policy

    model = build_policy()
    t = chi_table()
    offer = t.observation
    t.play(1)
    discard = t.observation
    archive = audit.predict(model, [discard, offer], 1)
    logits = archive["wait.matchup_logits"]
    calls = archive["wait.call_ids"]
    assert calls.shape[1] > 0 and not calls[0].any()
    assert logits.shape[:3] == (2, 3, 4 + calls.shape[1])
    assert not logits[0, :, 4:].any()
    for i, view in enumerate((discard, offer)):
        raw = audit.predict(model, [view], 1)["wait.matchup_logits"]
        np.testing.assert_allclose(logits[i, :, : raw.shape[2]], raw[0])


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
        ppo.training_config(
            build(
                options.settings(cli("--critic-mode", "vrpo", "--no-flush-profiles"), 2)
            )
        )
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

    from experiments import mahjong_mixed
    from experiments import mahjong_wu_review as review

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
    items = [{"seed": i, "focal": 0} for i in (100, 101)]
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
    # Resuming with a different device count never imports a checkpoint
    # or allocates GPUs for a completed archive.
    args.workers = 8
    args.device = "cuda"
    args.model.unlink()
    audit.record(args)
    assert len(calls) == 5
    args.oracle = False
    with pytest.raises(ValueError, match="입력 불일치"):
        audit.record(args)


def test_record_cuda_parallel_args(monkeypatch):
    import sys

    argv = ["audit", "record", "--arena", "games", "--out", "archive"]
    monkeypatch.setattr(sys, "argv", argv + ["--gpus", "8"])
    args = audit.parse_args()
    assert (args.device, args.workers) == ("cuda", 8)
    for flags in (
        ["--gpus", "0"],
        ["--device", "cpu", "--gpus", "2"],
        ["--workers", "-1"],
    ):
        monkeypatch.setattr(sys, "argv", argv + flags)
        with pytest.raises(SystemExit):
            audit.parse_args()


def test_declared_vs_optional_dama_distinguishes_other_discards():
    moves = [
        {"action": [action, 32]}
        for action in ("riichi", "riichi", "discard", "discard")
    ]
    positions = [
        {"choices": [["riichi", t], ["discard", 32]]} for t in (32, 32, 32, 16)
    ]
    groups = report.declaration_groups(
        positions, moves, np.array([False, True, False, True])
    )
    assert np.flatnonzero(groups["declare"]).tolist() == [0, 1]
    assert np.flatnonzero(groups["first_riichi"]).tolist() == [0]
    assert np.flatnonzero(groups["chase"]).tolist() == [1]
    assert np.flatnonzero(groups["dama_choice"]).tolist() == [2]


@pytest.mark.parametrize("width", [2, 3])
def test_archived_honor_profiles_have_conditional_denominators(width):
    from collections import Counter, defaultdict

    truth = np.zeros((1, 3, 11), int)
    truth[0, :, 0] = 1
    truth[0, :, 8] = [1 << 5, 1 << 6, 1 << 7]
    z = {
        "reached": np.zeros((1, 3), bool),
        "open_hand": np.zeros((1, 3), bool),
        "owners": np.array([True, False, False, False]),
        "labels": np.zeros((1, 3, 205)),
        "opponents": np.zeros((1, 3, 139)),
        "safe": np.zeros((1, 3, 34)),
        "actual.outcomes": truth,
        "p.yaku": np.zeros((1, 3, 8)),
        "p.meld.seats": np.full((1, 4, 7), 0.25),
        "forecast.players.meld.honors": np.zeros((1, 4, 2, width)),
    }
    # A publicly forced big form is not a test of either learned probability.
    z["forecast.players.meld.honors"][0, 2, 0] = (
        [1e4, 1e4] if width == 2 else [-1e4, -1e4, 0]
    )
    x = {"ids": np.array([0]), "seats": np.array([[1, 2, 3]])}
    out = {"yaku": defaultdict(Counter)}
    report.evaluate(z, x, np.array([True]), {"yaku"}, "rival", out)
    c = out["yaku"]
    assert c["삼원 계열"]["n"] == 2 and c["삼원 계열"]["actual"] == 1
    assert c["삼원 중 대삼원"]["n"] == 1 and c["삼원 중 대삼원"]["actual"] == 0
    assert c["사희 계열"]["n"] == 3 and c["사희 중 대사희"]["n"] == 1
    assert c["사희 중 대사희"]["predicted"] == 0.5

    truth[0, :, 8] = [1 << 14, -32768, -16384 | (1 << 5)]
    z["actual.bonus"] = np.array([[33, 0, 2]])
    z["p.hidden_dora"] = np.array([[1.5, 0.25, 2.0]])
    z["p.count_dora"] = np.array([[1.0, 0.0, 2.0]])
    z["p.hidden_red"] = np.full((1, 3, 3), 0.1)
    z["wait.dora"] = np.zeros((1, 4, 24))
    z["wait.dora"][..., 22] = -1e4
    z["p.win_bonus"] = np.ones((1, 3, 2))
    z["actual.win_bonus"] = np.array([[[2, 1], [0, 0], [1, 0]]])
    z["actual.concealed"] = np.array([[1, 2, 3]])
    z["p.concealed"] = np.full((1, 4, 4), 0.125)
    z["forecast.players.meld.concealed"] = np.zeros((1, 4, 3))
    z["forecast.players.meld.concealed"][0, 1, 1:] = -1e4
    z["p.outside"] = np.full((1, 4, 4), 0.125)
    z["forecast.players.meld.outside"] = np.zeros((1, 4, 4))
    z["p.yakuman"] = np.zeros((1, 3))
    z["actual.yakuman"] = np.array([[0, 0, 1]])
    z["forecast.players.scores.contribution"] = np.zeros((1, 3, 14))
    z["actual.pinfu"] = np.array([[1, 0, 0]])
    out = {"yaku": defaultdict(Counter)}
    report.evaluate(z, x, np.array([True]), {"yaku"}, "rival", out)
    c = out["yaku"]
    assert c["숨은 도라 직접"]["actual"] == 3 and c["숨은 도라 34패"]["square"] == 0
    assert c["숨은 도라 직접"]["absolute"] == 0.75
    assert c["적5만 보유"]["actual"] == 1 and c["적5통 보유"]["n"] == 0
    assert c["화료 도라"]["actual"] == 3 and c["화료 적도라"]["actual"] == 1
    assert c["찬타 계열"]["actual"] == 3
    assert c["산안커"]["n"] == 3 and c["산안커"]["actual"] == 1
    assert c["이페코 계열"]["n"] == c["이페코 계열"]["actual"] == 2
    for key in ("이페코", "량페코", "계열 중 량페코"):
        assert c[key]["n"] == 2 and c[key]["actual"] == 1
    assert c["계열 중 량페코"]["predicted"] == 1
    for key in ("찬타", "준짱", "혼·청노두", "삼원 계열", "역만·카조에", "핑후"):
        assert c[key]["actual"] == 1


def test_same_shanten_exits_separate_ranking_errors_and_attack_cost():
    # A safer exit exists but the predicted minimum is also dangerous,
    # tied risk, inverted risk, slower exit only, faster exit only.
    risk = np.array(
        [
            [0.3, 0.2, 0.1],
            [0.3, 0.3, 0.4],
            [0.3, 0.5, 0.4],
            [0.3, 0.1, 0.2],
            [0.3, 0.1, 0.2],
        ]
    )
    legal = np.tile([True, False, True], (5, 1))
    allowed = np.ones_like(legal)
    shape = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 2, 1], [1, 0, 1]])
    score = report.contrasts(
        risk,
        legal,
        allowed,
        shape,
        np.zeros(5, int),
        np.ones(5, bool),
        legal * 8000,
        risk * 8000,
    )
    assert np.flatnonzero(score["same_exit"]).tolist() == [0, 1, 2]
    assert np.flatnonzero(score["same_safer_exists"]).tolist() == [0]
    assert np.flatnonzero(score["same_best_exit_tied"]).tolist() == [1]
    assert not score["same_avoided"].any()
    assert np.flatnonzero(score["only_slower_exit"]).tolist() == [3]


def test_fold_proxy_requires_riichi_and_observed_shanten_loss():
    groups = report.fold_groups(
        np.array([False, True, True, True]),
        np.array([False, True, False, False]),
        np.array([2, 1, 2, 2]),
        np.array([1, 0, 2, 1]),
    )
    assert np.flatnonzero(groups["fold"]).tolist() == [1, 3]
    assert np.flatnonzero(groups["no_safe_fold"]).tolist() == [3]
