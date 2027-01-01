"""The final-placement audit uses the actual WU action and final seat rank."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_grp as grp
from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_placement as forecast
from experiments import mahjong_wu_rank_audit as rank
from experiments import mahjong_wu_review as review
from vlm_rl.envs.mahjong import placement


def test_score_probabilities_and_resample_seed_pairs():
    p = np.array([[0.2, 0.1, 0.1, 0.6], [0.4, 0.3, 0.2, 0.1]])
    m = forecast.metrics(p, np.array([3, 1]))
    assert m["top1"] == 0.5
    assert m["nll"] == pytest.approx(-np.log(0.6 * 0.3) / 2)
    assert m["brier4"] == pytest.approx((0.4**2 + 0.1**2) / 2)
    assert m["auc4"] == 1
    assert forecast.metrics(p, np.array([3, 3]))["auc4"] is None
    assert forecast.paired_interval([1, 1], [-1.0, 1.0]) is None
    assert forecast.paired_interval([1, 1, 2, 2], [-1.0, 1.0, 0.0, 0.0]) == [0.0, 0.0]


def test_masked_copies_use_first_equivalent_preserving_red_drawn_and_declaration():
    view = SimpleNamespace(
        drawn=True,
        hand=[16, 17, 18, 19],
        choices=[
            SimpleNamespace(kind=k, tiles=[i])
            for k in ("discard", "riichi")
            for i in range(16, 20)
        ],
    )
    assert [forecast.representative(view, i) for i in range(8)] == [
        0,
        1,
        1,
        3,
        4,
        5,
        5,
        7,
    ]


@pytest.mark.parametrize(
    "dual,all_seats,joint",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_rank_report_from_archive_matches_actual_move_excludes_exact_and_repeats(
    dual, all_seats, joint, tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "arena-progress" / "0176" / "mahjax"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps({"checkpoint": "hash", "opponent": "mahjax"})
    )
    (folder / "comparison.json").write_text(
        json.dumps({"A": {"sha256": "hash"}, "pairs": 1})
    )
    (folder / "paired.json").write_text(
        json.dumps({"pairs": 1, "seeds": [{"seed": 123, "focal": 0}]})
    )
    scores = [26000, 25000, 27000, 22000]
    for side, seat in (("ppo", 0), ("mahjax", 1)):
        stem = f"123-{side}"
        game = folder / (stem + ".json")
        match = {
            "seed": 123,
            "focal": 0,
            "ranks": [4, 2, 1, 3],
            "rounds": [
                {"round": 5, "honba": 0, "scores": scores},
                {"round": 6, "honba": 0, "scores": scores},
                {"round": 6, "honba": 1, "scores": scores},
            ],
        }
        choices = [["discard", 12], ["riichi", 12]]
        win = [["pass"], ["ron", 4]]
        moves = [
            {
                "seat": seat,
                "index": 1,
                "deal": 1,
                "forced": False,
                "action": choices[1],
            },
            {
                "seat": seat,
                "index": 0,
                "deal": 2,
                "forced": False,
                "action": choices[0],
            },
            {"seat": seat, "index": 1, "deal": 2, "forced": False, "action": win[1]},
            {"seat": seat, "index": 0, "deal": 2, "forced": True, "action": choices[0]},
            {
                "seat": 1 - seat,
                "index": 0,
                "deal": 2,
                "forced": False,
                "action": choices[0],
            },
        ]
        game.write_text(json.dumps({"match": match, "moves": moves}))
        meta = {
            "version": audit.VERSION,
            "model": "hash",
            "game_sha256": review.digest(game),
            "opponent": "mahjax",
            "side": side,
            "bot": "mahjax",
            "seed": 123,
            "focal": 0,
            "oracle": False,
        }
        positions = [
            {"wu": True, "move": i, "choices": cs}
            for i, cs in enumerate([choices, choices, win])
        ]
        positions.append({"wu": False, "move": 4, "choices": choices})
        features = np.zeros((4, 2, placement.FEATURES + (4 if dual else 0)))
        if dual:
            features[..., -4:] = [0.1, 0.1, 0.5, 0.3]
        features[:, 0, 9:13] = [0.1, 0.7, 0.1, 0.1]
        features[:, 1, 9:13] = [0.1, 0.1, 0.1, 0.7]
        features[2, 1, placement.EXACT] = 1
        extra = {}
        if all_seats:
            logits = np.zeros((4, 2, 3, 2, 4))
            for j in range(3):
                other = (seat + 1 + j) % 4
                logits[..., j, 0, match["ranks"][other] - 1] = 5
                logits[..., j, 1, placement.index(scores, other)] = 5
            extra["forecast.rival_rank_logits"] = logits
        if joint:
            order = match["ranks"][seat:] + match["ranks"][:seat]
            votes = np.zeros((4, 2, 2, 24))
            votes[0, 1, 0, placement.ORDERS.index(tuple(order))] = 8
            extra["forecast.rank_order_logits"] = votes
        audit.pack(
            tmp_path / "audit-0176" / "mahjax" / (stem + ".npz"),
            meta=audit.encoded(meta),
            positions=audit.encoded(positions),
            greedy=np.array([1, 0, 1, 1]),
            **{"forecast.placement_features": features},
            **extra,
        )
    monkeypatch.setattr(
        rank, "evaluator", lambda *_: (grp.GlobalReward().eval(), "grp-test.pt")
    )
    report = tmp_path / "check.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank-audit",
            "--out",
            str(tmp_path),
            "--forecast",
            "--step",
            "176",
            "--opponents",
            "mahjax",
            "--grp",
            "--report",
            str(report),
        ],
    )
    rank.main()
    info = json.loads(report.read_text())["forecast"]["mahjax"]
    assert info["matched"] == 4 and info["cached_games"] == 2
    assert info["reward"]["n"] == 8  # 2 nonterminal hands × (1 + 3 WU seats)
    assert info["reward"]["mse_gain_ci"] is None
    bounds = info["boundaries"]
    assert ("orders" in bounds) == joint
    if joint:
        assert bounds["orders"]["n"] == 2
        assert bounds["orders"]["action"] == pytest.approx(np.log1p(23 * np.exp(-8)))
        assert bounds["orders"]["action_minus_before_ci"] is None
    assert [bounds[k]["n"] for k in ("before", "action", "after")] == [2, 2, 2]
    assert bounds["action"]["brier4"] == pytest.approx((0.3**2 + 0.7**2) / 2)
    assert bounds["before"]["after_delta4_ci"] is None
    groups = info["groups"]
    assert groups["전체"]["n"] == 4 and groups["전체"]["top1"] == 0.5
    assert groups["리치 선언"]["predicted"][3] == pytest.approx(0.7)
    assert groups["같은 패 보류"]["predicted"][3] == pytest.approx(0.1)
    assert groups["남3국 3위"]["n"] == 1
    assert groups["남3국 3위"]["actual"][1] == 1
    assert "GRP" in groups["전체"]["baseline"]
    assert groups["전체"]["baseline"]["현재 순위"]["brier4"] == 0.5
    assert ("hand_end" in groups["전체"]) == dual
    assert ("rivals" in info) == all_seats
    if all_seats:
        assert info["rivals"]["hand_end"]["n"] == 12
        assert info["rivals"]["hand_end"]["top1"] == 1
        assert info["rivals"]["final"]["top1"] == 1
    assert bounds["post_rank_top1"] == bounds["current_top1"] == 0
    if dual:
        assert groups["전체"]["hand_end"]["brier4"] == pytest.approx(0.09)
        assert groups["전체"]["hand_end"]["current_brier4"] == 0
        assert groups["전체"]["hand_end"]["current_top1"] == 1
        assert groups["전체"]["hand_end"]["top1"] == 0.5
        from experiments import mahjong_wu_analysis as analysis

        record = {"placement": info, "opponent": "mahjax", "step": 176}
        assert not analysis.needs_boundaries(record)
        analysis.render([record], "rank")
        output = capsys.readouterr().out
        assert "국 시작 유지" in output and "국 후 GRP" in output and "-50.00" in output
        assert ("mahjax@176 상대" in output) == all_seats
        assert ("24조합" in output) == joint
        if all_seats:
            analysis.rank_boundaries([record], True)
            detail = capsys.readouterr().out
            for label in ("하가", "대면", "상가"):
                assert "mahjax@176 " + label in detail
                assert info["relative_seats"][label]["hand_end"]["n"] == 4
        del groups["전체"]["hand_end"]["current_top1"]
        assert analysis.needs_boundaries(record)
    monkeypatch.setattr(sys, "argv", ["rank-audit", "--from-report", str(report)])
    rank.main()
    output = capsys.readouterr().out
    assert "같은 패 보류" in output
    assert "현재 Brier4" in output and "고정 Brier4" in output
    # Before the hard baseline was stored, a fixed starting rank can be
    # reconstructed for South 3 and 4 from each group's actual distribution.
    for row in groups.values():
        del row["baseline"]["현재 순위"]
        row["baseline"]["GRP"].pop("vs_current_ci", None)
    forecast.display({"mahjax": info})
    old = capsys.readouterr().out
    assert "현재 Brier4" in old and "고정 Brier4" in old
    assert "0.0%" in next(
        line for line in old.splitlines() if line.startswith("남3국 3위")
    )
    game.write_text(game.read_text() + " ")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank-audit",
            "--out",
            str(tmp_path),
            "--forecast",
            "--step",
            "176",
            "--opponents",
            "mahjax",
        ],
    )
    with pytest.raises(SystemExit):
        rank.main()
    assert "다른 분석 기록" in capsys.readouterr().err


def test_rank_trials_ignore_unfinished_matches_and_do_not_multiply_roots():
    from experiments import mahjong_counterfactual as cf

    steps = [SimpleNamespace(obs=object()) for _ in range(2)]
    row = cf.Comparison(
        0,
        1,
        123,
        rank_trials=(2, 1),
        additional=(cf.Comparison(0, 2, -400, rank_trials=(4, 7)),),
    )
    keys, bank = cf.placement_bank(steps, {("branch", id(steps[1].obs)): row}, "cpu")
    assert keys.tolist() == [0, 1]
    trials = bank[keys.long()]
    chosen, truth = torch.tensor([0, 0]), torch.tensor([1, 3])
    logits = torch.randn(2, 3, 4, requires_grad=True)
    loss = placement.rank_loss(logits, chosen, truth, trials, final=True)
    costs = -logits.log_softmax(-1)
    expected = (
        costs[0, 0, 1] + 0.5 * costs[1, 0, 3] + 0.25 * (costs[1, 2, 0] + costs[1, 2, 3])
    ) / 2
    torch.testing.assert_close(loss, expected)
    grad = torch.autograd.grad(loss, logits)[0]
    assert not grad[0, 1:].any() and not grad[1, 1].any() and grad[1, 2].any()
    hand = placement.rank_loss(logits, chosen, truth, trials)
    assert torch.autograd.grad(hand, logits)[0][1, 1].any()
    doubled = trials.repeat(1, 2, 1)
    torch.testing.assert_close(
        hand, placement.rank_loss(logits, chosen, truth, doubled)
    )


def test_rank_heads_share_parameters_but_not_softmax_or_actor_gradients():
    from vlm_rl.envs.mahjong import wt_batch

    from .test_grouped_responses import chi_table
    from .test_wu_responses import READY, build_policy, deal

    model = build_policy()
    with wt_batch.feature_backend("cpu"):
        views = [t.observation for t in [deal(READY, [33]), chi_table()]]
        inputs = model._inputs(wt_batch.encode_batch(model, views))
        actions, _, forecast = model(inputs, actor_only=True, forecast_predictions=True)
    valid = inputs[2][..., 0] > 0
    features = forecast.placement_features
    assert features.shape == (*valid.shape, placement.FEATURES + 4)
    assert not features.requires_grad
    assert not features[~valid].any()
    for p, logits in [
        (features[..., 9:13], forecast.rank_logits),
        (features[..., 15:], forecast.hand_rank_logits),
    ]:
        torch.testing.assert_close(p[valid], logits[valid].softmax(-1))
    assert not torch.equal(features[..., 9:13], features[..., 15:])
    (forecast.rank_logits.sum() + forecast.hand_rank_logits.sum()).backward()
    assert model.placement_head.readout.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.opponents.parameters())
    model.zero_grad(set_to_none=True)
    actions[valid].sum().backward()
    assert model.placement_head.readout.weight.grad is None


def test_previous_ftt_keeps_four_columns_and_cannot_change_in_place():
    from .test_wu_ftt import build, cli, mixed, options, ppo, setup

    cfg = setup("--ftt-model")
    del cfg["placement_outcomes"], cfg["pair_melds"]
    saved = options.settings(cli("--ftt-model"), 2, cfg, completed=1)
    model = mixed.policy_from_config(ppo.training_config(build(saved)))
    assert not model.placement_outcomes and not model.pair_melds
    assert model.placement_head.readout.out_features == 4
    with pytest.raises(ValueError, match="new run"):
        options.settings(
            cli("--ftt-model", "--placement-outcomes"), 2, cfg, completed=1
        )


def test_placement_aligns_private_arms_with_each_legal_choice():
    from vlm_rl.envs.mahjong import calculated_hand as calc
    from vlm_rl.envs.mahjong.constants import PAD_HAND
    from vlm_rl.envs.mahjong.response_decoder import CHANGE

    # Hold, declare, push, fold, silent tenpai, pass, call, unrelated decision.
    c = torch.tensor(
        [
            [
                [1, -1, 1],
                [1, 1, 1],
                [1, 0, 2],
                [1, 0, 3],
                [1, 0, 4],
                [2, 0, 0],
                [3, 0, 0],
                [4, 0, 0],
            ]
        ],
        dtype=torch.int32,
    )
    modes = torch.tensor([[3, 0, 1, 2, 3, 0, 0, 0]], dtype=torch.int32)
    ids = torch.tensor([[7, 6, 0, 0]])
    arms = torch.arange(3 * 8).reshape(1, 3, 8, 1).float() + 1

    def zeros(*shape):
        return torch.zeros(1, 8, *shape)

    out = calc.placement_options(
        zeros(calc.INPUTS),
        c,
        zeros(CHANGE + 4),
        zeros(placement.RIICHI_DELTA),
        zeros(),
        torch.ones(1, PAD_HAND, 5),
        zeros(3, 1),
        zeros(3, calc.SETTLEMENT_FIELDS),
        arms,
        modes,
        ids,
    )
    assert out.shape == (1, 8, calc.placement_width(1))
    expected = arms[0, :, [0, 1, 2, 3, 0, 5, 4], 0].T
    torch.testing.assert_close(out[0, :7, -3:], expected)
    assert not out[0, 7, -3:].any()
    # Post-discard hand changes are locked for reach.
    start = calc.INPUTS + 11 + CHANGE + placement.RIICHI_DELTA + 1
    assert out[0, 0, start : start + 5].all()
    assert not out[0, 1, start : start + 5].any()


def test_grp_post_uses_next_board_and_excludes_terminal_hand(capsys):
    from experiments.mahjong_wu_analysis import rank_boundaries

    def judge(boards):
        assert boards.tolist() == [[8, 8, 2, 20000, 25000, 27000, 28000]]
        return SimpleNamespace(ranks=torch.eye(4).flip(0)[None])

    p = np.full((3, 4), 0.25)
    result = forecast.boundaries(
        np.array([3, 4, 4]),
        np.array([0, 1, 0]),
        np.array([3, 2, 3]),
        p,
        p,
        [(8, 8, 2, 20000, 25000, 27000, 28000)] * 2 + [None],
        judge,
    )
    assert result["after"]["n"] == 2
    assert result["after"]["rmse"] == result["after"]["brier4"] == 0
    assert result["before"]["after_delta4_ci"][1] < 0
    rank_boundaries(
        [{"opponent": "epsilon", "step": 1, "placement": {"boundaries": result}}], True
    )
    output = capsys.readouterr().out
    assert "국 후 GRP" in output and "보상 RMSE" in output


def test_reward_accuracy_weights_each_hand_once(capsys):
    from experiments.mahjong_wu_analysis import rank_boundaries

    def judge(boards):
        p = torch.full((len(boards), 4, 4), 0.25)
        p[boards[:, 1] == 1, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        return SimpleNamespace(ranks=p)

    match = {
        "ranks": [4, 1, 2, 3],
        "rounds": [{"round": i, "honba": 0, "scores": [25000] * 4} for i in range(2)],
    }
    rows = [
        r
        for seed in (3, 4)
        for r in forecast.reward_rows(
            {**match, "seed": seed}, [True, False, False, False]
        )
    ]
    reward = forecast.reward_accuracy(rows, judge)
    assert reward == {
        "n": 2,
        "before": 45.0,
        "after": 0.0,
        "mse_gain": 2025.0,
        "mse_gain_ci": [2025.0, 2025.0],
    }
    rank_boundaries(
        [{"opponent": "mahjax", "step": 3, "placement": {"reward": reward}}], False
    )
    assert "MSE 감소" in capsys.readouterr().out


def test_four_seat_rank_trials_preserve_ties_and_terminal_mask():
    scores = [220, 230, 220, 200]
    code = placement.trial_code(scores, 2, 1, False, True)
    assert code & 7 == 1
    assert [(code >> shift) & 3 for shift in (3, 5, 7)] == [3, 2, 0]
    trials = torch.tensor([[[1, code], [2, code | 4], [3, 4], [0, code | 4], [-1, -1]]])
    scores = torch.randn(1, 4, 4, 4, requires_grad=True)
    targets = torch.tensor([[0, 1, 2, 3]])
    for final in (False, True):
        loss = placement.rank_loss(
            scores, torch.tensor([0]), targets, trials, final=final
        )
        for j, place in enumerate((1, 3, 2, 0)):
            costs = -scores[0, :, j].log_softmax(-1)
            expected = [costs[2, place]]
            if not final:
                expected.append(costs[1, place])
            if j == 0:
                expected.append(costs[3, 0])
            torch.testing.assert_close(
                loss[j], (costs[0, j] + torch.stack(expected).mean()) / 2
            )


def test_order_loss_tracks_rivals_masks_unfinished_and_marginalizes_old_trials():
    code = placement.trial_code([220, 230, 220, 200], 2, 1, False, True)
    # An unfinished trial, a terminal trial, a legacy own-only trial, the
    # played action repeated in PRISM, and empty padding.
    trials = torch.tensor([[[1, code], [2, code | 4], [3, 4], [0, code | 4], [-1, -1]]])
    targets = torch.tensor([[0, 1, 2, 3]])
    logits = torch.arange(96, dtype=torch.float).view(1, 4, 24).div(10).requires_grad_()
    scores = torch.zeros(1, 4, 4, 4)
    costs = -logits[0].log_softmax(-1)
    trial_index = placement.ORDERS.index((2, 4, 3, 1))
    for final in (False, True):
        _, loss = placement.rank_loss(
            scores, torch.tensor([0]), targets, trials, final=final, joint=logits
        )
        alternatives = [costs[2, trial_index], -torch.logsumexp(-costs[3, :6], 0)]
        if not final:
            alternatives.append(costs[1, trial_index])
        expected = (costs[0, 0] + torch.stack(alternatives).mean()) / 2
        torch.testing.assert_close(loss, expected)
        (grad,) = torch.autograd.grad(loss, logits)
        assert grad.isfinite().all()
        assert bool(grad[0, 1].any()) == (not final)
    # Swapping two rivals leaves the acting seat first, but changes the label.
    _, swapped = placement.rank_loss(
        scores, torch.tensor([0]), torch.tensor([[0, 2, 1, 3]]), joint=logits
    )
    torch.testing.assert_close(swapped, costs[0, placement.ORDERS.index((1, 3, 2, 4))])
    assert swapped != costs[0, 0]
    _, missing = placement.rank_loss(
        scores, torch.tensor([0]), torch.full_like(targets, -1), joint=logits
    )
    assert missing == 0
    assert not torch.autograd.grad(missing, logits)[0].any()


def test_actor_order_loss_matches_grp_for_every_order_and_acting_seat():
    labels = torch.tensor(placement.ORDERS) - 1
    orders = grp.GlobalReward("global").orders
    scores = torch.randn(24, 4, 4, requires_grad=True)
    absolute = torch.einsum("bsr,ksr->bk", scores, orders)
    ce = torch.nn.functional.cross_entropy(absolute, torch.arange(24))
    gradient = torch.autograd.grad(ce, scores)[0]
    marginals = torch.einsum("bk,ksr->bsr", absolute.softmax(-1), orders)
    for seat in range(4):
        relative = placement.order_logits(scores.roll(-seat, 1), orders)
        loss = placement._order_nll(relative[:, None], labels.roll(-seat, 1)[:, None])
        torch.testing.assert_close(loss, ce)
        torch.testing.assert_close(torch.autograd.grad(loss, scores)[0], gradient)
        ranks = placement.rank_marginals(relative, orders)
        torch.testing.assert_close(ranks.roll(seat, 1), marginals)
