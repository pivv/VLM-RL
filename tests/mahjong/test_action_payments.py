"""WO. Real settlement labels, separate advice and legal liability exercises."""

import pytest
import torch

from experiments import mahjong_ppo
from experiments.mahjong_curriculum import pao_table
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import action_payments as ap
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import score_forecast as sf
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wo():
    return policy("WO")


def test_rival_exposures_require_the_right_discard_and_never_stack():
    c = torch.tensor([[[1, 0, 1], [1, 1, 1], [2, 0, 0], [1, 0, 2]]])
    estimates = torch.zeros(1, 14, 24)
    estimates[0, 0, 12] = 0.125
    estimates[0, 0, 15:18] = torch.tensor([0.4, 0.2, 0.05])
    price = torch.zeros(1, 14, 3, 2)
    price[0, 0, 0] = torch.tensor([4.0, 2.0])
    risk = ap.exposures(c, estimates, price, torch.tensor([[0.5, 0.2, 0.1]]))
    torch.testing.assert_close(risk[0, 0, 0], torch.tensor([0.125, 0.5, 0.25]))
    assert risk[0, 0].equal(risk[0, 1]) and not risk[0, 2:].any()
    p = ap.Payments(torch.zeros(1, 4, 3), torch.zeros(1, 4, 3, len(ap.AMOUNTS)), risk)
    assert p.features(torch.zeros(1, 4))[0, 0, 6] == pytest.approx(
        p.expected()[0, 0].sum().item() / 8000
    )


def test_post_call_fu_counts_only_the_new_set_or_upgrade():
    c = torch.tensor([[[i] for i in range(1, 8)]])
    fixed, opened = sf.after_action(
        (torch.tensor([[4]]), torch.tensor([[False]])), c, torch.tensor([[32] * 7])
    )
    assert fixed.tolist() == [[4, 4, 4, 8, 20, 36, 16]]
    assert opened.tolist() == [[False, False, True, True, True, False, True]]


def test_relative_payments_follow_the_ledger_including_multiple_winners_and_liability():
    labels = hf.RoundLabels(turn_forecasts=True)
    labels.timeline.record(17, 2, True)
    labels.pending.append((17, 2, 22, 4, (), (False,) * 4))
    pay = dict(han=1, fu=30, yakuman=False, yaku=[(1, 1)], hand_points=1000, kind="ron")
    data = {}
    labels.settle(
        [
            dict(pay, seat=1, payments=[0, 0, 1000, 0]),
            dict(pay, seat=3, payments=[0, 0, 1300, 0]),
        ],
        21,
        data,
    )
    assert data["forecast", 17].payments == (1300, 0, 1000)
    assert not data["forecast", 17].own_score
    assert ap.target({0: {"payments": [0, 16000, 16000, 0]}}, 2, (3, 0, 1)) == (
        0,
        16000,
        0,
    )
    assert ap.target({0: {}}, 2, (3, 0, 1)) == (0, -1, 0)


def test_actor_and_critic_read_the_same_detached_payment_and_win_forecasts(wo):
    wo.zero_grad(set_to_none=True)
    t = deal(READY, [33])
    obs = wo.encode(t.observation)
    x = wo._inputs([obs, obs])
    a = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] == t.observation.hand[-1]
    )
    feeds = []
    hooks = [
        h.settlement.register_forward_pre_hook(lambda m, x: feeds.append(x[0]))
        for h in (wo.actor_decoder.forecast, wo.critic_forecast.early)
    ]
    try:
        logits, value, p = wo(x, forecast_predictions=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(feeds) == 2 and not feeds[0].requires_grad
    torch.testing.assert_close(*feeds)
    scores, bills = p.details.scores, p.details.payments
    assert scores.points.shape == (*p.active.shape, len(sf.POINTS))
    assert p.active[:, a].all()
    assert torch.allclose(p.features[:, a, hf.POINTS], scores.expected_points()[:, a])
    (logits[:, a].sum() + value.sum()).backward(retain_graph=True)
    assert all(t.grad is None for t in wo.hand_observer.parameters())
    for h in (wo.actor_decoder.forecast, wo.critic_forecast.early):
        assert h.settlement.weight.grad.abs().sum() > 0
    for z in (scores.points, bills.amount, bills.pay):
        z.retain_grad()
    y = (0,) * len(hf.GOALS)
    winner = hf.Target(
        (1, 3, 2, 3900, *y),
        0,
        0,
        (0,) * 34,
        (0,) * 3,
        (0,) * 3,
        opponent_results=((0, *y),) * 3,
        own_score=(3, 2, 3900, *([0] * len(sf.LIMITS))),
        payments=(0, 0, 0),
        released=(0, 0, 0),
    )
    other = winner._replace(
        result=(0, 0, 0, 0, *y), own_score=(), payments=(0, 16000, 0)
    )
    terms = hf.losses(p, [a, a], [winner, other])
    assert "forecast_points" not in terms
    assert terms["forecast_own_fu"] > 0 and terms["forecast_payment_amount"] > 0
    sum(terms.values()).backward()
    assert scores.points.grad.abs().sum(-1).nonzero().tolist() == [[0, a]]
    assert bills.amount.grad.abs().sum(-1).nonzero().tolist() == [[1, a, 1]]
    assert bills.pay.grad.nonzero().size(0) == 6
    with torch.no_grad():
        second = wo.encode(t.observation)
        before = hf.selected(p, [obs, second], torch.tensor([a, a]))
    summary = hf.metrics(
        before, {("forecast", id(obs)): winner, ("forecast", id(second)): other}
    )
    assert summary["forecast_payment_observed"] == 8000


@pytest.mark.parametrize("winds", [True, False])
@pytest.mark.parametrize("rule", ["tenhou", "majsoul"])
def test_liability_drills_have_real_calls_and_matched_controls(wo, winds, rule):
    seen_kan = False
    for seed in range(16):
        for control in (False, True):
            t, name, (a, b) = pao_table(
                seed, 169, seed % 2 == 0, winds=winds, control=control, rules=rule
            )
            assert sorted(t._state.game.mahjong_tiles) == list(range(136))
            if seed == 0:
                obs = wo.encode(t.observation)
                assert obs.choices[a, 0] == obs.choices[b, 0] == 1
                f = wo(wo._inputs([obs]), observer_only=True)[-1]
                assert bool(f.details.payments.exposure[0, a, 2, 1]) == (not control)
                assert not f.details.payments.exposure[0, b, :, 1:].any()
            t.play(a)
            while t.turn != 3 and t.choices[0].kind == "pass":
                t.play(0)
            # The engine offers pon and kan in separate response windows.
            if len(t.choices) == 4:
                t.play(0)
            kind = (
                "daiminkan" if any(c.kind == "daiminkan" for c in t.choices) else "pon"
            )
            seen_kan |= kind == "daiminkan"
            t.play(next(i for i, c in enumerate(t.choices) if c.kind == kind))
            assert t.board.players[3].pao_who == (-1 if control else 0)
            base = 160 if winds and rule == "majsoul" else 80
            if not control:
                for source, cost in ((3, 4 * base), (1, 2 * base), (0, 4 * base)):
                    yaku = 49 if winds else 39
                    assert (
                        t.board.win_payments(
                            3, source, base, [yaku], [13 * (base // 80)], first=True
                        )[0]
                        == -cost
                    )
    assert seen_kan


def test_exercises_only_produce_branch_labels(wo):
    labels = {}

    def first(model, obs, draws, forecast, *, actor_only=False):
        assert not forecast
        return [(0,) if actor_only else (0, 0.0, 0.0, None) for _ in obs]

    p = View(wo)
    assert p.action_payments
    _, stats = mahjong_ppo.play(
        p,
        [128],
        game_type=169,
        start="defense",
        single_round=True,
        focus_only=True,
        round_rewards=True,
        drill_block=128,
        branches_per_match=1,
        branch_repeats=1,
        paired_walls=True,
        supervision=labels,
        predict=first,
    )
    assert stats["scenario.pao_dragons.offers"] == stats["practice_reserved"] == 1
    assert len(labels) == 1 and next(iter(labels))[0] == "branch"


def test_every_scheduled_liability_pair_can_be_played():
    from collections import Counter
    from experiments.mahjong_observer_data import wk_config
    from experiments.mahjong_curriculum import WH_SCHEDULE

    cfg = wk_config("WO")
    seen = Counter()
    for i, start in enumerate(WH_SCHEDULE):
        if start != "defense":
            continue
        for offset in range(0, cfg["drill_batch"], 8):
            seed = (
                cfg["seed"]
                + i * max(cfg["batch"], cfg["drill_batch"] + cfg["yaku_extra"])
                + offset
            )
            t, name, (a, b) = pao_table(
                seed, 169, winds=offset >= 16, control=bool(offset % 16)
            )
            assert t.choices[a].tiles != t.choices[b].tiles
            t.play(a)
            while t.turn != 3 and t.choices[0].kind == "pass":
                t.play(0)
            assert t.turn == 3 and any(c.kind == "pon" for c in t.choices)
            seen[name] += 1
    assert len(seen) == 4 and set(seen.values()) == {10}


def test_followup_uses_selected_rivals_not_the_members_of_the_meld():
    choices = torch.tensor([[[2, 0, 0], [3, 0, 1], [4, 0, 2], [5, 0, 2], [1, 0, 2]]])
    estimates = torch.zeros(1, 14, 24)
    estimates[0, 1, 6:9] = torch.tensor([0.1, 0.2, 0.3])
    estimates[0, 1, 12:15] = torch.tensor([0.25, 0.0, 1.0])
    estimates[0, 1, 16] = 0.5
    price = torch.zeros(1, 14, 3, 2)
    price[0, 1, 0] = torch.tensor([4.0, 2.0])
    inputs = torch.zeros(1, 5, 13)
    inputs[0, 1, 1:] = torch.arange(12) / 12
    preview = ap.discard_risks(
        choices, estimates, price, torch.tensor([[0.5, 0.8, 0.1]]), inputs
    )
    assert not preview[0, [0, 2, 3]].any()
    torch.testing.assert_close(preview[0, 1], inputs[0, 1, 1:].view(3, 4))
    torch.testing.assert_close(preview[0, 4, 0], torch.tensor([0.1, 0.25, 1.0, 0.5]))
