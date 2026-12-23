from collections import Counter
from dataclasses import replace

import pytest
import torch

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_dual import SampledHandPolicy
from experiments.dalmuti_goal_eval import load_league
from experiments.dalmuti_league import (
    League,
    LeagueEnv,
    max_card_counts,
    opponent_probs,
)
from experiments.dalmuti_max_cards import measure, observe
from experiments.dalmuti_reply_probe import inspect_replies
from experiments.dalmuti_submission import reply_candidates
from vlm_rl.envs.dalmuti import DECLARE, DECLINE, PASS, Action, plays


@pytest.fixture
def model():
    torch.manual_seed(1)
    return SampledHandPolicy(width=16, layers=1, decoder_layers=1).eval()


def state(hand, table=()):
    obs = next(openings(1, 33))
    return replace(
        obs,
        hand=hand,
        table=table,
        last_player=obs.order[-1] if table else None,
        choices=plays(hand, table),
    )


def test_exact_size_strict_rank_and_no_invalid_fallback():
    o = state((10,) * 4 + (11,) * 5 + (12,) * 6 + (13,), (12,) * 5)
    assert set(o.choices) == {
        PASS,
        Action("play", (10,) * 4 + (13,)),
        Action("play", (11,) * 5),
        Action("play", (11,) * 4 + (13,)),
    }
    assert Action("play", (12,) * 6) in reply_candidates(o).choices
    assert Action("play", (11,) * 4) in reply_candidates(o).choices
    assert state((12,) * 6, (12,) * 5).choices == (PASS,)


def test_max_cards_keeps_jokers_ties_setup_and_other_players(model):
    lead = state((9, 9, 12, 12, 13))
    reply = state(lead.hand, (11,) * 2)
    tax = replace(lead, choices=(Action("tax", (9,)), Action("tax", (12,))))
    revolution = replace(lead, choices=(DECLINE, DECLARE))
    states = [lead, reply, tax, revolution, lead]
    counts = [max_card_counts(o) for o in states[:-1]] + [()]
    probs = opponent_probs(model, states, None, counts)
    unmasked = opponent_probs(model, states, None, [()] * len(states))
    assert probs[2:] == unmasked[2:]
    for i in (0, 1):
        sizes = counts[i]
        indices = [j for j, n in enumerate(sizes) if n == max(sizes)]
        assert len(indices) == 2
        total = sum(unmasked[i][j] for j in indices)
        for j, p in enumerate(probs[i]):
            assert p == pytest.approx(unmasked[i][j] / total if j in indices else 0)
    assert probs[1][0] == 0 and unmasked[1][0] > 0


def test_mixed_opponent_restore_and_paired_schedule(model, tmp_path):
    pool = League(2, max_cards_opponent=True)
    pool.publish(0, model)
    pool.publish(1, model)
    plain = League(2)
    plain.load_models(pool.state(10)["models"], model)
    env = LeagueEnv(pool, players=5, seat=2)
    obs = env.reset(10)
    snap = env.snapshot()
    seat = env.max_cards_seat
    assert seat != 2 and env.lineup == plain.lineup(10, 5, 2)
    expected = env.step(0)
    env.reset(22)
    assert env.restore(snap) == obs and env.max_cards_seat == seat
    assert env.step(0) == expected
    with pytest.raises(ValueError, match="opponent rule"):
        LeagueEnv(plain, players=5, seat=2).restore(snap)
    path = tmp_path / "mixed.pt"
    torch.save(
        {
            "league": pool.state(10),
            "attention": model.config,
            "model": model.state_dict(),
        },
        path,
    )
    restored = load_league(path)
    assert restored.max_cards_seat(10, 5, 2) == seat
    assert {pool.max_cards_seat(i, 5, 2) for i in range(100)} == {0, 1, 3, 4}
    deals = [(300 + j, 4 + j, j) for j in range(3)]
    assert measure(model, restored, deals) == measure(model, pool, deals)


def test_facing_six_and_having_a_reply_are_different():
    data = Counter()
    forced = state((12,) * 6, (12,) * 6)
    optional = state((9,) * 6, (12,) * 6)
    observe(data, forced, PASS)
    assert data["faced_6"] == 1 and data["can_reply_6"] == 0
    observe(data, optional, PASS)
    assert data["faced_6"] == 2 and data["can_reply_6"] == 1 and not data["replied_6"]
    lead = state((8,) + (12,) * 6)
    observe(data, lead, lead.choices[0])
    assert data["six_twelves"] == 1 and data["played_six_twelves"] == 0


def test_reply_loss_is_unmasked_nonpass_mass_and_only_uses_recorded_slots(model):
    obs = [state((9, 9, 12, 12, 13), (11, 11)), state((5, 6, 8, 8), (7,))]
    full = [reply_candidates(o) for o in obs]
    x = model._inputs(full)
    for a, b in zip(
        model.state_tokens(model._inputs(obs)), model.state_tokens(x), strict=True
    ):
        torch.testing.assert_close(a, b)
    actor = model._conditional(model._routes(x), [1, 2])
    logits = model.action_scores(actor, x)
    mass = [
        sum(p[j] for j, a in enumerate(row.choices) if a in o.choices)
        for p, row, o in zip(logits.softmax(1), full, obs, strict=True)
    ]
    expected = -torch.stack(mass).log().sum() / 4
    leads = [state((9, 9)), state((12,), (12,))]
    assert model.reply_legality_loss(leads, [2, 3]) == 0
    with model.exploration(0.5):
        actual = model.reply_legality_loss(obs + leads, [1, 2, 2, 3])
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.decoder.normal.weight.grad.norm() > 0
    assert model.critic.weight.grad is None and model.towers.gate.teacher.grad is None
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    audit = inspect_replies(model, obs)
    assert audit["legal"]["n"] == 2 and audit["rank_given_size"]["n"] == 2


def test_reply_loss_ppo_step_never_samples_an_invalid_action(model):
    pool = League(max_cards_opponent=True)
    pool.publish(0, model)
    with model.exploration(0.05):
        paths = collect(model, 101, 3, skip_passes=True, league=pool)
        steps = [s for r in paths for s in r.steps]
        old = [s.log_prob for s in steps]
        assert all(0 <= s.action < len(s.obs.choices) for s in steps)
        norm = update_policy(
            model,
            torch.optim.Adam(model.parameters()),
            paths,
            2,
            reply_legality_coef=0.05,
        )
        assert norm > 0 and old == [s.log_prob for s in steps]
