from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_ppo import play, update
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.env import Choice, MahjongEnv, decision_view
from vlm_rl.envs.mahjong.policy import RESPONSES, MahjongPolicy, encode

from .test_riichi_kan import after_riichi, deal


@pytest.fixture
def policy():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            yield MahjongPolicy(width=16, layers=1)
    finally:
        torch.set_num_threads(threads)


def test_public_history_and_snapshot_only():
    t = Table((), 0)
    t.play(8)
    assert t.observation.history[0].kind == "discard"
    previous = t.observation.history
    t.play(0)
    assert t.observation.history == previous
    t.play(1)
    obs = t.observation
    assert obs.history[-1].kind == "daiminkan"
    assert len(obs.history) == 2
    # The called tile is visible once, despite appearing in two events.
    assert encode(obs).state[54 + 15] == 1.0
    blind = deepcopy(t.board)
    blind.blind_board(t.turn)
    assert decision_view(blind, t.turn, t._state.offer, obs.history)[0] == obs
    t.deal()
    assert not t.observation.history

    env = MahjongEnv()
    env.reset(0)
    current = env.step(0).observation
    assert current.history
    snapshot = env.snapshot()
    env.step(0)
    assert env.restore(snapshot) == current


def test_no_copy_index_bias_and_conditional_riichi(policy):
    obs = Table((), 0).observation
    hand = (16, 17, 18, 19)
    obs = replace(
        obs, hand=hand, choices=tuple(Choice("discard", (x,)) for x in hand), drawn=True
    )
    extra = replace(
        obs, choices=obs.choices + (Choice("riichi", (17,)), Choice("riichi", (18,)))
    )
    logits, v = policy(policy._inputs([obs, extra]))
    # Red five, normal five (one representative) and drawn five are distinct.
    assert torch.isfinite(logits[1]).tolist() == [True, True, False, True, True, False]
    assert torch.isneginf(logits[0, 4:]).all()
    p = logits.softmax(-1)
    torch.testing.assert_close(p[1, 1] + p[1, 4], p[0, 1])
    torch.testing.assert_close(v[0], v[1])
    (-p[1, 4].log()).backward()
    assert policy.discard.weight.grad.abs().sum(1).gt(0).all()


def test_hand_permutation_equivariant_and_no_wall_or_opponent_leak(policy):
    t = Table((), 0)
    obs = t.observation
    shuffled = replace(obs, hand=tuple(reversed(obs.hand[:-1])) + obs.hand[-1:])
    t.board.players[1].hand.reverse()
    t._state.game.mahjong_tiles[t._state.game.tile_index :] = 0
    visible = decision_view(t.board, 0, t._state.offer)[0]
    assert visible == obs
    logits, v = policy(policy._inputs([obs, shuffled]))
    torch.testing.assert_close(logits[0], logits[1])
    torch.testing.assert_close(v[0], v[1])
    assert not np.array_equal(encode(obs).tokens, encode(shuffled).tokens)


def test_real_nine_terminals_choice_and_forced_tsumogiri(policy):
    t = deal([0, 8, 9, 17, 18, 26, 27, 28, 29, 4, 5, 6, 7], [12])
    assert [c.kind for c in t.choices] == ["pass", "yao9"]
    forced = after_riichi(31)
    logits, _ = policy(policy._inputs([t.observation, forced.observation]))
    assert torch.isfinite(logits[0]).all()
    assert logits[1].softmax(-1).tolist() == [1.0, 0.0]
    t.play(1)
    assert t.result["draw"] == "yao9"


def test_all_response_heads_backpropagate(policy):
    base = Table((), 0).observation
    views = [
        replace(base, choices=(Choice("pass"), Choice(kind, base.hand[:1])))
        for kind in RESPONSES
    ]
    lp, v, h = policy.evaluate(views, [1] * len(views))
    assert lp.shape == v.shape == h.shape == (len(RESPONSES),)
    (-lp.sum()).backward()
    assert policy.response[-1].weight.grad.abs().sum(1).gt(0).all()
    assert policy.discard.weight.grad.count_nonzero() == 0


def test_one_match_separate_seats_ppo_replay(policy):
    paths, stats = play(policy, [405])
    assert len(paths) == 4 and stats["matches"] == 1
    assert len({tuple(r.steps[0].obs.state[12:16]) for r in paths}) == 4
    assert all(
        r.terminated and not r.truncated and all(s.reward == 0 for s in r.steps[:-1])
        for r in paths
    )
    assert sum(r.steps[-1].reward for r in paths) == pytest.approx(0.0)
    steps = paths[0].steps
    old = [s.log_prob for s in steps]
    with torch.no_grad():
        lp, values, _ = policy.evaluate(
            [s.obs for s in steps], [s.action for s in steps]
        )
        torch.testing.assert_close(lp, torch.tensor(old), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            values, torch.tensor([s.value for s in steps]), atol=1e-5, rtol=1e-5
        )
    before = policy.discard.weight.detach().clone()
    logs = update(
        policy, torch.optim.Adam(policy.parameters(), lr=0.001), paths, epochs=2
    )
    assert np.isfinite(list(logs.values())).all()
    assert not torch.equal(policy.discard.weight, before)
    assert [s.log_prob for s in steps] == old


def test_round_payments_preserve_total_return_and_play(policy):
    args = {"start": "tenpai"}
    sparse, first = play(policy, [1218], **args)
    split, second = play(policy, [1218], round_rewards=True, **args)
    assert first == second and first["rounds"] > 1
    assert any(step.reward for r in split for step in r.steps[:-1])
    for a, b in zip(sparse, split, strict=True):
        assert [s.action for s in a.steps] == [s.action for s in b.steps]
        assert sum(s.reward for s in b.steps) == pytest.approx(a.steps[-1].reward)
        assert a.terminated == b.terminated


def test_paired_probes_preserve_hand_and_replace_draw(policy, monkeypatch):
    from experiments.mahjong_mixed import ready_probe

    # An always-tsumogiri test player succeeds exactly on the original deals.
    def tsumogiri(t):
        return next(
            i for i, c in enumerate(t.choices) if c.tiles == (t.observation.hand[-1],)
        )

    monkeypatch.setattr(Table, "suggest", tsumogiri)
    rows = ready_probe(101, 4, {"ppo": policy}, ())
    assert len(rows) == 4
    for r in rows:
        assert (r["web"], r["swapped_web"]) == (1, 0)
        assert 0 < r["ppo"] < 1 and 0 < r["swapped_ppo"] < 1
