from dataclasses import replace
from random import Random

import pytest
import torch

from experiments.dalmuti_attention import (
    TableAttention,
    encode_rows,
    uncontested_leader,
)
from experiments.dalmuti_world import encode
from experiments.dalmuti_world_audit import route, select
from vlm_rl.envs.dalmuti import DalmutiGame
from vlm_rl.intervention import Segment
from vlm_rl.world import LatentWorld


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("n", range(4, 9))
def test_opening_holder_active_and_history(n):
    game = DalmutiGame(n, seed=51, hands=3)
    rng = Random(n)
    opener = None
    seen_finisher = False
    while game.turn is not None:
        o = game.observe(game.turn)
        if not o.table:
            opener = o.seat if o.choices[0].kind == "play" else None
        assert o.trick_leader == opener
        expected = o.last_player if o.table else opener
        if expected is not None and not o.sizes[expected]:
            seen_finisher = True
            while not o.sizes[expected]:
                expected = o.order[(o.order.index(expected) + 1) % n]
        assert uncontested_leader(o) == expected
        rows = encode_rows(o, seat_features=True)[0]
        assert rows == encode_rows(replace(o, trick_leader=None), seat_features=True)[0]
        for row in rows[1:]:
            seat = o.order[(o.order.index(o.seat) + row[2] - 1) % n]
            assert row[11:] == [bool(o.sizes[seat]), seat == opener, seat == expected]
        game.play(rng.randrange(len(o.choices)))
    assert seen_finisher


def test_public_state_does_not_depend_on_candidate_or_batch_padding():
    policy = TableAttention(
        "split", 16, 2, play_features=True, seat_features=True
    ).eval()
    game = DalmutiGame(6, seed=34)
    while not game.table or len(game.choices) < 2:
        game.play(0)
    obs = game.observe(game.turn)
    before = game.trick_leader
    game.play(1)
    assert game.trick_leader == before
    other = game.observe(game.turn)
    a, b = encode(policy, [(obs, 0)])
    z, action = encode(policy, [(obs, 0), (obs, 1), (other, 0)])
    torch.testing.assert_close(a[0], z[0])
    torch.testing.assert_close(z[0], z[1])
    torch.testing.assert_close(b[0], action[0])
    assert not torch.equal(action[0], action[1])


def test_world_masks_terminal_target_and_round_trips():
    torch.manual_seed(41)
    z = torch.randn(20, 4)
    a = torch.randn(20, 2)
    terminal = torch.arange(20) % 3 == 0
    target = z + 0.2
    target[terminal] = torch.nan
    m = LatentWorld(4, 2, members=3, width=12)
    m.fit(z, a, target, terminal, torch.arange(20) // 2, epochs=3)
    loaded = LatentWorld(**m.config)
    loaded.load_state_dict(m.state_dict())
    pred = loaded(z, a)
    assert torch.isfinite(pred.following).all()
    assert ((pred.terminal >= 0) & (pred.terminal <= 1)).all()
    assert (pred.disagreement >= 0).all()
    torch.testing.assert_close(pred.following, m(z, a).following)
    torch.testing.assert_close(
        loaded.novelty(z, z, 1), torch.zeros(len(z)), atol=1e-5, rtol=0
    )
    assert loaded.novelty(z + 20, z).min() > loaded.novelty(z, z).max()


def test_unknown_action_requires_exploration_even_if_ensemble_agrees():
    assert route(0, 0, 0.1) == "low_support"
    assert route(15, 0.2, 0.1) == "uncertain"
    assert route(15, 0.02, 0.1) == "supported"

    def record(i, count, gain):
        return (
            Segment(i, 0, 2, 0.8),
            0,
            {
                "support": count,
                "status": route(count, 0, 0.1),
                "predicted_gain": gain,
                "disagreement": 0,
            },
        )

    candidates = [
        record(0, 0, -1),
        record(0, 10, 2),
        record(1, 10, 0.8),
        record(2, 10, -1),
    ]
    assert [s.episode for s, _, _ in select(candidates, 2)] == [0, 1]
    assert select([record(1, 10, -1)], 2) == []


def test_card_only_candidates_exclude_pass_and_already_taken_move():
    from experiments.dalmuti import ACTION_ID
    from experiments.dalmuti_world_audit import propose
    from vlm_rl.rollout import Original, PolicyStep, Rollout

    game = DalmutiGame(4, seed=204)
    while not game.table or len(game.choices) < 3:
        game.play(0)
    o = game.observe(game.turn)
    assert o.choices[0].kind == "pass"
    steps = tuple(PolicyStep(o, action, 0, 0, 0) for action in (0, 1))
    paths = [Original(Rollout(steps, 0, True, False), (), 2)]
    model = TableAttention("split", 16, 2, seat_features=True).eval()
    snapshots = [(Segment(0, i, 2, 0.8), None) for i in range(2)]
    dynamics = LatentWorld(128, 16, members=2, width=8)
    saved = {
        "counts": torch.zeros(len(ACTION_ID)),
        "limit": 1,
        "bank": torch.zeros(10, 128),
    }
    rows = propose(model, model, dynamics, saved, paths, snapshots, compare_plays=True)
    assert [(s.b, i) for s, i, _ in rows] == [(1, i) for i in range(2, len(o.choices))]
