from copy import deepcopy
from dataclasses import replace
from random import Random

import pytest
import torch

from experiments.dalmuti_attention import TableAttention, encode_rows
from experiments.dalmuti_successor import (
    SuccessorHead,
    Transition,
    afterstate,
    inputs,
    predict,
    targets,
)
from vlm_rl.envs.dalmuti import JESTER, DalmutiGame


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("n", range(4, 9))
def test_afterstate_and_legal_features_against_live_game(n):
    game = DalmutiGame(n, seed=12 + n)
    rng = Random(n)
    while game.turn is not None:
        seat = game.turn
        o = game.observe(seat)
        _, ranks, hand, history, _ = encode_rows(o, play_features=True)
        for row in hand:
            rank = row[0]
            sets = [a.cards for a in o.choices if a.kind == "play" and rank in a.cards]
            assert row[6] == bool(sets) == ranks[rank - 1][-2]
            assert row[7] * 14 == pytest.approx(len(o.table))
            assert row[8] * 14 == pytest.approx(min(map(len, sets), default=0))
            assert row[9] * 14 == pytest.approx(max(map(len, sets), default=0))
            assert row[10] * 2 == min((s.count(JESTER) for s in sets), default=0)
            assert row[12] == ranks[rank - 1][-1]
            assert row[13:] == ranks[rank - 1][7:9]
        assert all(len(row) <= 21 for row in [*hand, *ranks, *history])
        idx = rng.randrange(len(o.choices))
        if o.choices[idx].kind in ("play", "pass"):
            expected = afterstate(o, idx)
            game.play(idx)
            assert (game.hands[seat], game.table, game.passes, game.last_player) == (
                expected.hand,
                expected.table,
                expected.passes,
                expected.last,
            )
        else:
            with pytest.raises(ValueError):
                afterstate(o, idx)
            game.play(idx)


def test_successor_is_public_order_invariant_and_bound_to_policy(tmp_path):
    g = DalmutiGame(6, seed=24)
    while g.turn is not None and (g.choices[0].kind != "play" or len(g.choices) < 2):
        g.play(0)
    obs = g.observe(g.turn)
    model = TableAttention("split", 16, 2, play_features=True).eval()
    reverse = replace(obs, choices=obs.choices[::-1])
    choices = [(obs, 0), (reverse, len(reverse.choices) - 1), (obs, 1)]
    blocks = inputs(model, choices)
    for block in blocks:
        torch.testing.assert_close(block[0], block[1])
    assert not torch.equal(blocks[3][0], blocks[3][-1])
    with pytest.raises(ValueError):
        afterstate(obs, -1)
    outcome, z = targets(
        model, [Transition(0, obs, 0, None), Transition(1, obs, 1, obs)]
    )
    assert outcome.tolist() == [0, 1] and not z[0].any()
    x = torch.cat(blocks, dim=1)
    head = SuccessorHead(x.size(1), 16)
    head.fit(x[:2], outcome, z - blocks[0][:2], epochs=1)
    path = tmp_path / "successor.pt"
    torch.save(
        {
            "attention": model.config,
            "model": model.state_dict(),
            "head": head.state_dict(),
        },
        path,
    )
    p, latent, keys = predict(path, choices)
    assert keys.shape == (3, 19) and latent.shape == (3, 16)
    torch.testing.assert_close(p.sum(1), torch.ones(3))
    torch.testing.assert_close(keys[0], keys[1])
    other = deepcopy(model)
    with torch.no_grad():
        other.readout.add_(0.3)
    with pytest.raises(ValueError, match="frozen policy"):
        predict(path, choices, policy=other)
