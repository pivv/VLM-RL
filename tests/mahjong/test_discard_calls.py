import numpy as np
import pytest
import torch

from experiments.mahjong_ron_probe import payments
from vlm_rl.envs.mahjong import discard_calls as calls
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.policy import MahjongPolicy

from .test_riichi_kan import READY, deal, discard_draw


@pytest.mark.parametrize(
    ("kind", "seat", "event"),
    [
        ("chi", 0, 1),
        ("pon", 1, 5),
        ("daiminkan", 2, 9),
        ("ron", 1, 0),
        ("discard", 0, 0),
    ],
)
def test_actual_outcome_only_for_played_tile_after_passes(kind, seat, event):
    labels = np.full((4, opponents.CALL_START + calls.SIZE), -1, dtype=np.int16)
    pending = calls.begin(labels, 3, 5)
    pending = calls.observe(pending, 2, "pass")
    assert calls.observe(pending, seat, kind) is None
    assert (labels[3] == -1).all()
    z = torch.zeros(1, 3, calls.SIZE, requires_grad=True)
    ce, target = calls.loss(z, torch.tensor(labels[None, :3, -calls.SIZE :]))
    assert target[0, 0, 5] == event
    assert (target >= 0).sum() == 1
    ce.sum().backward()
    assert z.grad.reshape(3, 14, 3).any(0).any(-1).nonzero().tolist() == [[5]]


def test_joint_probabilities_mask_public_impossibilities():
    head = calls.DiscardCalls(16)
    pair = torch.zeros(3, 3, 14, 34)
    state = torch.zeros(3, 89)
    state[:2, 19] = 1
    state[:, 6] = 1  # opposite seat is in riichi
    state[:, 54 + 1] = 0.5
    state[:, 54 + 2] = 0.75
    faces = torch.zeros(3, 14, dtype=torch.long)
    faces[:, :4] = torch.tensor([1, 2, 3, 28])
    logits, _ = head(pair, state, faces, torch.tensor([0, 4, 0]))
    p = calls.probabilities(logits).reshape(3, 14, 3, 3)
    assert (p.sum((2, 3)) <= 1).all()
    assert p[0, 0, 0, 0] > 0
    assert not p[:, :, 1].any()  # riichi
    assert not p[:, :, 2, 0].any()  # cannot chi across the table
    assert not p[:, 3, :, 0].any()  # honor
    assert not p[:, 1, :, 2].any() and p[0, 1, 0, 1] > 0
    assert not p[:, 2, :, 1:].any()
    assert not p[1, :, :, 2].any()  # four kans
    assert not p[2].any() and not p[:, 4:].any()  # last tile and padding
    ce, _ = calls.loss(logits, torch.full_like(logits, -1))
    assert ce.sum() == 0


def test_actor_reads_detached_calls_with_unchanged_initial_policy_and_value():
    def build(architecture):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(145)
            return MahjongPolicy(
                16,
                2,
                architecture=architecture,
                opponent_aux=True,
                opponent_points=True,
                action_tokens=True,
            )

    a, b = build("public_players_riichi"), build("public_players_calls")
    obs = deal(READY, [33]).observation
    inputs = b._inputs([obs])
    before, value = a(inputs)
    torch.testing.assert_close(b(inputs)[0], before, rtol=0, atol=0)
    head = b.opponents.calls
    with torch.no_grad():
        head.project.weight[0, 0] = 4
    after, v, logits = b(inputs, predictions=True)
    assert logits.shape == (1, 3, opponents.CALL_START + calls.SIZE)
    assert not torch.allclose(before.softmax(-1), after.softmax(-1))
    torch.testing.assert_close(value, v)
    after[0, 0].backward()
    assert head.project.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in head.predict.parameters())


def test_ippatsu_payment_counterfactual_matches_real_ron_without_mutating_score():
    east = [0, 1, 2, 6, 7, 8, 10, 11, 12, 18, 19, 17, 17]
    south = [0, 1, 3, 5, 7, 8, 13, 15, 16, 20, 22, 25, 29]
    table = deal(east, [33, 32, 30, 29, 31, 32], south)
    for seat in range(4):
        discard_draw(table, seat)
    discard_draw(table, 0, "riichi")
    while table.choices[0].kind == "pass":
        table.play(0)
    hand = table.observation.hand
    tile = next(t for t in hand if t // 4 == 20)
    values = payments(table.board, 1, 0, tile, 39)
    assert values[:3] == [2, 40, 3900] and values[-1] == 2000
    assert tuple(table.board.players[1].hand) == hand
    assert table.board.players[0].is_ippatsu
