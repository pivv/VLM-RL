"""U keeps actual tiles, hypothetical groups and public evidence separate."""

from math import log

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, Example, expand
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import response_decoder as rd
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import KINDS

from .chi_probe import alternatives, offers
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, added_kan, after_riichi, deal, discard_draw
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def actor():
    return policy("U")


def nine():
    return deal([0, 8, 9, 17, 18, 26, 27, 28, 29, 4, 5, 6, 7], [12]).observation


def chi_table(last=28):
    s = [0, 1, 3, 4, 6, 9, 11, 13, 16, 21, 23, 27, last]
    e = [5, 5, 7, 8, 9, 12, 13, 15, 18, 21, 22, 23, 26]
    t = deal(e, [2], s)
    discard_draw(t, 0)
    while t.turn != 1 or t.choices[1].kind != "chi":
        t.play(0)
    return t


@pytest.mark.parametrize("index", [1, 2, 3])
def test_chi_links_exact_claim_to_discard_and_excludes_fixed_tiles(actor, index):
    table = chi_table()
    table.play(index)
    obs = table.observation
    row = actor.encode(obs)
    t = row.tokens
    meld = t[t[:, 0] == KINDS.index("chi")]
    river = t[t[:, 0] == KINDS.index("discard")]
    assert len(meld) == 3 and len(river) == 1
    assert ((meld[:, 1] - 1) % 34 + 1).tolist() == list(range(index, index + 3))
    if index == 3:
        assert meld[-1, 1] == 39  # Red five keeps its identity.
    assert meld[:, rd.OFFSET].tolist() == list(range(index, index + 3))
    assert (meld[:, rd.GROUP] == river[0, rd.GROUP]).all() and river[0, rd.GROUP] > 0
    assert river[0, 7] == 1 and river[0, 5] == 3  # original drawn discard
    assert meld[meld[:, 7] == 2, 1].tolist() == [3]
    assert (meld[:, 8] == 3).all()
    assert row.choices[:, 2:].max() <= len(obs.hand)
    assert len(obs.hand) == 11
    visible = torch.tensor(t[None, PAD_HAND:])
    reader = actor.opponents.tiles
    fields, (_, seen) = reader.public_fields(visible)
    assert seen[0, 2] == 0.25 and seen.sum() == 1.0  # 3 tiles + one indicator
    assert fields[0, visible[0, :, 0] == KINDS.index("discard"), -1].item() == 1
    assert reader.meld_counts(visible).tolist() == [[1, 0, 0, 0]]


def test_fourth_tile_belongs_to_old_pon_and_keeps_time(actor):
    table = added_kan()
    table.play(1)
    obs = table.observation
    assert obs.seat == 1
    row = actor.encode(obs)
    t = row.tokens
    pon = t[t[:, 0] == KINDS.index("pon")]
    added = t[t[:, 0] == KINDS.index("chakan")]
    assert len(pon) == 3 and len(added) == 1
    assert (pon[:, rd.GROUP] == added[0, rd.GROUP]).all()
    assert (pon[:, 6] > added[0, 6]).all()
    assert (pon[:, 7] == 2).sum() == 1 and added[0, 7] == 0
    visible = torch.tensor(t[None, PAD_HAND:])
    reader = actor.opponents.tiles
    assert reader.meld_counts(visible).tolist() == [[0, 0, 0, 1]]
    assert reader.public_fields(visible)[1][1][0, 2] == 1
    assert (visible[..., rd.CARDINALITY] == 4).sum() == 1


def test_ankan_not_called_and_no_discard_pointer(actor):
    table = after_riichi(27)
    table.play(1)
    row = actor.encode(table.observation)
    t = row.tokens
    meld = t[t[:, 0] == KINDS.index("ankan")]
    assert len(meld) == 4 and not meld[:, 7].any()
    assert (meld[:, rd.CARDINALITY] == 4).sum() == 1
    assert (
        actor.opponents.tiles.meld_counts(torch.tensor(t[None, PAD_HAND:])).sum() == 1
    )


@torch.no_grad()
def test_public_belief_sees_which_tile_was_called_but_not_our_hand(actor):
    table = chi_table()
    table.play(1)
    obs = table.observation
    # A private tile change leaves the public predictions and counts invariant.
    second = chi_table(last=30)
    second.play(1)
    changed = second.observation
    assert obs.hand != changed.hand and obs.history == changed.history
    _, _, pub, counts = actor(
        actor._inputs([obs, changed]), public_predictions=True, count_predictions=True
    )
    torch.testing.assert_close(pub[0], pub[1])
    torch.testing.assert_close(counts[0, 0], counts[1, 0])
    # Use the same encoded state. Swap the claimed mark only inside the meld.
    x = actor._inputs([obs, obs])
    rows = (x[1][1, :, 0] == KINDS.index("chi")).nonzero().flatten()
    x[1][1, rows, 7] = x[1][1, rows, 7].roll(1)
    a = actor._public_memory(*x[:2])
    assert not torch.allclose(a[0], a[1])


def test_no_duplicate_mass_and_distinct_relative_preferences():
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, log(2), log(3)]])
    kind = torch.tensor([[2, 3, 3, 3], [2, 3, 3, 3]])
    p = rd.adjust_call_mass(logits, kind).softmax(-1)
    assert p[0, 0] == pytest.approx(0.5)
    torch.testing.assert_close(p[1, 1:] / p[1, 1], torch.tensor([1.0, 2.0, 3.0]))


@torch.no_grad()
def test_options_are_isolated_in_two_layers_and_ignore_padding(actor):
    obs = next(offers())
    batch = list(alternatives(obs)) + [deal(READY, [33]).observation]
    inputs = actor._inputs(batch)
    logits, _ = actor(inputs)
    torch.testing.assert_close(logits[0, :4], logits[1, [0, 3, 2, 1]])
    # One call vs three. Exclude the explicit multiplicity adjustment.
    joint = logits[0, 1:4] - logits[0, 0] + log(3)
    single = logits[2:5, 1] - logits[2:5, 0]
    torch.testing.assert_close(joint, single, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(logits[0, :4], actor.action_logits([obs])[0])
    assert len(actor.response_decoder.layers) == 2
    assert not torch.isfinite(logits[0, 4:]).any()


def test_choice_local_changes_and_dama_pair(actor):
    ron = after_riichi(31, north_draw=20).observation
    data = actor.encode(ron)
    q = data.rank_quotes[:, -rd.OPTION :]
    assert not q[0].any() and data.outcomes[0, yd.FURITEN]
    np.testing.assert_allclose(q[1, 4:8], np.roll(ron.win.payments, -ron.seat) / 80)
    abort = actor.encode(nine())
    assert abort.rank_quotes[1, -rd.CHANGE :][[5, 7, 8]].tolist() == pytest.approx(
        [0.2, 1, 1]
    )
    assert abort.outcomes[abort.outcomes[:, 0] == 1, yd.FOLLOWUP].all()
    assert abort.outcomes[abort.outcomes[:, 0] == 2, yd.MODE].tolist() == [yd.ABORT]
    d = actor.encode(deal(READY, [33]).observation)
    riichi = d.choices[:, 1] == 1
    assert riichi.any() and (d.rank_quotes[riichi, -rd.CHANGE] == -0.125).all()
    assert not d.rank_quotes[~riichi, -rd.CHANGE :].any()


def test_gradients_for_group_members_and_hand_and_placement(actor):
    obs = [
        next(offers()),
        pon_offer(31).observation,
        added_kan().observation,
        nine(),
        after_riichi(31, north_draw=20).observation,
        deal(READY, [33]).observation,
    ]
    actor.zero_grad(set_to_none=True)
    logits, _ = actor(actor._inputs(obs))
    (-logits.log_softmax(-1)[:, 1].mean()).backward()
    for block in actor.response_decoder.layers:
        for attn in (block.self_attn, block.multihead_attn):
            assert attn.in_proj_weight.grad.norm() > 0
    for param in (
        actor.face.weight,
        actor.meld_relative.weight,
        actor.response_decoder.member.weight,
        actor.response_decoder.change.weight,
    ):
        assert param.grad.norm() > 0 and torch.isfinite(param.grad).all()
    assert actor.critic_inputs.meld_group.weight.grad is None
    actor.zero_grad(set_to_none=True)


def test_worker_and_compact_replay_preserve_u(actor):
    t = chi_table()
    t.play(2)
    obs = t.observation
    row = View(actor).encode(obs)
    buf = AuxiliaryReplay(4, 45, compact=True)
    buf.add(Example(row, np.zeros(actor.opponents.target_shape, np.int8), None))
    restored = expand(AuxiliaryReplay.restore(buf.state_dict()).rows[0]).obs
    np.testing.assert_array_equal(restored.tokens, row.tokens)
    np.testing.assert_array_equal(restored.rank_quotes, row.rank_quotes)
    torch.testing.assert_close(
        actor.action_logits([restored]), actor.action_logits([obs])
    )
