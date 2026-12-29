"""A draw can affect a remote wait without changing current shanten."""

from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import Example, compress, expand
from experiments.mahjong_learning import opening_discard
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import draw_belief as db
from vlm_rl.envs.mahjong import draw_recovery as dr
from vlm_rl.envs.mahjong import extra_routes as er
from vlm_rl.envs.mahjong import prospects
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.hands import ORPHANS, waits
from vlm_rl.envs.mahjong.table_context import FACE_FIELDS

from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wq():
    return policy("WQ")


def counts(cards):
    return tuple(cards.count(i) for i in range(34))


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_draw_features_match_wide_unpack_and_replacement_quotes(dtype, device):
    plans = torch.zeros(2, 4, 34, 4, dtype=dtype, device=device)
    plans[0, 0] = torch.tensor([2047, 511, 135, 63], device=device)
    plans[0, 1] = torch.tensor([1025, 257, 1, 17], device=device)
    plans[1, 0] = torch.tensor([8, 116, 3, dr.RINSHAN | 33], device=device)
    plans[1, 1] = torch.tensor([0, 0, 0, dr.RINSHAN | 1], device=device)
    plans = plans[:, :3]  # non-contiguous, including a padding slot
    mass = torch.rand(plans.shape[:-1], device=device)
    regular = dr.unpack(plans.long(), torch.float32)
    regular[1] = 0
    expected = torch.zeros(*mass.shape, 32, device=device)
    expected[..., :26] = regular
    expected[..., 26] = (plans[..., 3] & 32) != 0
    expected[..., 27] = mass
    expected[1, :2, :, 28] = 1
    expected[1, 0, :, 29] = 1
    expected[1, 0, :, 30:] = (
        torch.tensor([8, 116], device=device)
        / 3
        / torch.tensor([13, 80], device=device)
    )
    torch.testing.assert_close(dr.draw_features(plans, mass), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cards",
    [
        [*ORPHANS[:-1], 4],
        [0, 0, 2, 2, 4, 4, 8, 8, 12, 12, 17, 17, 33],
        [0, 1, 2, 9, 10, 11, 18, 19, 20, 27],
        [1, 2, 3, 11, 11, 11, 33],
        [0, 1, 2, 27],
        [1],
    ],
)
def test_draw_discard_masks_agree_with_full_enumeration(cards):
    h = counts(cards)
    out = er.switch_waits(h, (1 << 34) - 1)
    for d in range(34):
        for c in range(34):
            if d == c or not h[c] or h[d] == 4:
                assert out[d, c] == 0
                continue
            after = list(h)
            after[d] += 1
            after[c] -= 1
            assert int(out[d, c]) == sum(1 << f for f in waits(after))


def test_missing_honor_enables_thirteen_waits(wq):
    # A missing red dragon isn't within two ranks of a concealed tile.
    v, _ = opening_discard(deal([*ORPHANS[:-1], 4], [14]))
    o = wq.encode(v)
    index = prospects.GOALS.index("kokushi")
    assert o.draw_faces[33, 0] & (1 << index)
    # 12 held orphans, South indicator and the new draw are unavailable.
    assert o.draw_faces[33, 2] == 13 * 4 - 12 - 1 - 1
    idx = next(
        i
        for i, c in enumerate(v.choices)
        if c.kind == "discard" and c.tiles == (v.hand[-1],)
    )
    row = o.outcomes[o.outcomes[:, yd.PARENT] == idx + 1][0]
    assert row[yd.SHANTEN] == 1
    # The other 35 remaining orphans can instead form a pair. They
    # leave a single red dragon wait, which still has all four copies.
    assert row[-db.RESERVES - dr.FIELDS + dr.WIDER] == 35 + 4
    assert row[-db.RESERVES - dr.FIELDS + dr.WIDTH] == 35 * 4 + 4 * 38
    assert not o.outcomes[
        o.outcomes[:, yd.REACHED] > 0, -db.RESERVES - dr.FIELDS : -db.RESERVES
    ].any()


def test_remote_tanki_and_exhaustion(wq):
    # Four complete sets, East singleton. Other unseen honors can replace it.
    v, _ = opening_discard(deal([0, 1, 2, 9, 10, 11, 18, 19, 20, 23, 24, 25, 27], [6]))
    v = replace(v, indicators=(109, 110, 111))
    o = wq.encode(v)
    assert o.draw_faces[33, 2] == 3 and o.draw_faces[27, 2] == 0
    dead = wq.encode(replace(v, indicators=(132, 133, 134, 135)))
    assert dead.draw_faces[33, 2] == 0
    assert o.draw_faces[33, 3] & 384 == 384
    assert not dead.draw_faces[33, 3] & 384


def test_four_bonus_tiles_do_not_qualify_a_wait(wq):
    for face, indicator in ((3, 9), (31, 132)):
        table = pon_offer(face)
        before = wq.encode(replace(table.observation, indicators=(indicator,)))
        pon = before.outcomes[before.outcomes[:, yd.PARENT] == 2]
        table.play(1)
        view = replace(table.observation, indicators=(indicator,))
        o = wq.encode(view)
        assert not o.draw_faces.any()
        cut = next(i for i, c in enumerate(view.choices) if c.tiles[0] // 4 == 8)
        assert o.candidates[cut, -1] == 4
        row = o.outcomes[o.outcomes[:, yd.PARENT] == cut + 1][0]
        ready = pon[pon[:, yd.SHANTEN] == 0][0]
        assert (
            row[yd.IMPROVING : yd.IMMEDIATE]
            == ([2, 8] * 3 if face == 31 else [2, 8, 0, 0, 0, 0])
        ).all()
        # The ordinary discard carries the basic routes in the candidate
        # itself. A pon must keep them in its distinct continuation rows.
        start = -db.RESERVES - dr.FIELDS
        np.testing.assert_array_equal(
            ready[start + dr.BASIC :], row[start + dr.BASIC :]
        )
        assert not row[start : start + dr.BASIC].any()
        routes = o.candidates[cut, 2 : 2 + 4 * len(prospects.GOALS)].reshape(-1, 4)
        more = np.where(routes[:, 0] > 0, routes[:, 2] - routes[:, 3], 0)
        shared = np.where(routes[:, 0] > 0, routes[:, 3], 0)
        np.testing.assert_array_equal(
            ready[start : start + dr.BASIC], np.r_[more, shared]
        )
        if face == 3:
            assert not row[yd.POINTS] and not row[yd.YAKUHAI]
            assert row[-db.RESERVES - 3 : -db.RESERVES].tolist() == [1, 8, 8]
        else:
            assert row[yd.POINTS] > 0 and row[yd.YAKUHAI] == 1
            assert (pon[:, yd.DIST + 1] == pon[:, yd.SHANTEN]).all()
            assert (pon[:, yd.SHANTEN] > 0).any()


@pytest.mark.parametrize("name", ["WQ", "WT"])
def test_recovery_reaches_decision_towers_and_survives_replay(name):
    model = policy(name)
    v, _ = opening_discard(deal(READY, [23]))
    o = View(model).encode(v)
    other = expand(compress(Example(o, None, None))).obs
    np.testing.assert_array_equal(o.draw_faces, other.draw_faces)
    np.testing.assert_array_equal(o.outcomes, other.outcomes)
    features, keys = [], []
    with ExitStack() as stack:
        heads = [model.actions, model.critic_features.actions]
        if name == "WQ":
            heads.append(model.hand_observer.actions)
        for m in heads:
            stack.enter_context(
                m.outcomes.belief.register_forward_pre_hook(
                    lambda m, x: features.append(x[0])
                )
            )
        for table in (model.actor_table, model.critic_table):
            stack.enter_context(
                table.faces.register_forward_pre_hook(lambda m, x: keys.append(x[0]))
            )
        logits, v, q = model(model._inputs([other]), action_values=True)
    assert len(features) == len(heads) and all(f is features[0] for f in features)
    assert features[0][..., db.FEATURES : db.FEATURES + dr.FIELDS].abs().sum() > 0
    assert len(keys) == 2 and keys[0] is keys[1]
    torch.testing.assert_close(
        keys[0][0, :, FACE_FIELDS : FACE_FIELDS + dr.FACE_FIELDS],
        dr.unpack(torch.tensor(o.draw_faces), torch.float32),
    )
    assert torch.isfinite(logits[0, 0] + v[0] + q[0, 0])


def test_open_sanankou_only_qualifies_on_tsumo():
    # 123m chi, 222444p 66s East North, then draw East and cut North.
    # Ron on 6s would make the third triplet open.
    melds = [("chi", (0, 4, 8))]
    hand = (40, 41, 42, 48, 49, 50, 92, 93, 108, 120)
    seen = set(hand) | set(melds[0][1])
    reader = dr.Recovery(pon_offer(3).observation, seen, yd._counts(seen))
    assert reader.allows(er.pack_melds(melds), melds, hand, 27, 30, 23) == (False, True)


def test_hand_table_only_reads_summary_and_all_faces(wq):
    """No river/meld event rows, other actions, or future outcomes in keys."""
    v, _ = opening_discard(deal(READY, [23]))
    x = wq._inputs([v, pon_offer(31).observation])
    private = wq.hand_observer
    assert private.table is not None
    reads, facts, safety = [], [], []
    with ExitStack() as stack:
        for module, sink in (
            (private.table.read, reads),
            (private.table.faces, facts),
            (private.actions.outcomes.wait_safety, safety),
        ):
            stack.enter_context(
                module.register_forward_pre_hook(lambda m, x, dest=sink: dest.append(x))
            )
        pred = wq(x, observer_only=True)[-1]
    assert len(reads) == len(facts) == len(safety) == 1
    query, keys, values = reads[0]
    assert keys is values and keys.shape[1] == 1 + 4 + 34
    assert query.shape[:2] == x[2].shape[:2]
    assert not facts[0][0].requires_grad
    assert safety[0][0].shape[-1] == 6
    params = (
        private.table.faces.weight,
        private.table.read.in_proj_weight,
        wq.actor_table.faces.weight,
        wq.critic_table.faces.weight,
        wq.public_encoder.layers[0].self_attn.in_proj_weight,
    )
    grads = torch.autograd.grad(pred.logits[..., 0].sum(), params, allow_unused=True)
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads[:2])
    assert all(g is None for g in grads[2:])
    with torch.no_grad():
        logits, v, full, q = wq(x, action_values=True, forecast_predictions=True)
        torch.testing.assert_close(full.logits, pred.logits)
        assert torch.isfinite(logits[:, 0] + v + q[:, 0]).all()
