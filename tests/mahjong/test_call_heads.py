"""Three ways of comparing the same legal calls. One state encoder per decision."""

from math import log

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import Example, compress, expand
from experiments.mahjong_parallel import View
from vlm_rl.envs.mahjong import call_heads
from vlm_rl.envs.mahjong import response_decoder as rd
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND

from .chi_probe import alternatives, offers
from .test_grouped_responses import chi_table, nine
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, added_kan, after_riichi, deal, discard_draw
from .test_t_inputs import policy


def test_offsets_and_red_choices_refer_to_legal_members_only():
    # Incoming 3m, held 1m 2m 4m red5m. Three possible directions.
    c = torch.tensor([[[3, 0, 1, 2, 0, 0], [3, 0, 2, 0, 3, 0], [3, 0, 0, 3, 4, 0]]])
    f = torch.tensor([[[1, 2, 3, 0], [2, 3, 4, 0], [3, 4, 39, 0]]])
    votes = torch.arange(6, dtype=torch.float32)[None, None, :].expand(1, 4, 6)
    torch.testing.assert_close(
        call_heads.hand_votes(votes, c, f), torch.tensor([[2.5, 1.5, 0.5]])
    )
    assert call_heads.incoming_columns(c, f).tolist() == [[4, 2, 1]]
    f[0, 2, 2] = 5
    assert call_heads.incoming_columns(c, f).tolist() == [[4, 2, 0]]
    c = torch.tensor([[[4, 0, 1, 2, 0, 0], [4, 0, 1, 3, 0, 0], [5, 0, 0, 1, 2, 3]]])
    f = torch.tensor([[[5, 5, 5, 0], [5, 39, 5, 0], [5, 5, 39, 5]]])
    assert call_heads.incoming_columns(c, f).tolist() == [[6, 7, 8]]
    torch.testing.assert_close(
        call_heads.hand_votes(votes, c, f), torch.tensor([[4.0, 4.0, 5.0]])
    )


def test_followup_group_by_discard_not_by_quote_count():
    c = torch.tensor([[[2, 0, 0, 0, 0, 0], [3, 0, 1, 2, 0, 0], [4, 0, 2, 3, 0, 0]]])
    t = torch.zeros(1, 14, 9, dtype=torch.long)
    t[0, :5, 1] = torch.tensor([1, 2, 3, 5, 39])
    x = torch.arange(15, dtype=torch.float32)[None, :, None]
    rows = torch.zeros(1, 5, yd.WIDTH, dtype=torch.long)
    rows[0, :, yd.PARENT] = torch.tensor([1, 2, 2, 2, 3])
    rows[0, :, yd.FOLLOWUP] = torch.tensor([1, 5, 5, 39, 5])
    evidence = torch.tensor([[[100.0], [1.0], [3.0], [9.0], [11.0]]])
    parent, hand, quotes = call_heads.followups(c, rows, evidence, x, t)
    assert parent.tolist() == [1, 1, 2]
    assert hand[:, 0].tolist() == [4, 5, 4]
    assert quotes[:, 0].tolist() == [2, 9, 11]


@pytest.mark.parametrize(
    "experiment", ["V", "W", "WC", "WD", "WE", "WF", "WG", "WH", "WI", "X"]
)
def test_one_backbone_gradients_and_disjoint_options(experiment):
    model = policy(experiment)
    main = next(offers())
    obs = [
        *alternatives(main),
        pon_offer(31).observation,
        deal(READY, [33]).observation,
        nine(),
        after_riichi(31, north_draw=20).observation,
    ]
    batch = model._inputs(obs)
    assert batch[-3 if model.wait_profiles else -2].size(-1) > rd.OPTION
    calls = []
    handle = model.encoder.register_forward_hook(lambda *args: calls.append(1))
    try:
        logits, value = model(batch)
    finally:
        handle.remove()
    assert calls == [1]
    assert value.isfinite().all()
    assert (
        torch.isfinite(logits[0, :4]).all() and not torch.isfinite(logits[0, 4:]).any()
    )
    torch.testing.assert_close(
        logits[0, :4], logits[1, [0, 3, 2, 1]], atol=1e-5, rtol=1e-5
    )
    single = logits[2:5, 1] - logits[2:5, 0]
    torch.testing.assert_close(
        logits[0, 1:4] - logits[0, 0] + log(3), single, atol=1e-5, rtol=1e-5
    )
    (-logits.log_softmax(-1)[:, 1].sum()).backward()
    assert model.response_decoder.output.weight.grad.norm() > 0
    if experiment in ("W", "WC", "WD", "WE", "WF", "WG", "WH", "WI"):
        assert model.flag.weight.grad[call_heads.CALL_FLAG].norm() > 0
        assert model.flag.weight.grad[call_heads.RON_FLAG].norm() > 0
    if experiment == "X":
        assert model.response_decoder.after[1].weight.grad.norm() > 0
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


@torch.no_grad()
def test_ordinary_discard_logits_are_identical_for_seed_matched_heads():
    t = chi_table()
    t.play(2)
    obs = [t.observation, after_riichi(31).observation]
    models = [policy(k) for k in "VWX"]
    base = models[0].action_logits(obs)
    for p in models[1:]:
        torch.testing.assert_close(base, p.action_logits(obs))


def on_third_man():
    south = [0, 1, 2, 2, 2, 3, 4, 6, 9, 11, 13, 16, 21]
    east = [5, 5, 7, 8, 9, 12, 13, 15, 18, 21, 22, 23, 26]
    t = deal(east, [2], south)
    discard_draw(t, 0)
    for kind in ("pon", "daiminkan", "chi"):
        assert t.choices[1].kind == kind
        yield t.observation
        t.play(0)


def offered_views():
    rob = added_kan()
    rob.play(1)
    return [
        *on_third_man(),
        after_riichi(31, north_draw=20).observation,
        rob.observation,
    ]


@torch.no_grad()
def test_incoming_single_reference_from_the_first_layer_and_no_double_count():
    model = policy("W")
    baseline = policy("V")
    obs = offered_views()
    for o in obs:
        row = model.encode(o)
        other = baseline.encode(o)
        tok = row.tokens
        index = len(o.hand)
        assert np.array_equal(row.state, other.state)
        assert np.array_equal(row.choices, other.choices)
        assert np.array_equal(row.shape, other.shape)
        assert not (row.choices[:, 2:6] == index + 1).any()
        flag = (
            call_heads.RON_FLAG if o.choices[1].kind == "ron" else call_heads.CALL_FLAG
        )
        assert tok[index, [0, 1, 7, 8]].tolist() == [1, row.candidates[1, 0], flag, 3]
        assert not tok[index, 2:7].any()
        assert np.array_equal(
            np.delete(tok, index, 0), np.delete(other.tokens, index, 0)
        )
        assert np.array_equal(View(model).encode(o).tokens, tok)
        assert np.array_equal(
            expand(compress(Example(row, None, None))).obs.tokens, tok
        )
    # The public encoder must read the discard (or added kan) once.
    x = model._inputs(obs)
    masks = []
    hooks = [
        m.register_forward_pre_hook(
            lambda mod, args, kw: masks.append(kw["src_key_padding_mask"]),
            with_kwargs=True,
        )
        for m in (model.encoder, model.critic_encoder)
    ]
    try:
        _, _, public, counts = model(x, public_predictions=True, count_predictions=True)
    finally:
        for hook in hooks:
            hook.remove()
    _, _, pub0, cnt0 = baseline(
        baseline._inputs(obs), public_predictions=True, count_predictions=True
    )
    torch.testing.assert_close(public, pub0)
    torch.testing.assert_close(counts, cnt0)
    slots = call_heads.marked(x[1])
    assert slots.sum(1).tolist() == [1] * len(obs)
    assert not masks[0][:, 1:][slots].any()
    torch.testing.assert_close(masks[0], masks[1][:, : masks[0].size(1)])


def test_only_the_correct_physical_slot_votes_on_each_offer():
    model = policy("W")
    obs = offered_views() + [after_riichi(20).observation, nine()]
    batch = model._inputs(obs)
    tape = []

    def retain(m, args, out):
        out.retain_grad()
        tape.append(out)

    hook = model.response_decoder.output.register_forward_hook(retain)
    try:
        logits = model(batch, actor_only=True)[0]
    finally:
        hook.remove()
    (-logits.log_softmax(-1)[:, 0].sum()).backward()
    (table,) = tape
    assert table.size(1) == PAD_HAND + 1
    for i, o in enumerate(obs):
        row = (
            0
            if o.choices[1].kind == "yao9"
            else len(o.hand) + int(o.choices[1].kind != "tsumo")
        )
        grad = table.grad[i]
        assert grad.abs().sum(1).nonzero().flatten().tolist() == [row]
        assert grad[row, -1] != 0
        if o.choices[1].kind == "ron":
            assert grad[row, call_heads.INCOMING_ACTIONS.index("ron")] != 0
    assert (
        model.actor_decoder.decoder.layers[-1].self_attn.in_proj_weight.grad.norm() > 0
    )


def test_riichi_reads_remaining_copies_and_preserves_the_discard_marginal():
    # Both copies of the white dragon can be discarded for riichi.
    obs = deal(READY, [31]).observation
    w = policy("W")
    x = w._inputs([obs])
    c = x[2][0]
    reach = c[:, 1] == 1
    assert reach.sum() >= 2
    masks = []

    def capture(module, args, kw):
        if args[0].size(1) == 1:
            masks.append(kw["key_padding_mask"])

    hook = w.actor_decoder.decoder.layers[-1].self_attn.register_forward_pre_hook(
        capture, with_kwargs=True
    )
    try:
        logits = w(x, actor_only=True)[0][0]
    finally:
        hook.remove()
    (mask,) = masks
    assert mask.sum(1).tolist() == [1] * int(reach.sum())
    assert mask.long().argmax(1).tolist() == (c[reach, 2] - 1).tolist()
    with torch.no_grad():
        ref = policy("V").action_logits([obs])[0]
        for i in c[reach, 2]:
            same = c[:, 2] == i
            assert c[same, 1].tolist() == [-1, 1]
            torch.testing.assert_close(
                logits[same].logsumexp(0), ref[same].logsumexp(0)
            )
    (logits[reach] - logits[c[:, 1] == -1]).sum().backward()
    assert w.discard.weight.grad[1].norm() > 0
    assert w.actions.riichi_delta.weight.grad.norm() > 0
    assert w.state.weight.grad.norm() > 0
