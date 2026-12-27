"""WQ. Own sets are hand context, never extra discard pointers or extra copies."""

from contextlib import ExitStack

import pytest
import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import table_context as tc
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.policy import KINDS
from vlm_rl.envs.mahjong.response_decoder import GROUP

from .chi_probe import tables
from .test_open_yaku import pon_offer
from .test_riichi_kan import added_kan, after_riichi
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wq():
    return policy("WQ")


def called(kind):
    if kind == "chi":
        t = next(tables())
        t.play(2)
    elif kind == "pon":
        t = pon_offer(13, [0, 1, 2, 9, 10, 11, 18, 19, 27, 27, 8])
        t.play(1)
    elif kind == "daiminkan":
        t = Table((), 0)
        for i in (8, 0, 1):
            t.play(i)
    elif kind == "ankan":
        t = after_riichi(27)
        t.play(1)
    elif kind == "chakan":
        t = added_kan()
        t.play(1)
        t.play(0)
    return t


@pytest.mark.parametrize("kind", ["chi", "pon", "daiminkan", "ankan", "chakan"])
def test_actual_set_and_claim_are_one_copy(wq, kind):
    v = called(kind).observation
    n = 3 if kind in ("pon", "chi") else 4
    s, t, c, *_ = wq._inputs([v])
    layout = tc.full_hand(t, wq.opponents.tiles)
    members = layout.tokens[layout.fixed]
    assert len(members) == n
    assert members[:, 0].tolist() == [KINDS.index(kind)] * n
    assert members[:, GROUP].tolist() == [1] * n
    assert (members[:, 7] == tc.ADDED_TILE).sum() == int(kind == "chakan")
    assert not layout.fixed[0, : len(v.hand)].any()
    assert (layout.tokens[..., 0] != 0).sum() == n + len(v.hand)
    assert c[..., 2:6].max() <= len(v.hand)
    events = t[:, PAD_HAND:]
    _, (_, public) = wq.opponents.tiles.public_fields(events)
    observed = set(v.indicators)
    for e in v.history:
        observed.update(e.tiles)
    expected = torch.bincount(torch.tensor([i // 4 for i in observed]), minlength=34)
    torch.testing.assert_close(public[0] * 4, expected.float())
    known = observed.union(v.hand)
    assert (s[0, 54:88] * 4).tolist() == torch.bincount(
        torch.tensor([i // 4 for i in known]), minlength=34
    ).tolist()
    assert (members[:, 7] == 2).sum() == int(kind != "ankan")
    if kind != "ankan":
        claim = members[members[:, 7] == 2][0]
        river = events[0, (events[0, :, GROUP] == 1) & ~layout.own_events[0]]
        assert len(river) == 1 and river[0, 1] == claim[1] and river[0, 5] == claim[8]
    if kind == "pon":
        assert sorted(members[:, 1].tolist()) == [14, 14, 48]
    if kind == "chakan":
        assert (events[0, :, 0] == KINDS.index("pon")).sum() == 3


def test_fixed_rows_in_every_encoder_and_masked_from_direct_board(wq):
    t = called("pon")
    own = t.observation
    t.play(0)
    while t.choices[0].kind == "pass":
        t.play(0)
    other = t.observation
    assert other.seat != own.seat
    x = wq._inputs([own, other, called("daiminkan").observation])
    layout = tc.full_hand(x[1], wq.opponents.tiles)
    tables_seen = []
    masks = []

    def read(module, args, kwargs):
        masks.append(kwargs["src_key_padding_mask"])

    with ExitStack() as stack:
        for tower in (
            wq.public_encoder,
            wq.hand_observer.encoder,
            wq.encoder,
            wq.critic_encoder,
        ):
            stack.enter_context(tower.register_forward_pre_hook(read, with_kwargs=True))
        for table in (wq.actor_table, wq.critic_table):
            stack.enter_context(
                table.register_forward_hook(lambda m, x, y: tables_seen.append(y))
            )
        logits, v, q = wq(x, action_values=True)
    public, *_, forecast, actor, critic = masks
    assert torch.equal(public[:, 5:], x[1][:, PAD_HAND:, 0] == 0)
    assert torch.equal(actor, layout.tokens[..., 0] == 0)
    assert torch.equal(forecast[:, 5:], actor) and torch.equal(critic, actor)
    assert (~actor).sum(1).tolist() == [14, 14, 15]
    for table in tables_seen:
        events = x[1][:, PAD_HAND:]
        visible = table.bias[:, 5:-34].isfinite()
        assert torch.equal(visible, (events[..., 0] != 0) & ~layout.own_events)
        assert visible[1, events[1, :, 0] == KINDS.index("pon")].sum() == 3
        assert visible[0, events[0, :, 0] == KINDS.index("discard")].sum() == 1
    assert torch.equal(logits.isfinite(), x[2][..., 0] != 0)
    torch.testing.assert_close(logits, wq(x, actor_only=True)[0])
    for score, tower in [
        (logits[0, 0], wq),
        (v[0], wq.critic_inputs),
        (q[0, 0], wq.critic_inputs),
    ]:
        (grad,) = torch.autograd.grad(score, tower.role.weight, retain_graph=True)
        assert grad[KINDS.index("pon")].abs().sum() > 0
    pred = wq(x, observer_only=True)[-1]
    (grad,) = torch.autograd.grad(
        pred.logits[0, 0, 0], wq.hand_observer.meld_kind.weight
    )
    assert grad[KINDS.index("pon")].abs().sum() > 0


def test_two_reads_and_seat_inputs():
    p = policy_from_config(wk_config("WQ")).eval()
    assert p.table_reads == 2
    x = p._inputs([called("pon").observation, called("chakan").observation])
    calls = []
    seen = []

    def capture(m, args):
        calls.append(args[1])

    def features(m, args):
        seen.append(args[0])

    with ExitStack() as stack:
        for decoder in (p.actor_decoder.decoder, p.critic_decoder):
            for layer in decoder.layers:
                if hasattr(layer, "multihead_attn"):
                    stack.enter_context(
                        layer.multihead_attn.register_forward_pre_hook(capture)
                    )
        for layer in (p.player_forecast.project, p.critic_forecast.players):
            stack.enter_context(layer.register_forward_pre_hook(features))
        logits, v, q = p(x, action_values=True)
    assert len(calls) == 4 and calls[0] is calls[1] and calls[2] is calls[3]
    assert seen[0].shape == (2, 4, 7)
    assert (seen[0][..., 1] > 0).all() and not seen[0].requires_grad
    torch.testing.assert_close(*seen)
    (logits[:, 0].sum() + v.sum() + q[:, 0].sum()).backward()
    assert p.opponents.tiles.read.in_proj_weight.grad is None
    for decoder, table in [
        (p.actor_decoder.decoder, p.actor_table),
        (p.critic_decoder, p.critic_table),
    ]:
        assert decoder.layers[1].multihead_attn.in_proj_weight.grad.norm() > 0
        assert table.round_extra.weight.grad.norm() > 0
        assert table.seat_extra.weight.grad.norm() > 0
        assert table.river.weight.grad.norm() > 0


def test_signed_target_and_tied_scores(wq):
    s, t, *_ = wq._inputs([called("pon").observation])
    s[0, :4] = torch.tensor([0.0, -0.1, 0.0, 0.1])
    s[0, 16] = 7 / 12
    s[0, 88] = 1
    s[0, 8:12] = torch.tensor([0, 1, 0, 0])
    e = t[:, PAD_HAND:]
    d = tc.detail_fields(s, e, wq.opponents.tiles, torch.zeros(*e.shape[:2], 19))
    assert d.round[0].tolist() == [0, 1, 0, 1, 1, 0]
    assert (d.seats[0, :, 0] * 3).tolist() == [2, 3, 1, 0]
    assert d.seats[0, 0, 1:3].tolist() == [0.25, 1]
    thresholds = torch.ones(1, 3, 6)
    a = tc.decision_targets(s, thresholds)
    torch.testing.assert_close(a[0, :, 0], s[0, 1:4])
    torch.testing.assert_close(a[..., 1:], thresholds[..., 1:].asinh())


@pytest.mark.parametrize("width", [4, 6])
def test_decision_targets_preserve_thresholds_and_signed_gap(width):
    state = torch.randn(7, 89)
    thresholds = torch.rand(7, 3, width)
    saved = thresholds.clone()
    expected = torch.cat(
        ((state[:, 1:4] - state[:, :1])[..., None], thresholds[..., 1:].asinh()), -1
    )
    torch.testing.assert_close(tc.decision_targets(state, thresholds), expected)
    assert torch.equal(thresholds, saved)


def test_board_self_read_respects_hidden_keys_and_stays_separate():
    p = policy_from_config(wk_config("WQ")).eval()
    assert p.actor_decoder.decoder.table_self is not p.critic_decoder.table_self
    x = p._inputs([called("pon").observation, called("chakan").observation])

    def perturb(_, args, table):
        # Never expose the private hand twice through a second attention layer.
        return table._replace(
            memory=table.memory.masked_fill(~table.bias.isfinite()[..., None], 1e3)
        )

    a, v, q = p(x, action_values=True)
    with (
        p.actor_table.register_forward_hook(perturb),
        p.critic_table.register_forward_hook(perturb),
    ):
        torch.testing.assert_close((a, v, q), p(x, action_values=True))
    a[:, 0].sum().backward()
    assert p.actor_decoder.decoder.table_self.in_proj_weight.grad.norm() > 0
    assert p.critic_decoder.table_self.in_proj_weight.grad is None


@pytest.mark.parametrize("reads", [1, 2])
def test_second_table_mix_only_refreshes_fixed_rows(reads):
    cfg = wk_config("WQ") | {"table_self": 2, "table_reads": reads}
    p = policy_from_config(cfg).eval()
    x = p._inputs([called("pon").observation, called("chakan").observation])
    sizes = []
    layers = (p.actor_decoder.decoder, p.critic_decoder)
    with ExitStack() as stack:
        for decoder in layers:
            assert len(decoder.layers) == 3
            assert (
                sum(hasattr(layer, "multihead_attn") for layer in decoder.layers)
                == reads
            )
            for module in (decoder.table_self, decoder.table_summary):
                stack.enter_context(
                    module.register_forward_pre_hook(
                        lambda m, args: sizes.append((args[0].size(1), args[1].size(1)))
                    )
                )
        logits, v, q = p(x, action_values=True)
    length = 39 + x[1].size(1) - PAD_HAND
    assert sizes == [(length, length), (39, length)] * 2
    assert torch.isfinite(logits[:, 0] + v + q[:, 0]).all()
    grad = torch.autograd.grad(
        v.sum(), [m.table_summary.in_proj_weight for m in layers], allow_unused=True
    )
    assert grad[0] is None and grad[1].norm() > 0
    with torch.no_grad():
        torch.testing.assert_close(logits, p(x, actor_only=True)[0])
