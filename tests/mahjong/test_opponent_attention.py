from dataclasses import replace

import numpy as np
import pytest
import torch

from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history import EMPTY, WINDOW, finish_hand, relative_history
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode

from .test_riichi_kan import READY, deal


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(741)
            yield MahjongPolicy(
                16,
                3,
                architecture="opponent_attention",
                opponent_aux=True,
                opponent_history=True,
                opponent_points=True,
                strategy_slots=4,
                action_tokens=True,
                yaku_features=True,
                hand_shape=True,
            )
    finally:
        torch.set_num_threads(threads)


def previous():
    return finish_hand(
        EMPTY,
        (
            PublicMove(2, "riichi", (16,)),
            PublicMove(1, "discard", (17,), True),
            PublicMove(3, "pon", (16, 18, 19)),
        ),
    )


def test_history_is_public_bounded_and_follows_player():
    hist = previous()
    assert hist[1][0][2] == hist[1][0][5] == hist[1][0][6] == 1
    assert hist[2][0][7] == 1 and hist[3][0][9] == 1
    for _ in range(25):
        hist = finish_hand(hist, (PublicMove(1, "discard", (3,)),))
    assert len(hist[1]) == WINDOW and all(not row[2] for row in hist[1])
    # Explicitly move the old player 2 to seat 3 for a new match.
    start = Table((), 0, previous=((), (), (), hist[2])).observation
    assert relative_history(start)[2, 0, 7] == 1
    assert relative_history(replace(start, seat=2))[0, 0, 7] == 1
    assert not relative_history(Table((), 0).observation).any()


def test_previous_only_updates_on_settlement():
    t = Table((), 42)
    first = t.observation
    while t.phase == "play":
        assert t.observation.previous == EMPTY
        t.play(0)
    assert t.previous == finish_hand(EMPTY, t._state.history) != EMPTY
    assert first.previous == EMPTY
    t.deal()
    assert t.observation.previous == t.previous and not t.observation.history


def test_all_public_tokens_visible_own_seat_bias_and_padding(model):
    ob = Table((), 0).observation
    other = replace(
        ob,
        history=(
            PublicMove(0, "discard", (16,), True),
            PublicMove(1, "chi", (8, 12, 16), called=2, source=0),
            PublicMove(1, "discard", (32,)),
            PublicMove(2, "riichi", (44,)),
        ),
    )
    seen = []
    handle = model.opponents.player.read.register_forward_pre_hook(
        lambda module, args, kw: seen.append(kw["attn_mask"]), with_kwargs=True
    )
    x = model._inputs([ob, other])
    logits, value, pred = model(x, predictions=True)
    handle.remove()
    mask = seen[0].reshape(2, 4, 3, -1)
    assert mask.size(-1) == x[1].size(1) + 1
    assert torch.isneginf(mask[0, ..., -4:]).all()
    assert torch.isfinite(mask[1]).all()
    assert not mask[1, ..., :-4].count_nonzero()
    assert mask[1, 0, :, -4:].tolist() == [[0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    assert pred.shape == (2, 3, 63) and torch.isfinite(pred).all()
    for i, one in enumerate((ob, other)):
        single = model(model._inputs([one]), predictions=True)
        for many, alone in zip((logits, value, pred), single, strict=True):
            torch.testing.assert_close(many[i], alone[0], atol=2e-6, rtol=1e-5)


def test_value_gradient_isolation_and_actor_reads_opponents(model):
    view = replace(Table((), 0).observation, previous=previous())
    x = model._inputs([view])
    logits, value, pred = model(x, predictions=True)
    value.sum().backward()
    assert model.critic_inputs.face.weight.grad.abs().sum() > 0
    assert model.critic_opponents.weight.grad.abs().sum() > 0
    for name, p in model.named_parameters():
        if not name.startswith(("critic", "opponents.value")):
            assert p.grad is None, name
    model.zero_grad(set_to_none=True)
    called = []
    handle = model.critic_encoder.register_forward_hook(
        lambda *args: called.append(True)
    )
    scores = model.action_logits([view])
    handle.remove()
    assert not called
    torch.testing.assert_close(logits, scores)
    (-scores.log_softmax(-1)[0, 0]).backward()
    player = model.opponents.player
    decoder = model.actor_decoder
    for param in (
        model.face.weight,
        player.read.in_proj_weight,
        player.mix.self_attn.in_proj_weight,
        player.past.encode[0].weight,
        decoder.slots,
        decoder.decoder.layers[-1].self_attn.in_proj_weight,
        decoder.decoder.layers[-1].multihead_attn.in_proj_weight,
        model.actions.outcomes.read.in_proj_weight,
        model.opponents.advice.weight,
    ):
        assert param.grad is not None and param.grad.abs().sum() > 0
    for module in (
        model.critic_encoder,
        model.opponents.ready_wait,
        model.opponents.ron,
        model.opponents.points,
    ):
        assert all(p.grad is None for p in module.parameters())
    with torch.no_grad():
        decoder.slots.normal_()
        model.actions.outcomes.project.weight.zero_()
        changed, v2, p2 = model(x, predictions=True)
    assert not torch.allclose(changed, logits)
    torch.testing.assert_close(p2, pred)
    torch.testing.assert_close(value, v2)


@torch.no_grad()
def test_residuals_keep_opponent_and_hand_queries(model):
    player = model.opponents.player
    state, tokens, *_ = model._inputs([Table((), 0).observation])
    for layer in (
        player.read.out_proj,
        player.mix.self_attn.out_proj,
        player.mix.linear2,
    ):
        layer.weight.zero_()
        layer.bias.zero_()
    h = torch.randn(1, len(tokens[0]) + 1, 16)
    moves = torch.zeros((1, 3, h.size(1) - 1), dtype=torch.bool)
    pad = torch.zeros(h.shape[:2], dtype=torch.bool)
    u = player(state, h, moves, pad, torch.zeros(1, 3, 16, 12, dtype=torch.uint8))
    torch.testing.assert_close(u, player.norm(player.position + player.cold)[None])
    decoder = model.actor_decoder
    for block in decoder.decoder.layers:
        for layer in (
            block.self_attn.out_proj,
            block.multihead_attn.out_proj,
            block.linear2,
        ):
            layer.weight.zero_()
            layer.bias.zero_()
    torch.testing.assert_close(decoder(h, pad, u), decoder.decoder.norm(h))


def test_ron_points_only_when_available_and_visible_offer(model):
    t = deal([3, 3, 5, 5, 6, 7, 8, 11, 12, 13, 25, 26, 32], [20], south=READY)
    while t.choices[0].kind == "pass":
        t.play(0)
    o = t.observation
    y = opponents.discard_targets(t.board, o, points=True)
    amount = y[0, 49 + 13]
    assert amount > 0 and y[0, 35 + 13] == 1
    encoded = model.encode(o)
    t.board.players[1].is_temp_furiten = True
    masked = opponents.discard_targets(t.board, o, points=True)
    assert masked[0, 49 + 13] == -1
    np.testing.assert_array_equal(encoded.outcomes, model.encode(o).outcomes)
    z = torch.zeros(1, 3, 63, requires_grad=True)
    opponents.losses(z, [y])["ron_points"].backward()
    assert torch.equal(z.grad[0, :, 49:] != 0, torch.tensor(y[:, 49:] >= 0))
    t.board.players[1].is_temp_furiten = False
    t.play(next(i for i, c in enumerate(o.choices) if c.tiles == (o.hand[-1],)))
    assert t.observation.win.points == amount * 100


def test_format_and_legacy_width(model):
    o = Table((), 0).observation
    assert encode(o).state[88] == 0
    assert encode(replace(o, game_type=169)).state[88] == 1
    old = MahjongPolicy(16, 1, match_format=False)
    assert old.encode(o).state.shape == (88,)
    split = MahjongPolicy(16, 1, architecture="split")
    split(split._inputs([o]))[1].sum().backward()
    assert split.face.weight.grad is None


def test_actual_discard_source_same_face_and_indicators():
    t = deal([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], [1])
    while t.choices[0].kind == "pass":
        t.play(0)
    tile = t.observation.hand[-1]
    copy = next(
        c for c in t.choices if c.tiles[0] // 4 == tile // 4 and c.tiles[0] != tile
    )
    t.play(t.choices.index(copy))
    assert not t.observation.history[-1].drawn
    o = replace(t.observation, round_index=5, honba=2, sticks=3)
    enc = encode(o)
    assert enc.tokens[-1, 7] == 0 and enc.tokens[14, 0] == 2
    np.testing.assert_allclose(enc.state[16:19], [5 / 12, 2 / 5, 3 / 4])


def test_gate_diagnostics_keep_rollout_likelihood_and_block_teacher(model):
    views = [Table((), seed).observation for seed in (0, 13)]
    x = model._inputs(views)
    logits, v, gate = model(x, return_gate=True)
    old, value = model(x)
    torch.testing.assert_close(old, logits)
    torch.testing.assert_close(value, v)
    assert gate.shape == (2, 5)
    assert gate[:, 0].isneginf().all()
    penalty = model.actor_decoder.gate.balance(gate)
    assert torch.isfinite(penalty)
    penalty.backward()
    assert model.actor_decoder.gate.teacher.grad is None
    assert model.actor_decoder.slots.grad.abs().sum() > 0


def test_direct_ablations_do_not_modify_policy(model):
    from experiments.mahjong_decisions import direct_effects

    from .test_open_yaku import pon_offer

    obs = [Table((), 0).observation, pon_offer(31).observation]
    before = model.action_logits(obs)
    effects = direct_effects(model.eval(), obs)
    for metric in ("opponent_cross", "advice", "points", "previous_hands", "outcomes"):
        assert effects[metric]["pon"]["decisions"] == 1
        assert effects[metric]["discard"]["decisions"] == 1
    torch.testing.assert_close(model.action_logits(obs), before)
