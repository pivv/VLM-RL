from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import Example
from experiments.mahjong_candidate_probe import public_metrics
from experiments.mahjong_decisions import direct_effects
from vlm_rl.envs.mahjong import opponents
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.env import PublicMove
from vlm_rl.envs.mahjong.history import EMPTY, finish_hand
from vlm_rl.envs.mahjong.policy import KINDS, MahjongPolicy, riichi_features

from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, deal, discard_draw


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(937)
        return MahjongPolicy(
            16,
            3,
            architecture="public_players",
            opponent_aux=True,
            opponent_history=True,
            opponent_points=True,
            structured_aux=True,
            strategy_slots=4,
            hand_shape=True,
            action_tokens=True,
            yaku_features=True,
        )


def test_public_observer_cannot_see_hand_or_private_offers(model):
    # Same indicators and score, two different real concealed hands.
    a = deal(READY, [33]).observation
    b = deal(list(range(13)), [17]).observation
    x = model._inputs([a, b])
    assert not torch.equal(x[0][0, 20:88], x[0][1, 20:88])
    x[3][1] = KINDS.index("pon")
    seen = []
    hook = model.actor_decoder.register_forward_pre_hook(
        lambda module, args: seen.append(args[2])
    )
    logits, value, defense, public = model(x, predictions=True, public_predictions=True)
    hook.remove()
    assert public.shape == (2, 4, 35) and defense.shape == (2, 3, 63)
    assert seen[0].shape == (2, 4, 16)
    torch.testing.assert_close(public[0], public[1], rtol=0, atol=0)
    torch.testing.assert_close(seen[0][0, 0], seen[0][1, 0], rtol=0, atol=0)
    assert not torch.allclose(seen[0][0, 1:], seen[0][1, 1:])
    assert not torch.allclose(defense[0, :, :35], defense[1, :, :35])
    assert torch.isfinite(value).all() and torch.isfinite(logits[:, 0]).all()


def test_public_events_and_history_change_self_prediction_but_padding_does_not(model):
    ob = deal(READY, [33]).observation
    event = PublicMove(ob.seat, "discard", (32,), True)
    last = replace(ob, previous=finish_hand(EMPTY, (event,)))
    assert model.encode(last).previous[:, 0, 0].tolist() == [1, 0, 0, 0]
    x = model._inputs([ob, last, replace(ob, history=(event,))])
    seen = []
    hook = model.opponents.player.read.register_forward_pre_hook(
        lambda module, args: seen.append(args[1].size(1))
    )
    pred = model(x, public_predictions=True)[2]
    hook.remove()
    assert seen == [1 + x[1].size(1) - PAD_HAND]
    assert not torch.allclose(pred[0, 0], pred[1, 0])
    assert not torch.allclose(pred[0, 0], pred[2, 0])
    single = model(model._inputs([ob]), public_predictions=True)[2]
    torch.testing.assert_close(pred[0], single[0], atol=2e-6, rtol=1e-5)


def test_self_label_before_draw_no_ron_and_no_label_right_after_pon():
    for draw in (33, 29):
        t = deal(READY, [draw])
        row = opponents.discard_targets(t.board, t.observation, public_players=True)
        np.testing.assert_equal(
            row[:3], opponents.discard_targets(t.board, t.observation)
        )
        assert np.flatnonzero(row[3, :35]).tolist() == [0, 21]
        assert (row[3, 35:] == -1).all()
    t = pon_offer(31)
    t.play(1)
    assert not t.observation.drawn
    row = opponents.discard_targets(t.board, t.observation, public_players=True)
    assert (row[3] == -1).all()
    row[:3] = 0
    assert Example(None, row, None).stratum() == "other"


def test_holding_three_fives_does_not_prevent_ron_on_a_sequence():
    east = [4, 4, 4, 0, 6, 8, 10, 13, 15, 18, 23, 26, 30]
    # South has the East triplet for yaku and 34m waiting on 2m or 5m.
    south = [27, 27, 27, 9, 10, 11, 18, 19, 20, 2, 3, 31, 31]
    t = deal(east, [32], south)
    row = opponents.discard_targets(
        t.board, t.observation, points=True, public_players=True
    )
    assert row[0, 1 + 4] == 1
    at = [i for i, tile in enumerate(t.observation.hand) if tile // 4 == 4]
    assert len(at) == 3
    assert any(row[0, 35 + i] == 1 and row[0, 49 + i] > 0 for i in at)


def test_public_ablations_keep_original_actor_intact(model):
    views = [deal(READY, [33]).observation, pon_offer(31).observation]
    original = model.action_logits(views)
    results = direct_effects(model.eval(), views)
    for name in ("public_self", "hand_correction"):
        assert results[name]["discard"]["decisions"] == 1
        assert results[name]["pon"]["decisions"] == 1
    torch.testing.assert_close(original, model.action_logits(views))


def test_losses_align_self_first_and_keep_masked_labels_out():
    labels = np.full((4, 49), -1, dtype=np.int8)
    labels[:, 0] = [0, 0, 1, 1]
    labels[3, 21] = 1
    public = torch.zeros(1, 4, 35, requires_grad=True)
    defense = torch.zeros(1, 3, 49, requires_grad=True)
    parts = opponents.losses(defense, [labels], public_logits=public)
    sum(parts.values()).backward()
    assert torch.sign(public.grad[0, :, 0]).tolist() == [-1, 1, 1, -1]
    assert public.grad[..., 1:].count_nonzero() == 1 and public.grad[0, 0, 21] < 0
    assert torch.sign(defense.grad[0, :, 0]).tolist() == [1, 1, -1]
    assert defense.grad[..., 1:].count_nonzero() == 0


def test_actor_can_use_self_and_correction_but_critic_cannot_update_them(model):
    x = model._inputs([deal(READY, [33]).observation])
    seen = []
    hook = model.actor_decoder.register_forward_pre_hook(
        lambda module, args: seen.append(args[2])
    )
    logits, value, public = model(x, public_predictions=True)
    hook.remove()
    seen[0].retain_grad()
    value.sum().backward(retain_graph=True)
    assert seen[0].grad is None and model.public_state.weight.grad is None
    model.zero_grad(set_to_none=True)
    public.sum().backward(retain_graph=True)
    assert model.public_state.weight.grad.abs().sum() > 0
    assert model.state.weight.grad is None
    assert model.opponents.correction.face.weight.grad is None
    model.zero_grad(set_to_none=True)
    (-logits.log_softmax(-1)[0, 0]).backward()
    assert seen[0].grad[0, 0].abs().sum() > 0
    assert model.opponents.correction.counts.weight.grad.abs().sum() > 0
    assert model.opponents.correction.face.weight.grad.abs().sum() > 0


def test_public_players_without_optional_inputs():
    p = MahjongPolicy(16, 2, architecture="public_players", opponent_aux=True)
    ob = pon_offer(31).observation
    logits, _, private, public = p(
        p._inputs([ob]), predictions=True, public_predictions=True
    )
    assert private.shape == (1, 3, 49) and public.shape == (1, 4, 35)
    torch.testing.assert_close(logits, p.action_logits([ob]))


def test_probe_compares_only_matched_opponents_and_nonmasked_self():
    labels = np.zeros((4, 35), np.int8)
    labels[0, [0, 21]] = 1
    labels[2:] = -1
    public = np.zeros((4, 35), np.float32)
    public[1, 0] = -1
    corrected = np.zeros((3, 35), np.float32)
    corrected[0, [0, 21]] = 1
    result = public_metrics([(labels, public, corrected)])
    assert result["self_pre_draw"]["candidates"] == 0
    before, after = result["opponents_public"], result["opponents_corrected"]
    assert before["candidates"] == after["candidates"] == 2
    assert before["auc"] == 0 and after["auc"] == 1
    assert after["wait_top5_any"] == 1


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
def test_riichi_elapsed_turns_and_payment_match_the_same_ron(rules):
    # East declares on turn two. South keeps the same 3s, East's only wait.
    east = [0, 1, 2, 6, 7, 8, 10, 11, 12, 18, 19, 17, 17]
    south = [0, 1, 3, 5, 7, 8, 13, 15, 16, 20, 22, 25, 29]
    t = deal(east, [33, 32, 30, 29, 31, 32, 30, 29, 33, 32, 26], south, rules=rules)
    for seat in range(4):
        discard_draw(t, seat)
    discard_draw(t, 0, "riichi")
    for elapsed, payment in enumerate([3900, 2000]):
        if elapsed:
            for seat in (1, 2, 3, 0):
                discard_draw(t, seat)
        while t.choices[0].kind == "pass":
            t.play(0)
        assert t.turn == 1
        ob = t.observation
        status = riichi_features(ob)
        assert status[3].tolist() == [0, 1 - elapsed, elapsed]
        assert not status[:3].any()
        tile = next(i for i, x in enumerate(ob.hand) if x // 4 == 20)
        y = opponents.discard_targets(t.board, ob, points=True, public_players=True)
        assert 100 * y[2, opponents.SCORE_START + tile] == payment


@pytest.mark.parametrize("rules", ["tenhou", "majsoul"])
def test_pon_cancels_ippatsu_before_first_turn_without_canceling_double_riichi(rules):
    south = [33, 33, 0, 1, 2, 12, 13, 14, 23, 24, 29, 29, 8]
    t = deal(READY, [33, 26, 15], south, rules=rules)
    discard_draw(t, 0, "riichi")
    assert t.turn == 1 and t.choices[1].kind == "pon"
    assert riichi_features(t.observation)[3].tolist() == [1, 1, 0]
    t.play(1)
    assert riichi_features(t.observation)[3].tolist() == [1, 0, 0]


def test_riichi_features_enter_player_queries_and_actor_without_changing_shared_init():
    def build(architecture):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1222)
            return MahjongPolicy(
                16,
                3,
                architecture=architecture,
                opponent_aux=True,
                opponent_points=True,
                strategy_slots=4,
            )

    base = build("public_players")
    p = build("public_players_riichi")
    for key, tensor in base.state_dict().items():
        assert torch.equal(p.state_dict()[key], tensor), key
    t = deal(READY, [33, 32, 30])
    discard_draw(t, 0, "riichi")
    while t.choices[0].kind == "pass":
        t.play(0)
    ob = t.observation
    item = p.encode(ob)
    assert item.riichi[3].tolist() == [1, 1, 0]
    assert item.state[7] == item.state[11] == 1
    # Flip ippatsu alone, holding every other input (including history) fixed.
    off = item.riichi.copy()
    off[3, 1] = 0
    with pytest.raises(ValueError, match="riichi_context"):
        p._inputs([base.encode(ob)])
    memory, advice = [], []
    a = p.actor_decoder.register_forward_pre_hook(
        lambda m, args: memory.append(args[2])
    )
    b = p.opponents.advice.register_forward_pre_hook(
        lambda m, args: advice.append(args[0])
    )
    logits, _, defense, public = p(
        p._inputs([item, replace(item, riichi=off)]),
        predictions=True,
        public_predictions=True,
    )
    a.remove()
    b.remove()
    assert memory[0].shape == (2, 4, 16) and memory[0].requires_grad
    assert advice[0].shape == (2, 14, 15) and not advice[0].requires_grad
    for x in (memory[0], advice[0], public, defense, logits):
        assert not torch.allclose(x[0], x[1])
    (-logits.log_softmax(-1)[0, 0]).backward()
    assert p.opponents.player.riichi.weight.grad[:, 1].abs().sum() > 0
    assert p.opponents.ready_wait.weight.grad is None
    assert p.opponents.points[-1].weight.grad is None
