"""WK checks for future state labels, supervision boundaries and PRISM."""

from collections import Counter
from types import SimpleNamespace as Row

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import AuxiliaryReplay, Example
from experiments.mahjong_defense import DefenseReview
from experiments.mahjong_parallel import View
from experiments.mahjong_tactics import TacticsReview
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong.safety import face_safety, tile_safety

from .test_action_critic import batch
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy


@pytest.fixture(scope="module")
def wk():
    return policy("WK")


def test_forced_turns_retention_break_recovery_and_end_do_not_cross_hands():
    labels = hf.RoundLabels(turn_forecasts=True)
    timeline = labels.timeline
    timeline.start(Row(players=[Row(waiting_type=()) for _ in range(4)]))

    def move(seat, waits, declared=False, reached=False):
        timeline.advance(seat, waits, declared=declared, reached=reached)
        return tf.STAGES[timeline.stage[seat]]

    assert move(3, (10, 13)) == "first"
    timeline.record(77, 2, True)
    labels.pending = [(77, 2, 32, 9, (), (False, False, False, True))]
    move(2, (4,))  # current discard, not horizon 1
    assert move(3, (13, 10)) == "held"
    assert move(2, (7,)) == "changed"
    assert move(0, (7,), True) == "riichi"
    assert move(0, (7,), reached=True) == "after_riichi"
    assert move(3, ()) == "lost"
    move(2, ())
    assert move(3, (3,)) == "regained"
    supervision = {77: np.full((4, op.SAFE.stop), -1)}
    labels.settle([], 0, supervision)
    assert supervision[77][:, op.TURNS].tolist() == [
        [1, 0, 1],
        [1, 1, 2],
        [2, 2, 2],
        [-1] * 3,
    ]
    assert supervision["forecast", 77].turns == (1, 0, 2)
    assert supervision[77][0, op.STAGE] == tf.STAGES.index("first")
    assert labels.timeline.history == [[], [], [], []]


def test_censoring_loss_never_calls_early_settlement_noten():
    z = torch.zeros(3, tf.WIDTH, requires_grad=True)
    probs = tf.probabilities(z)
    torch.testing.assert_close(probs[0, :, 0], torch.tensor([0.5, 0.25, 0.125]))
    assert (probs[..., 1] == 0.5).all()
    loss = sum(tf.losses(z, torch.tensor([[1, 2, 2], [0, 1, 0], [-1, -1, -1]])))
    loss.backward()
    assert z.grad[0, 1] < 0 and z.grad[0, 2] > 0 and not z.grad[0, 3:].any()
    assert (z.grad[1, 1::2].sign() == torch.tensor([1, -1, 1])).all()
    assert not z.grad[2].any()


def test_own_hand_and_rival_heads_are_detached_and_identical_for_both_towers(wk):
    assert View(wk).turn_forecasts and not wk.opponent_shanten
    seen = {}
    hooks = []
    modules = (
        wk.actor_frontier,
        wk.critic_frontier,
        wk.actor_routes,
        wk.critic_routes,
        wk.actor_decoder.forecast.turn_project,
        wk.critic_forecast.early.turn_project,
    )
    for m in modules:
        hooks.append(
            m.register_forward_pre_hook(lambda mod, args: seen.update({mod: args[0]}))
        )
    x = wk._inputs(batch())
    logit, value, rivals, pred = wk(x, predictions=True, forecast_predictions=True)
    for h in hooks:
        h.remove()
    for a, b in zip(modules[::2], modules[1::2], strict=True):
        torch.testing.assert_close(seen[a], seen[b])
        assert not seen[a].requires_grad and not seen[b].requires_grad
    torch.testing.assert_close(
        seen[wk.actor_routes], op.turn_distribution(rivals).flatten(2)
    )
    assert pred.details.turn_logits.shape == (*pred.active.shape, tf.HORIZON)
    wk.zero_grad(set_to_none=True)
    (logit[:, 0].sum() + value.sum()).backward()
    assert (
        wk.opponents.tiles.routes.weight.grad is None
        and wk.hand_observer.turn_head.weight.grad is None
    )
    assert wk.actor_frontier.weight.grad.abs().sum() > 0


def test_only_selected_action_can_teach_own_turns_and_rare_yaku(wk):
    t = deal(READY, [33])
    obs = wk.encode(t.observation)
    action = next(
        i
        for i, c in enumerate(t.choices)
        if c.kind == "discard" and c.tiles[0] == t.observation.hand[-1]
    )
    _, _, p = wk(wk._inputs([obs]), forecast_predictions=True)
    goals = tuple(int(k == "honitsu") for k in hf.GOALS)
    target = hf.Target(
        (1, 3, 4, 3900, *goals),
        0,
        0,
        (0,) * 34,
        (0,) * 3,
        (0,) * 3,
        opponent_results=((1, *goals),) * 3,
        turns=(1, 1, 2),
    )
    terms = hf.losses(p, [action], [target], rare_yaku_weight=2.0)
    grad = torch.autograd.grad(terms["forecast_turn_ready"], p.details.turn_logits)[0]
    assert grad[0, action, 0] < 0 and grad[0, action, 1] < 0 and grad[0, action, 2] == 0
    grad[0, action] = 0
    assert not grad.any()
    ordinary = hf.losses(p, [action], [target])
    z = p.players.yaku_logits

    def dy(losses):
        return torch.autograd.grad(losses["forecast_opponent_yaku"], z)[0][0, 0, 1:]

    factor = dy(terms) / dy(ordinary)
    assert factor[5] / factor[0] == pytest.approx(2.0)
    assert factor[3] == factor[5]  # weight negatives too
    empty = hf.losses(p, [action], [None], rare_yaku_weight=2.0)
    assert (
        empty["forecast_goal"]
        == empty["forecast_opponent_yaku"]
        == empty["forecast_turn_ready"]
        == 0
    )


def sample(wk):
    t = deal(READY, [33])
    o = t.observation
    y = op.discard_targets(
        t.board,
        o,
        points=True,
        public_players=True,
        calls=True,
        opponent_tiles=True,
        turn_forecasts=True,
        rank_changes=True,
    )
    assert y.shape == wk.opponents.target_shape
    np.testing.assert_array_equal(
        y[:, op.SAFE], np.roll(face_safety(o), -o.seat - 1, axis=0)
    )
    np.testing.assert_array_equal(
        y[:3, op.SAFE][:, np.asarray(o.hand) // 4], tile_safety(o).T
    )
    return Example(wk.encode(o), y, None)


def test_safety_changes_threat_target_only_and_pairs_have_correct_sign(wk):
    y = sample(wk).defense
    y[:, 0] = 1
    y[:, 1:35] = 0
    y[0, 1:3] = 1
    y[0, op.SAFE.start] = 1
    y[3, 2] = 1
    y[3, op.SAFE.start + 1] = 1
    y[:3, op.COUNT_START : op.ROUTE_START] = 0
    y[0, op.COUNT_START] = 1
    y[1, op.COUNT_START + 2] = 1
    original = y.copy()
    counts = torch.zeros((1, 4, 34, 5), requires_grad=True)
    with torch.no_grad():
        counts[:, :, 10, 1:] = -torch.inf
    public = torch.zeros((1, 4, 35), requires_grad=True)
    z = torch.zeros(
        (
            1,
            3,
            op.CALL_START + tf.WIDTH + op.rank_risk.RON_WIDTH + op.discard_calls.SIZE,
        ),
        requires_grad=True,
    )
    parts = op.losses(z, [y], public_logits=public, count_logits=counts)
    wait_grad = torch.autograd.grad(
        parts["wait"] + parts["tenpai"], z, retain_graph=True
    )[0]
    assert wait_grad[0, 0, 0] < 0 and wait_grad[0, 0, 1] > 0 and wait_grad[0, 0, 2] < 0
    gp = torch.autograd.grad(parts["public_wait"], public)[0]
    assert gp[0, 0, 2] > 0 and gp[0, 1, 1] > 0 and gp[0, 1, 2] < 0
    pair = torch.autograd.grad(parts["wait_pair"], z)[0]
    assert pair[0, 0, 1] == 0 and pair[0, 0, 2] < 0 and pair[0, 1, 2] > 0
    g = torch.autograd.grad(parts["holder_pair"], counts)[0]
    assert torch.isfinite(g).all() and not g[0, 0].any() and not g[0, 3].any()
    assert g[0, 1, 0, 1] < 0 and g[0, 2, 0, 1] > 0
    np.testing.assert_array_equal(y, original)


def test_replay_tags_checkpoint_sampling_and_optional_attention():
    p = policy("WK")
    row = sample(p)
    replay = AuxiliaryReplay(8, 33, compact=True)
    for i in range(8):
        row.defense[:3, op.STAGE] = [0, 0, 0] if i else [1, 3, 5]
        row.defense[:3, op.TURNS] = [0, 1, 2]
        replay.add(row)
    prob = replay.probabilities()
    assert prob.sum() == pytest.approx(1) and prob[0] > prob[1]
    replay = AuxiliaryReplay.restore(replay.state_dict())
    np.testing.assert_array_equal(prob, replay.probabilities())
    opt = torch.optim.Adam(p.parameters())
    head = p.opponents.tiles
    attention = head.read.in_proj_weight
    state = attention.detach().clone()

    def train(enable):
        return replay.update(
            p, opt, steps=1, batch=16, aux_weight=0.1, call_weight=0, attention=enable
        )

    result = train(False)
    assert (
        result["stored.wait_changed"] == 1 and result["replay_opponent_turn_ready"] > 0
    )
    torch.testing.assert_close(state, attention)
    actor = p.actor_frontier.weight.detach().clone()
    train(True)
    assert not torch.equal(state, attention)
    torch.testing.assert_close(actor, p.actor_frontier.weight)
    assert p.public_encoder.layers[0].linear1.weight not in opt.state


def test_prism_adds_only_distinct_legal_push_fold_and_declaration_pairs():
    table = Row(turn=0, choices=[Row(kind="discard", tiles=[i * 4]) for i in range(3)])
    obs = Row(
        choices=np.array([[1, 0, 1], [1, 0, 2], [0, 0, 3]]),
        shape=np.array([[0, 0, 1, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 0, 2]]),
        state=np.zeros(8),
        safety=np.zeros((14, 3)),
    )
    obs.state[5] = 1
    obs.safety[1, 0] = 1
    y = np.full(op.TARGET_SHAPE, -1)
    y[0, 0] = 1
    d = DefenseReview(7, 2, contrast=True)
    d.observe(table, obs, 0, (np.zeros(14), 0, 0), {id(obs): y}, Counter())
    assert d.sacrifice(set(), Counter())[0].actions == (0, 1)
    assert not d.sacrifice({id(obs)}, Counter())
    review = TacticsReview(7, 2)
    for i, tag in enumerate(("width", "riichi", "dama")):
        review.offer(tag, tag, table, i, (0, 1))
    roots = review.extra({2}, Counter(), split=True)
    assert {r.obs_id for r in roots} == {0, 1}
