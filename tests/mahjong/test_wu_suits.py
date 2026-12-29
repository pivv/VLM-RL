"""WU physical labels survive decision-local permutations and preview reuse."""

from dataclasses import replace
from itertools import permutations

import pytest
import torch

from experiments import mahjong_ppo as ppo
from experiments.mahjong_mixed import policy_from_config
from vlm_rl.envs.mahjong import wu_suits
from vlm_rl.envs.mahjong.env import PublicMove

from .test_grouped_responses import chi_table
from .test_riichi_kan import deal
from .test_wu_ftt import setup
from .test_wu_scale import build


def test_cached_views_for_all_suit_orders_and_red_codes():
    order = torch.tensor(list(permutations(range(3)))).repeat(2, 1)
    with torch.inference_mode():
        wu_suits.View(order[:1])
    view = wu_suits.View(order)
    inverse = order.argsort(1)
    torch.testing.assert_close(view.inverse, inverse)
    torch.testing.assert_close(view.faces, wu_suits.face_ids(order))
    torch.testing.assert_close(view.back, wu_suits.face_ids(inverse))
    codes = torch.arange(69).expand(len(order), -1)
    restored = wu_suits.View(inverse).codes(view.codes(codes))
    assert torch.equal(restored, codes)
    assert torch.equal(
        view.green.squeeze(-1).bool(),
        torch.isin(view.faces, torch.tensor((19, 20, 21, 23, 25, 32))),
    )
    assert wu_suits.View(order[:0]).lookup.shape == (0, 69)


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(287)
        return policy_from_config(
            ppo.training_config(build(setup("--ftt-model")))
        ).eval()


def rename(obs, perm):
    def ids(tiles):
        return tuple(36 * perm[t // 36] + t % 36 if t < 108 else t for t in tiles)

    return replace(
        obs,
        hand=ids(obs.hand),
        indicators=ids(obs.indicators),
        history=tuple(replace(m, tiles=ids(m.tiles)) for m in obs.history),
        choices=tuple(replace(c, tiles=ids(c.tiles)) for c in obs.choices),
        seats=tuple(
            replace(
                p,
                discards=ids(p.discards),
                melds=tuple((*m[:-1], ids(m[-1])) for m in p.melds),
            )
            for p in obs.seats
        ),
    )


def sample():
    t = deal([0, 1, 2, 3, 4, 5, 9, 10, 11, 18, 19, 31, 31], [13])
    # All suits seen publicly, in a different order from our hand.
    obs = t.observation
    history = tuple(
        PublicMove(i, "discard", (tile,)) for i, tile in enumerate([92, 59, 26, 97])
    )
    seats = tuple(
        replace(p, discards=m.tiles, called=(False,), reach_discards=(False,))
        for p, m in zip(obs.seats, history, strict=True)
    )
    return replace(obs, history=history, seats=seats)


def test_mapping_red_green_honors_padding_and_draws():
    order = torch.tensor(list(permutations(range(3))))
    view = wu_suits.View(order)
    back = wu_suits.View(view.inverse)
    ids = torch.arange(69).repeat(6, 1)
    assert torch.equal(back.codes(view.codes(ids)), ids)
    assert torch.equal(view.codes(ids)[:, 28:35], ids[:, 28:35])
    for i in range(6):
        assert view.faces[i][view.green[i, :, 0].bool()].tolist() == [
            19,
            20,
            21,
            23,
            25,
            32,
        ]
        assert view.codes(ids)[i, 39] == 39 + 9 * order[i].tolist().index(0)
    plan = torch.zeros(6, 2, 34, 4, dtype=torch.int16)
    plan[:, 0, 9, 0] = 1 << 7
    plan[:, 1, 9] = torch.tensor([120, 320, 3, 65])
    normal = view.plans(plan)
    for i in range(6):
        suit = order[i].tolist().index(1)
        assert normal[i, 0, 9 * suit, 0] == 1 << (5 + 2 * suit)
        assert normal[i, 1, 9 * suit, 0] == 120
    assert torch.equal(back.plans(normal), plan)


def test_physical_outputs_and_backprop(model):
    obs = sample()
    inputs = model._inputs([obs, rename(obs, (1, 0, 2))])
    state, t = inputs[:2]
    public = wu_suits.public_order(t)
    assert public.tolist() == [[2, 1, 0], [2, 0, 1]]
    assert wu_suits.hand_order(state, t, public).tolist() == [[0, 1, 2], [1, 0, 2]]
    oracle = torch.zeros(2, 4, 78, dtype=torch.uint8)
    oracle[0, 1, :3] = torch.tensor([39, 6, 17])
    oracle[1, 1, :3] = torch.tensor([48, 15, 8])
    oracle[0, 1, 16 + 1] = oracle[1, 1, 16 + 10] = 3
    out = model(
        (*inputs, oracle),
        action_values=True,
        vector_q=True,
        predictions=True,
        public_predictions=True,
        count_predictions=True,
        wait_predictions=True,
        forecast_predictions=True,
    )
    act, value, extra, public, counts, wait, forecast, q = out
    idx = [*range(9, 18), *range(9), *range(18, 34)]
    for x in (public, extra):
        torch.testing.assert_close(x[0, :, 1:35], x[1, :, 1:35][:, idx])
    torch.testing.assert_close(extra[0, :, 35:], extra[1, :, 35:])
    torch.testing.assert_close(counts[0], counts[1, :, idx])
    torch.testing.assert_close(
        wait.ron_prices[0], wait.ron_prices[1, :, idx + [35, 34, 36]]
    )
    torch.testing.assert_close(wait.ron_codes, t[:, :14, 1])
    torch.testing.assert_close(wait.later_calls[0], wait.later_calls[1, :, idx])
    players = forecast.players
    torch.testing.assert_close(players.discards[0], players.discards[1, :, idx + [34]])
    torch.testing.assert_close(
        players.meld.flush[0], players.meld.flush[1, :, [0, 1, 3, 2, 4]]
    )
    torch.testing.assert_close(
        players.meld.pattern[0], players.meld.pattern[1, :, [*range(17), 18, 17, 19]]
    )
    for x in (act, value, q):
        torch.testing.assert_close(x[0], x[1])
    (
        act.softmax(-1).square().sum() + q.square().mean() + extra.square().mean()
    ).backward()
    for tower in (model.actor_table, model.critic_table, model.opponents.tiles):
        assert tower.green.weight.grad.abs().sum() > 0


def test_joint_rollin_preserves_actor_critic_and_supervised_gradients(model):
    from experiments.mahjong_wu_joint import training_forward

    live = (
        *model._inputs([sample(), sample()]),
        torch.zeros(2, 4, 78, dtype=torch.uint8),
    )
    rollin = model._inputs([chi_table().observation])
    assert live[2].size(1) != rollin[2].size(1)
    flags = {
        "action_values": True,
        "vector_q": True,
        "predictions": True,
        "public_predictions": True,
        "count_predictions": True,
        "wait_predictions": True,
        "forecast_predictions": True,
    }

    def run(joint):
        model.zero_grad(set_to_none=True)
        if joint:
            heads, extra = training_forward(model, live, rollin, **flags)
        else:
            heads = model(live, **flags)
            extra = model(rollin, actor_only=True)[0]
        act, value, pred, public, counts, wait, forecast, q = heads
        signals = (
            act.softmax(-1),
            value,
            pred.sigmoid(),
            public,
            counts.exp(),
            wait.ron_prices,
            forecast.players.discards,
            q,
            extra.softmax(-1),
        )
        sum(x.square().mean() for x in signals).backward()
        return (
            tuple(x.detach() for x in signals),
            {
                name: p.grad
                for name, p in model.named_parameters()
                if p.grad is not None
            },
        )

    separate = run(False)
    joined = run(True)
    torch.testing.assert_close(joined, separate, rtol=1e-4, atol=1e-5)
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def test_public_view_independent_of_private_suit_order(model):
    obs = sample()
    second = rename(obs, (1, 0, 2))
    other = replace(obs, hand=second.hand, choices=second.choices)
    inp = model._inputs([obs, other])
    output = model(inp, actor_only=True, public_predictions=True, wait_predictions=True)
    torch.testing.assert_close(output[2][0], output[2][1])
    torch.testing.assert_close(output[3].joint[0, 0], output[3].joint[1, 0])
    table = chi_table()
    table.play(3)
    obs = table.observation
    inp = model._inputs([obs, rename(obs, (1, 0, 2))])
    result = model(inp, actor_only=True, forecast_predictions=True)
    torch.testing.assert_close(result[0][0], result[0][1])


@torch.no_grad()
def test_all_suit_orders_except_green_signal(model):
    # Isolate the intentionally asymmetric green feature. PRISM branches
    # share the Actor pass, with a shorter live prefix for the Critic.
    from copy import deepcopy

    net = deepcopy(model)
    for tower in (net.actor_table, net.critic_table, net.opponents.tiles):
        tower.green.weight.zero_()
    obs = sample()
    inp = net._inputs([rename(obs, p) for p in permutations(range(3))])
    oracle = torch.zeros(6, 4, 78, dtype=torch.uint8)
    act, value, forecast, q = net(
        (*inp, oracle), action_values=True, vector_q=True, forecast_predictions=True
    )
    meld = forecast.players.meld
    for i, perm in enumerate(permutations(range(3))):
        # Flush occurrence and purity are scalars, the final three logits
        # must address the physical suit in the supervision for this hand.
        torch.testing.assert_close(
            meld.flush[0], meld.flush[i, :, [0, 1, *(2 + s for s in perm)]]
        )
        torch.testing.assert_close(
            meld.pattern[0, :, 17:], meld.pattern[i, :, [17 + s for s in perm]]
        )
    for x in (act, value, q):
        torch.testing.assert_close(x, x[:1].expand_as(x))
    short = net(
        (*inp, oracle[:2]), action_values=True, vector_q=True, _wu_critic_rows=2
    )
    for x, y in zip(short, (act, value, q), strict=True):
        torch.testing.assert_close(x, y[: len(x)])


def test_expanded_tile_path_matches_four_face_lookup(model, monkeypatch):
    from vlm_rl.envs.mahjong import opponent_tiles, opponents, response_decoder

    from .test_riichi_kan import added_kan

    chi = chi_table()
    chi.play(3)
    kan = added_kan()
    kan.play(1)
    inputs = model._inputs([sample(), chi.observation, kan.observation])
    tokens = inputs[1]
    assert not tokens[..., 2:5].any()
    assert response_decoder.token_faces(tokens).size(-1) == 1
    # Legacy encoders retain their entire chi/pon/kan in a single row.
    legacy = torch.tensor([[[6, 3, 4, 39, 5, 0, 1, 2, 3]]])
    assert response_decoder.token_faces(legacy).tolist() == [[[3, 4, 39, 5]]]
    oracle = torch.zeros(3, 4, 78, dtype=torch.uint8)

    def run():
        model.zero_grad(set_to_none=True)
        act, value, pred, public, q = model(
            (*inputs, oracle),
            action_values=True,
            vector_q=True,
            predictions=True,
            public_predictions=True,
        )
        signals = act.softmax(-1), value, pred.sigmoid(), public, q
        sum(x.square().mean() for x in signals).backward()
        return tuple(x.detach() for x in signals), {
            name: p.grad for name, p in model.named_parameters() if p.grad is not None
        }

    fast = run()
    for module in (response_decoder, opponent_tiles, opponents, wu_suits):
        monkeypatch.setattr(module, "token_faces", lambda t: t[..., 1:5])
    torch.testing.assert_close(fast, run(), atol=0, rtol=0)
    model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("events", [None, (0.01, 0.05, 0.02, 1222)])
def test_separate_rollin_needs_no_reader_gradients(model, monkeypatch, events):
    from copy import deepcopy

    from vlm_rl.envs.mahjong import event_forecast, wu_rollin

    actor = deepcopy(model).train()
    event_forecast.configure(actor, events)
    inputs = actor._inputs([sample(), chi_table().observation])
    with torch.no_grad():
        logits = actor(inputs, actor_only=True)[0]
        actions = logits.argmax(1)
        old = logits.log_softmax(1).gather(1, actions[:, None]).flatten()
    source = (None, actions, old, torch.tensor([1.4, -0.6]))

    def run(enabled):
        monkeypatch.setenv("WU_ROLLIN_NO_READER_GRAD", str(int(enabled)))
        actor.zero_grad(set_to_none=True)
        saved = []

        def keep(x):
            saved.append(x.numel() * x.element_size())
            return x

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda x: x):
            loss = wu_rollin.accumulate(
                [(torch.arange(2), inputs), None], source, actor, 0.2, 0.5
            )
        grads = {k: p.grad for k, p in actor.named_parameters() if p.grad is not None}
        assert "opponents.advice.weight" in grads
        assert "opponents.calls.project.weight" in grads
        return (loss, grads), sum(saved)

    before, full = run(False)
    after, short = run(True)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert short < full
