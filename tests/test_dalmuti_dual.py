from dataclasses import replace

import pytest
import torch

from experiments.dalmuti_ab_probe import extract
from experiments.dalmuti_attention import MAX_HAND
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_dual import MAX_PLAYERS, DualHandPolicy, features
from experiments.dalmuti_goal_eval import load
from vlm_rl.envs.dalmuti import (
    DECLARE,
    DECLINE,
    PASS,
    Action,
    DalmutiGame,
    Event,
    plays,
)


@pytest.fixture(scope="module", autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def opening(n=4):
    game = DalmutiGame(n, seed=173)
    while game.choices[0].kind != "play":
        game.play(0)
    return game.observe(game.turn)


def test_public_counts_are_independent_of_card_ownership_and_event_order():
    a = opening()
    events = (Event(1, Action("play", (9, 9))), Event(2, Action("play", (6,))))
    a = replace(a, history=events)
    b = replace(
        a,
        history=events[::-1],
        hand=(7, 7, 8),
        received=(7,),
        given=(8,),
        choices=plays((7, 7, 8), ()),
    )
    board, players, hand = features(a)
    other, seats, cards = features(b)
    assert board == other and players == seats and hand != cards
    assert cards[0] == cards[1]
    assert features(replace(a, history=()))[0] != board
    assert features(
        replace(a, history=tuple(replace(e, player=0) for e in events))
    ) == features(a)


def test_separate_global_player_and_hand_paths_and_gradient_ownership():
    torch.manual_seed(201)
    m = DualHandPolicy(width=16)
    inputs = m._inputs([opening(4), opening(8)])
    seen = {}

    def capture(key):
        def hook(module, args):
            seen[key] = args

        return hook

    t = m.towers
    m.player.film.register_forward_pre_hook(capture("player_film"))
    t.state_blocks[0].register_forward_pre_hook(capture("state"))
    t.actor_blocks[0].register_forward_pre_hook(capture("actor"))
    t.actor_blocks[0].film.register_forward_pre_hook(capture("actor_film"))
    t.actor_blocks[0].cross.register_forward_pre_hook(capture("actor_cross"))
    actor, critic, gates = m.representations(inputs)
    c = m.global_context(inputs)
    assert c.shape == actor.shape == (2, 16)
    assert gates.shape == (2, 8)
    torch.testing.assert_close(critic[:, :16], c)
    torch.testing.assert_close(seen["player_film"][1], c)
    torch.testing.assert_close(seen["actor"][2], c)
    assert seen["state"][0].data_ptr() == seen["actor"][0].data_ptr()
    assert seen["actor_cross"][1].data_ptr() == seen["state"][3].data_ptr()
    assert seen["actor_cross"][1][0, 4:].count_nonzero() == 0
    basis = t.slots + t.update(t.slots)
    torch.testing.assert_close(seen["actor_film"][1], gates @ basis)

    m.critic(critic).sum().backward()
    assert m.public[0].weight.grad.norm() > 0
    assert m.player.film.affine.weight.grad.norm() > 0
    assert t.state_blocks[0].cross.in_proj_weight.grad.norm() > 0
    assert t.slots.grad is None
    for module in (t.gate, t.read, t.update, t.actor_blocks, m.actor):
        assert all(p.grad is None for p in module.parameters())
    m.zero_grad()
    logits, _ = m(inputs)
    (-logits[:, 0].mean()).backward()
    assert m.critic.weight.grad is None
    assert t.slots.grad.norm() > 0 and t.gate[-2].weight.grad.norm() > 0
    for block in t.actor_blocks:
        assert block.film.affine.weight.grad.norm() > 0
        assert block.context[0].weight.grad[:, 16:].norm() > 0
        assert block.cross.in_proj_weight.grad.norm() > 0


@pytest.mark.parametrize("context", ["split", "ab"])
@torch.inference_mode()
def test_player_perturbation_padding_and_hand_permutation(context):
    m = DualHandPolicy(width=16, context=context).eval()
    obs = [opening(4), opening(8)]
    x = m._inputs(obs)
    logits, value = m(x)
    players = x.players.clone()
    players[0, 4:, 1:] += 50
    other = x._replace(players=players)
    torch.testing.assert_close(m(other), (logits, value))
    players[0, 1, 4] += 0.2
    torch.testing.assert_close(m.global_context(x), m.global_context(other))
    assert not torch.equal(m.encode(x)[0], m.encode(other)[0])
    assert not torch.equal(m.representations(x)[0][0], m.representations(other)[0][0])
    for i, o in enumerate(obs):
        z, v = m(m._inputs([replace(o, hand=o.hand[::-1], choices=o.choices[::-1])]))
        torch.testing.assert_close(z[0].flip(0), logits[i, : len(o.choices)])
        torch.testing.assert_close(v[0], value[i])
        assert logits[i, len(o.choices) :].isneginf().all()


def test_invalid_loss_uses_raw_probability_and_behavior_stays_legal():
    m = DualHandPolicy(width=16, layers=1)
    o = opening()
    obs = [
        replace(o, hand=(1,), choices=plays((1,), ())),
        replace(o, hand=(5,), table=(1,), last_player=o.order[-1], choices=(PASS,)),
        replace(o, choices=(DECLINE, DECLARE)),
        replace(o, choices=(Action("tax", (6,)), Action("tax", (7,)))),
        replace(o, choices=(Action("tax", (7, 7)),)),
    ]
    for head in (m.conditional.heads, m.setup):
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
    inputs = m._inputs(obs)
    # Legal policy is forced on rows 0 and 1. The raw tree can still choose
    # pass/play, 13 ranks, and sizes 1, 2, 3 for the single natural 1.
    expected = torch.tensor([1 / 78, 0.5, 1, 2 / 13, 1 / 90])
    torch.testing.assert_close(m.legal_log_mass(inputs).exp(), expected)
    logits, _ = m(inputs)
    torch.testing.assert_close(logits.softmax(1)[:2, 0], torch.ones(2))
    loss = m.invalid_loss(obs)
    torch.testing.assert_close(loss, -expected.log().mean())
    loss.backward()
    assert m.critic.weight.grad is None
    assert m.conditional.heads.bias.grad.norm() > 0 and m.setup.bias.grad.norm() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize(
    "context,coef", [("concat", 0), ("split", 0), ("split", 0.01), ("ab", 0)]
)
def test_dual_ppo_round_trip(context, coef, tmp_path):
    torch.manual_seed(202)
    m = DualHandPolicy(context=context, width=16, layers=1).eval()
    paths = collect(m, 201, 2, skip_passes=True)
    obs = [r.steps[0].obs for r in paths]
    before = m.towers.slots.detach().clone()
    update_policy(
        m, torch.optim.Adam(m.parameters(), lr=3e-4), paths, 1, invalid_coef=coef
    )
    assert not torch.equal(before, m.towers.slots)
    path = tmp_path / "dual.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, path)
    restored = load(path)
    torch.testing.assert_close(
        restored(restored._inputs(obs)), m(m._inputs(obs)), atol=0, rtol=0
    )


def test_ab_strategy_enters_after_first_layer_and_only_trains_with_actor():
    torch.manual_seed(203)
    m = DualHandPolicy(context="ab", width=16)
    x = m._inputs([opening(4), opening(8)])
    t = m.towers
    seen = {}

    def capture(name):
        def hook(module, args, output):
            seen[name] = (args, output)

        return hook

    for key, module in (
        ("first", t.first),
        ("read", t.read),
        ("actor", t.actor_blocks[0]),
        ("critic", t.critic_blocks[0]),
    ):
        module.register_forward_hook(capture(key))
    a, b, gates = m.representations(x)
    assert a.shape == b.shape == (2, 16)
    assert len(t.actor_blocks) == len(t.critic_blocks) == 2
    tokens, _ = m.state_tokens(x)
    torch.testing.assert_close(seen["first"][0][0], tokens)
    torch.testing.assert_close(seen["critic"][0][0], tokens)
    q, k, v = seen["read"][0]
    assert q.shape == (2, 8, 16)
    torch.testing.assert_close(
        q, t.query_norm(t.slots + t.update(t.slots)).expand_as(q)
    )
    torch.testing.assert_close(k, t.state_norm(seen["first"][1]))
    torch.testing.assert_close(v, k)
    actor_input = seen["actor"][0][0]
    torch.testing.assert_close(actor_input[:, 1:], seen["first"][1])
    torch.testing.assert_close(actor_input[:, 0], (gates[..., None] * q).sum(1))
    m.critic(b).sum().backward()
    assert t.slots.grad is None
    for module in (t.first, t.read, t.gate, t.update, t.actor_blocks):
        assert all(p.grad is None for p in module.parameters())
    assert t.critic_blocks[0].self_attn.in_proj_weight.grad.norm() > 0
    m.zero_grad()
    logits, _ = m(x)
    (-logits[:, 0].mean()).backward()
    assert all(p.grad is None for p in t.critic_blocks.parameters())
    assert m.critic.weight.grad is None
    assert t.slots.grad.norm() > 0 and t.gate[-2].weight.grad.norm() > 0
    assert t.read.in_proj_weight.grad.norm() > 0
    assert m.relative_seat.grad.norm() > 0


@torch.inference_mode()
def test_ab_relative_positions_follow_turn_order_without_absolute_seat_ids():
    m = DualHandPolicy(context="ab", width=16).eval()
    o = replace(
        opening(),
        seat=1,
        order=(2, 0, 1, 3),
        sizes=(7, 8, 0, 9),
        trick_leader=3,
        last_player=2,
        finished=(2,),
    )
    # Permute the underlying player IDs without changing play order or roles.
    other = replace(
        o,
        seat=2,
        order=(1, 3, 2, 0),
        sizes=o.sizes[::-1],
        scores=o.scores[::-1],
        trick_leader=0,
        last_player=1,
        finished=(1,),
    )
    x = m._inputs([o, other])
    assert x.players[0, :4, 4].tolist() == pytest.approx(
        [n / MAX_HAND for n in (8, 9, 0, 7)]
    )
    tokens, mask = m.state_tokens(x)
    assert mask[0, :10].tolist() == [False] * 6 + [True] * 4
    torch.testing.assert_close(tokens[0], tokens[1])
    # Swap two relative seat embeddings, keeping all other features fixed.
    m.relative_seat[[1, 3]] = m.relative_seat[[3, 1]]
    changed, _ = m.state_tokens(x)
    assert (tokens != changed).any(-1)[0].nonzero().flatten().tolist() == [3, 5]


@torch.inference_mode()
def test_ab_duplicates_have_equal_tokens_and_explicit_counts_without_copy_ids():
    m = DualHandPolicy(context="ab", width=16).eval()
    o = opening()
    hand = (12, 7, 12, 13, 12, 13)
    shuffled = (13, 12, 12, 7, 13, 12)
    base = replace(o, hand=hand, choices=plays(hand, ()), given=(), received=())
    x = m._inputs([base, replace(base, hand=shuffled)])
    tokens, _ = m.state_tokens(x)
    start = 2 + MAX_PLAYERS
    cards = tokens[:, start:]
    torch.testing.assert_close(cards[0, 0], cards[0, 2])
    torch.testing.assert_close(cards[0, 0], cards[0, 4])
    torch.testing.assert_close(cards[0, 3], cards[0, 5])
    assert x.hand[0, :, 1].tolist() == pytest.approx(
        [n / 12 for n in (3, 1, 3, 2, 3, 2)]
    )
    for result in (*m.representations(x), *m(x)):
        torch.testing.assert_close(result[0], result[1])

    # Only the count token and the copies of rank 12 see another public 12.
    event = Event(1, Action("play", (12,)))
    y = m._inputs([base, replace(base, history=base.history + (event,))])
    changed, _ = m.state_tokens(y)
    different = ~torch.isclose(changed[0], changed[1], atol=1e-6).all(-1)
    assert different.nonzero().flatten().tolist() == [
        1,
        start,
        start + 2,
        start + 4,
    ]


@torch.inference_mode()
def test_ab_can_distinguish_quantities_with_same_hand_length_and_legal_actions():
    torch.manual_seed(218)
    m = DualHandPolicy(context="ab", width=16).eval()
    o = opening()
    # Neither 11 nor 12 can answer a single 9. Keep the legal tree fixed.
    base = replace(o, table=(9,), last_player=o.order[-1], given=(), received=())
    hands = [(7, 11, 12, 12, 12, 12), (7, 12, 12, 12, 12, 12)]
    obs = [replace(base, hand=h, choices=plays(h, base.table)) for h in hands]
    assert obs[0].choices == obs[1].choices
    out = extract(m, obs)
    assert out["copies"].tolist() == [4, 5]
    for key in ("first_card", "actor", "critic", "gates"):
        assert not torch.allclose(out[key][0], out[key][1])
    actor, critic, gates = m.representations(m._inputs(obs))
    torch.testing.assert_close(m.actor[0](actor), out["actor"])
    torch.testing.assert_close(critic, out["critic"])
    torch.testing.assert_close(gates, out["gates"])
