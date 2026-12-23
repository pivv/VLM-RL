from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti import load_policy
from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_count_probe import activations
from experiments.dalmuti_groups import group_batch
from experiments.dalmuti_league import League
from experiments.dalmuti_rank_eval import evaluation_paths
from vlm_rl.envs.dalmuti import (
    DECLARE,
    DECLINE,
    JESTER,
    PASS,
    Action,
    DalmutiGame,
    plays,
)

CONFIG = {
    "architecture": "split",
    "width": 16,
    "layers": 2,
    "hand_pool": "both",
    "seat_features": True,
    "play_features": True,
}


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def decision(hand, table=()):
    game = DalmutiGame(seed=93)
    while game.choices[0].kind != "play":
        game.play(0)
    obs = game.observe(game.turn)
    return replace(
        obs,
        hand=hand,
        choices=plays(hand, table),
        table=table,
        last_player=obs.order[-1] if table else None,
    )


@pytest.mark.parametrize("players", range(4, 9))
def test_groups_match_environment_on_complete_deals(players):
    rng = Random(players)
    game = DalmutiGame(players, seed=903)
    while game.turn is not None:
        o = game.observe(game.turn)
        lengths = (0, 0, len(o.hand), 0, len(o.choices))
        b = group_batch([o], lengths, "cpu")
        lead = plays(o.hand, ())
        assert b.features.shape == (1, len(lead), 4)
        for i, a in enumerate(lead):
            assert b.features[0, i].tolist() == [
                a.cards[0],
                len(a.cards),
                a.cards.count(JESTER),
                int(a in o.choices),
            ]
        assert b.indices[0].tolist() == [
            lead.index(a) + 1 if a.kind == "play" else 0 for a in o.choices
        ]
        game.play(rng.randrange(len(o.choices)))


def test_card_multiplicities_and_joker_only_groups():
    hand = (8, 8, 12, 12, 12, 12, 12, JESTER, JESTER)
    o = decision(hand)
    b = group_batch([o], (0, 0, len(hand), 0, len(o.choices)), "cpu")
    for i, a in enumerate(o.choices):
        expected = [a.cards.count(r) / hand.count(r) for r in hand]
        torch.testing.assert_close(b.members[0, i], torch.tensor(expected))
        assert b.members[0, i].sum().item() == pytest.approx(len(a.cards))
    assert b.features[0, 1].tolist() == [JESTER, 2, 2, 1]
    i = o.choices.index(Action("play", (12, 12, JESTER)))
    assert b.members[0, i].tolist() == pytest.approx(
        [0, 0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.5, 0.5]
    )


def test_card_attention_is_confined_to_members_and_respects_multiplicity():
    model = TableAttention(**CONFIG, group_attention=True).eval()
    o = decision((8, 8, 12, 12, 12, JESTER, JESTER))
    batch = model._inputs([o])[2]
    cards = model.groups.core.read
    # Uniform query-key scores leave only the multiplicity bias on the values.
    with torch.no_grad():
        cards.in_proj_weight.zero_()
        cards.in_proj_weight[-16:].copy_(torch.eye(16))
        cards.out_proj.weight.copy_(torch.eye(16))
    seen = []
    hook = cards.register_forward_hook(
        lambda module, args, result: seen.append(result[0])
    )
    hand = torch.randn(1, len(o.hand), 16)
    model.groups(torch.zeros(1, 16), hand, model.rank, batch)
    hook.remove()
    weights = batch.members / batch.members.sum(-1, keepdim=True)
    torch.testing.assert_close(seen[0], weights @ hand)


def test_blocked_sets_provide_context_but_cannot_be_played():
    torch.manual_seed(7)
    model = TableAttention(**CONFIG, group_attention=True).eval()
    with torch.no_grad():
        model.groups.core.actor.weight.copy_(torch.eye(16))
    hand = (8, 8, 12, 12, 12, 12, 12, JESTER)
    o = decision(hand, (10, 10, 10))
    assert o.choices == (PASS, Action("play", (8, 8, JESTER)))
    x = model._inputs([o])
    b = x[2]
    assert b.features[0, :, 3].sum() == 1
    assert b.features[0, :, 1].max() == 6
    logits, _ = model(x)
    assert logits.shape == (1, 2)
    logits[0, 1].backward()
    # The only six-card set (five twelves + joker) is blocked, yet it is a
    # key for the three-card reply through group self-attention.
    assert model.groups.size.weight.grad[6].norm() > 0
    assert model.groups.core.read.in_proj_weight.grad.norm() > 0
    assert model.groups.core.mix.self_attn.in_proj_weight.grad.norm() > 0


@pytest.mark.parametrize("architecture", ["unified", "split"])
def test_nonplays_and_mixed_padding_preserve_order_and_live_scores(architecture):
    torch.manual_seed(11)
    model = TableAttention(
        **{**CONFIG, "architecture": architecture}, group_attention=True
    ).eval()
    lead = decision((8, 8, 12, 12, 12, JESTER, JESTER))
    reversed_obs = replace(lead, hand=lead.hand[::-1], choices=lead.choices[::-1])
    forced = decision((12,), (1,))
    tax = replace(lead, choices=(Action("tax", (8, 12)), Action("tax", (12, 12))))
    revolt = replace(lead, choices=(DECLINE, DECLARE))
    max_set = decision((12,) * 12 + (JESTER, JESTER))
    obs = [lead, reversed_obs, forced, tax, revolt, max_set]
    x = model._inputs(obs)
    with torch.no_grad():
        base, _ = model(x)
        model.groups.core.actor.weight.normal_(std=0.1)
        model.groups.core.critic.weight.normal_(std=0.1)
        scores, values = model(x)
        assert torch.isfinite(values).all()
        torch.testing.assert_close(scores[2:5], base[2:5])
        assert not torch.equal(scores[0], base[0])
        n = len(lead.choices)
        torch.testing.assert_close(scores[0, :n], scores[1, :n].flip(0))
        torch.testing.assert_close(values[0], values[1])
        for i, o in enumerate(obs):
            l, v = model(model._inputs([o]))
            k = len(o.choices)
            assert scores[i, k:].isneginf().all()
            assert scores[i, :k].isfinite().all()
            torch.testing.assert_close(scores[i, :k], l[0])
            torch.testing.assert_close(values[i], v[0])
        features = activations(model, [lead])
        torch.testing.assert_close(features["logit"][:, 0], scores[0, :n])
        torch.testing.assert_close(features["value"][0, 0], values[0])


def test_initial_policy_ppo_gradients_and_checkpoint(tmp_path):
    torch.manual_seed(43)
    base = TableAttention(**CONFIG).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(43)
    m = TableAttention(**CONFIG, group_attention=True).eval()
    assert torch.equal(torch.get_rng_state(), rng)
    o = [decision((5, 8, 8, 12, JESTER)), decision((8, 12, 12), (10,))]
    torch.testing.assert_close(m(m._inputs(o)), base(base._inputs(o)), rtol=0, atol=0)
    league = League()
    league.publish(0, m)
    paths = collect(m, 41, 3, skip_passes=True, league=league)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    update_policy(m, opt, paths, 2)
    for layer in (m.groups.core.actor, m.groups.core.critic, m.groups.core.member_sum):
        assert layer.weight.grad.norm() > 0
    assert league.models[0].groups.core.actor.weight.count_nonzero() == 0
    path = tmp_path / "model.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, path)
    loaded = load_policy(path)
    assert loaded.config == m.config
    torch.testing.assert_close(
        m(m._inputs(o)), loaded(loaded._inputs(o)), rtol=0, atol=0
    )


def test_group_comparison_uses_paired_sum_from_separate_directory(tmp_path):
    args = SimpleNamespace(
        out=tmp_path / "new",
        seed=2,
        base_vs_both=False,
        compare_groups=tmp_path / "old",
        scratch_update=20,
    )
    out, paths = evaluation_paths(args)
    assert out == args.out / "vs-sum-00000020"
    assert paths == {
        "base": args.compare_groups / "both-2/update-00000020.pt",
        "groups": args.out / "groups-2/update-00000020.pt",
    }


def test_flat_group_checkpoint_still_loads_strictly():
    initial = TableAttention(**CONFIG, group_attention=True).eval()
    flat = {
        k.replace("groups.core.", "groups.")
        .replace("groups.read.", "groups.cards.")
        .replace("groups.member_sum.", "groups.card_sum."): v
        for k, v in initial.state_dict().items()
    }
    restored = TableAttention(**CONFIG, group_attention=True).eval()
    restored.load_state_dict(flat)
    torch.testing.assert_close(
        restored.state_dict(), initial.state_dict(), rtol=0, atol=0
    )


def test_hidden_set_probe_removes_only_an_unplayable_group():
    from experiments.dalmuti_group_probe import ablate, candidates, hide_set, measure

    model = TableAttention(**CONFIG, group_attention=True).eval()
    o = decision((4, 4, 4, 6, 6, 11, 11, JESTER), (9,))
    assert candidates(o) == [(4, 3), (6, 2)]
    x = model._inputs([o])
    y = hide_set(x, [(4, 3)])
    assert y[0] is x[0] and y[1] == x[1]
    assert y[2].indices is x[2].indices and y[2].features is x[2].features
    changed = (x[2].members != y[2].members).any(-1)
    assert x[2].features[changed].tolist() == [[4, 3, 0, 0]]
    assert y[2].members[changed].count_nonzero() == 0
    with pytest.raises(ValueError):
        hide_set(x, [(4, 1)])
    # Zero-initialized projections are a negative control for this ablation.
    report = measure(model, [(o, (4, 3), (6, 2))])
    assert report[0]["tv"] == 0
    for result in ablate(model, [o]):
        assert result == {"n": 1, "tv": 0, "flip": 0}
