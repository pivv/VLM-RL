"""WU has a single four-seat critic. The actor never sees an opponent's hand."""

from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as options
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_explain import explain
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import ron_prices, vrpo, wu_contrasts, wu_rollin, wu_table
from vlm_rl.envs.mahjong.policy import FACE

from .test_wu_scale import build, cli


def test_preflight_varies_only_hidden_hands_and_still_rejects_leaks():
    from experiments.mahjong_wu import _check_vrpo_isolation
    from vlm_rl.envs.mahjong.preview_reuse import Inputs

    logits = torch.zeros(3, 20)
    batch = Inputs((logits,), [(2, 1, True)], object())
    hidden = torch.zeros(3, 4)
    calls = []

    def forward(inputs, *, action_values, vector_q=False):
        assert action_values
        cached = isinstance(inputs, Inputs) and inputs.predictions is not None
        calls.append((cached, vector_q))
        scores = inputs[0].clone()
        if cached:
            scores[0, :12] += 1.38275e-4
        if vector_q:
            scores[:, 5] += inputs[-1][:, 1]
        return scores, torch.zeros(3), torch.zeros(3, 20, 4)

    _check_vrpo_isolation(forward, batch, hidden)
    assert calls == [(False, False), (False, True)]
    hidden[0, 1] = 1.38275e-4
    with pytest.raises(AssertionError, match="VRPO actor isolation"):
        _check_vrpo_isolation(forward, batch, hidden)


@pytest.mark.parametrize("a,b", [(0.0, 0.0), (0.8, 0.95), (1.0, 1.0)])
def test_rotation_and_match_boundary(a, b):
    tags = torch.tensor([0, 4, 1, 7, 3, 2, 7, 2, 1, 9])
    vals, q, pay = torch.randn(3, len(tags), 4)
    expected = torch.empty(len(tags), 5)
    following = {}
    for i in reversed(range(len(tags))):
        match, seat = divmod(int(tags[i]), 4)
        v = vals[i].roll(seat)
        taken = q[i].roll(seat)
        nxt, x, y = following.get(match, (0, 0, 0))
        d = pay[i] + nxt - taken
        x, y = d + a * x, d + b * y
        expected[i, 0] = (taken + x - v)[seat]
        expected[i, 1:] = (taken + y).roll(-seat)
        following[match] = (v, x, y)
    torch.testing.assert_close(vrpo.targets(tags, vals, q, pay, a, b), expected)


def test_shared_seat_readout_and_prism_legal_only():
    head = vrpo.Central(8)
    choices = torch.zeros(1, 3, 11, dtype=torch.long)
    choices[0, 0, 0] = 2
    choices[0, 1, :3] = torch.tensor([1, 0, 4])
    b = torch.randn(1, 18, 8)
    seats = torch.randn(1, 4, 8)
    q = head(b, choices, seats)
    torch.testing.assert_close(head(b, choices, seats.roll(1, 1)), q.roll(1, 2))
    assert not q[:, 2].any()
    actions = torch.tensor([1])
    logits = torch.tensor([[0.0, 1.0, -torch.inf]])
    v, taken = vrpo.snapshot(logits, q, actions)
    torch.testing.assert_close(taken, q[:, 1])
    nominations = vrpo.contrasts(logits, q, actions, v, taken)
    assert (nominations[:, 1::2] < 2).all()


def test_modes_share_four_hand_input_and_actor_stays_private():
    cfg = options.settings(cli("--critic-mode", "vrpo"), 2)
    args = build(cfg)
    assert args.league_size == 0 and args.branches_per_match == 2
    assert args.prism_rollin and not args.prism_step_share and args.branch_repeats == 2
    assert cfg == options.settings(cli(), 2, cfg)
    with pytest.raises(ValueError, match="new run"):
        options.settings(cli("--critic-mode", "ppo"), 2, cfg)
    model = policy_from_config(ppo.training_config(args)).eval()
    assert model.critic is None and "q" not in model.critic_features
    table = Table((), 1222, 169)
    base = model._inputs([table.observation])
    hidden = vrpo.encode_hands(
        torch.as_tensor(wu_table.Lane.from_table(table)._snap)[None]
    )
    for j in range(3):
        real = table.board.players[(table.turn + j + 1) % 4].hand
        assert sorted(hidden[0, j, : len(real)].tolist()) == sorted(
            int(FACE[k]) for k in real
        )
    all_inputs = (*base, hidden)
    with torch.no_grad():
        raw = model(base, actor_only=True)[0]
        act, v, q = model(all_inputs, action_values=True, vector_q=True)
        other, _, q2 = model(
            (*base, hidden.roll(1, 1)), action_values=True, vector_q=True
        )
        torch.testing.assert_close(raw, act)
        torch.testing.assert_close(act, other)
        assert not torch.equal(q, q2)
        torch.testing.assert_close((act.softmax(-1) * q[..., 0]).sum(1), v)
        assert not explain(model, table, top=1)["oracle"]
        assert (
            len(explain(model, table, top=1, oracle=True)["choices"][0]["q_relative"])
            == 4
        )
    _logit, value, own = model(all_inputs, action_values=True, practice=True)
    # Both objectives use precisely the same function before the horizon marker learns.
    torch.testing.assert_close(own, q[..., 0])
    torch.testing.assert_close(value, v)
    own.square().mean().backward()
    assert model.central.action.weight.grad.abs().sum() > 0
    assert model.central.stock.weight.grad.abs().sum() > 0
    assert model.central.practice_tag.grad.abs().sum() > 0
    assert any(
        t.grad is not None and t.grad.abs().sum() > 0
        for t in model.critic_encoder.parameters()
    )
    assert all(p.grad is None for p in model.encoder.parameters())


def test_practice_lr_has_no_effect_on_actor_or_checkpoint_groups():
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.critic_encoder = torch.nn.Linear(1, 1, bias=False)
            self.actor = torch.nn.Linear(1, 1, bias=False)

    m = Fixture()
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    groups = opt.param_groups
    for p in m.parameters():
        p.data.zero_()
        p.grad = torch.ones_like(p)
    vrpo.practice_step(m, opt)()
    assert opt.param_groups is groups
    assert m.actor.weight.item() == pytest.approx(-0.01)
    assert m.critic_encoder.weight.item() == pytest.approx(-0.001)
    opt.step()
    assert m.critic_encoder.weight.item() == pytest.approx(-0.011)


def test_oracle_counts_each_hidden_tile_once_including_red_and_excludes_padding():
    state = torch.zeros(1, 89)
    state[0, 54 + 4] = 0.25
    codes = torch.tensor([[[5, 0, 0], [39, 0, 0], [5, 1, 0]]], dtype=torch.uint8)
    fields = vrpo.inventory(state, codes)
    assert fields.shape == (1, 34, 4)
    assert fields[0, 4].tolist() == [0.25, 0.25, 0.25, 0.0]
    assert fields[0, 0].tolist() == [0.0, 0.0, 0.25, 0.75]
    assert fields[0, 33].tolist() == [0.0, 0.0, 0.0, 1.0]
    torch.testing.assert_close(fields.sum(-1), 1 - state[:, 54:88])


def test_prices_separate_red_and_ignore_unselected_faces():
    model = ron_prices.RonPrices(8)
    codes = torch.tensor([[5, 39, 0]])
    mean, logits = model(torch.randn(1, 3, 34, 8), codes)
    assert logits.shape == (1, 3, 37, 11)
    public, local = ron_prices.features(logits, codes)
    assert not local.requires_grad and not public.requires_grad
    assert not local[:, 2].any()
    assert not torch.equal(local[:, 0], local[:, 1])
    assert mean.shape == (1, 3, 3)
    logits.retain_grad()
    loss = ron_prices.cost(logits, codes, torch.full((1, 3, 3), 80))
    loss[0, 1, 1].backward()
    assert logits.grad.abs().sum(-1).nonzero().tolist() == [[0, 1, 34]]


def test_rollin_only_executed_choices_by_the_deviating_seat():
    arms = torch.tensor([0, 1, 1, 1, 1, 2])
    seat = torch.tensor([2] * 6)
    turn = torch.tensor([2, 1, 2, 2, 2, 2])
    choices = torch.tensor([3, 3, 1, 2, 2, 2])
    group = torch.tensor([0, 0, 0, 2, 0, 1])
    assert wu_rollin.eligible(arms, seat, turn, choices, group, 2).tolist() == [
        False
    ] * 4 + [True, True]
    pay = torch.tensor([1.0, 4.0, 1.0, 2.0, 3.0, 4.0, 8.0, 5.0, 4.0, 2.0])
    torch.testing.assert_close(
        wu_rollin.centered(pay, [2, 3], 2),
        torch.tensor([0.0, 2.0, 0.0, -2.0, -2.0, 0.0, 6.0, 2.0, 0.0, -6.0]),
    )
    assert not wu_rollin.centered(torch.ones(9), [3], 3).any()


def test_randomized_top_four_does_not_reduce_root_count():
    choices = [SimpleNamespace(kind="discard", tiles=(4 * i,)) for i in range(6)]
    table = SimpleNamespace(choices=choices)

    def expand(i):
        r = cf.Root(i, i, "discard", (0, 1), table, i + 11)
        wu_contrasts.expand(r, [63, 0, 2, 3, 4, 5])
        return r

    roots = [expand(i) for i in range(48)]
    assert all(r.actions[:2] == (0, 1) and len(set(r.actions)) == 4 for r in roots)
    assert len({r.actions for r in roots}) > 2
    assert [expand(i) for i in range(48)] == roots
    groups = (roots, [])
    assert cf.budgeted(groups, 42, 2, None) is groups
    roots[1].kind = "final_ron"
    assert cf.budgeted(groups, 42, 2, 0)[0] == [roots[1]]
    assert cf.rollout_budget(0) is None


def test_draw_aggregation_masks_impossible_faces_per_view(monkeypatch):
    from vlm_rl.envs.mahjong.decision_tokens import DrawEncoder

    encoder = DrawEncoder(8)
    tokens = torch.randn(1, 1, 8)
    plans = torch.zeros(1, 1, 34, 4, dtype=torch.int32)
    plans[..., :3, 3] = 1
    slots = torch.ones(1, 1, dtype=torch.long)
    state = torch.zeros(1, 89)
    state[0, 54:57] = torch.tensor([0.25, 0.75, 1.0])
    weights = []
    read = encoder.weights

    def record(t, faces, mass):
        weights.append(read(t, faces, mass))
        return weights[-1]

    monkeypatch.setattr(encoder, "weights", record)
    encoder(tokens, plans, slots, state)
    codes = torch.tensor([[[2], [0], [0]]])
    stock = vrpo.inventory(state, codes)[..., -1]
    encoder(tokens, plans, slots, state, stock=stock)
    gate = torch.tensor(-3.0).sigmoid()
    torch.testing.assert_close(
        weights[0][0, 0, :3], gate * torch.tensor([0.75, 0.25, 0.0])
    )
    torch.testing.assert_close(
        weights[1][0, 0, :3], gate * torch.tensor([1.0, 0.0, 0.0])
    )
    assert not weights[0][..., 3:].any()
    torch.testing.assert_close(
        encoder(tokens, plans, slots, state, stock=stock * 0), tokens
    )
