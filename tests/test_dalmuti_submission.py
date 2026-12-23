from dataclasses import replace
from random import Random

import pytest
import torch

from experiments.dalmuti_ab_probe import openings
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_decoder_probe import matched_indices, probabilities
from experiments.dalmuti_dual import PLAYS, SETUP, SampledHandPolicy
from experiments.dalmuti_fixed_pairs import (
    StaticPlays,
    fit_table,
    fixed_logits,
    identical_masks,
    response_changes,
    support_hands,
)
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_goals import fork_film
from experiments.dalmuti_league import League
from experiments.dalmuti_slot_context import ReplaceStrategy, matched_context, slot_bank
from experiments.dalmuti_ste_probe import all_slots
from experiments.dalmuti_submission import submissions
from scripts.dalmuti_slot_eval import gate_controls
from vlm_rl.envs.dalmuti import DECLARE, DECLINE, JESTER, PASS, Action, plays


@pytest.fixture
def model():
    torch.manual_seed(201)
    return SampledHandPolicy(width=16, layers=1, decoder_layers=2).eval()


def decision(hand, table=()):
    obs = next(openings(1, 201))
    return replace(
        obs,
        hand=hand,
        table=table,
        last_player=obs.order[-1] if table else None,
        choices=plays(hand, table),
    )


def batch():
    o = decision((12,) * 5 + (13,))
    return [
        o,
        decision((10,) * 5 + (13, 13), (11,) * 3),
        decision((1,), (1,)),
        decision((13, 13)),
        replace(o, choices=(DECLINE, DECLARE)),
        replace(o, choices=(Action("tax", (12,)), Action("tax", (13,)))),
    ]


def test_decoder_tokens_cover_physical_submissions():
    states = batch()[:4] + list(openings(100, 510))
    size = max(len(o.hand) for o in states)
    actions = max(len(o.choices) for o in states)
    tokens, pairs = submissions(states, size, actions, "cpu")
    for obs, row, indices in zip(states, tokens.tolist(), pairs.tolist(), strict=True):
        n = len(obs.hand) + 2
        assert all(r < 0 for r, _ in row[n:])
        assert len({tuple(t) for t in row[:n]}) == n
        got = []
        for i, j in indices[: len(obs.choices)]:
            r, k = row[i]
            wild, c = row[j]
            assert wild == JESTER and 0 <= r < JESTER
            cards = (r,) * k + (JESTER,) * c
            got.append(Action("play", cards) if cards else PASS)
        assert tuple(got) == obs.choices
    assert Action("play", (12, 12, 13)) in states[0].choices
    assert len(states[0].choices) == 11 and PASS not in states[0].choices
    assert set(states[1].choices) == {
        PASS,
        Action("play", (10, 10, 10)),
        Action("play", (10, 10, 13)),
        Action("play", (10, 13, 13)),
    }


def test_decoder_ppo_and_marginal(model, tmp_path):
    obs = batch()
    data = model.act_routed_batch(obs)
    act, old, value, slots = zip(*data, strict=True)
    joint, v, ent = model.evaluate_routed(obs, act, slots)
    torch.testing.assert_close(joint, torch.tensor(old))
    torch.testing.assert_close(v, torch.tensor(value))
    assert ent[2] == 0
    lp, v2, _ = model.evaluate(obs, act)
    per_slot = [model.evaluate_routed(obs, act, [z] * len(obs))[0] for z in range(1, 9)]
    torch.testing.assert_close(lp, torch.stack(per_slot).logsumexp(0))
    torch.testing.assert_close(v, v2)
    (-joint.mean()).backward()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()
    assert model.towers.gate.key.weight.grad.norm() > 0
    assert model.towers.gate.teacher.grad is None
    assert model.setup.weight.grad.norm() > 0
    assert model.critic.weight.grad is None
    for block in model.decoder.blocks:
        assert block.cross.in_proj_weight.grad.norm() > 0
        assert block.compare.self_attn.in_proj_weight.grad.norm() > 0
    for projection in (model.decoder.normal, model.decoder.wild):
        assert projection.weight.grad[1:].norm() > 0
    path = tmp_path / "decode.pt"
    torch.save({"attention": model.config, "model": model.state_dict()}, path)
    loaded = load(path)
    torch.testing.assert_close(loaded.evaluate_routed(obs, act, slots)[0], joint)
    assert all_slots(loaded, obs)["decisions"] == len(obs)


def test_film_fork_preserves_policy_optimizer_and_league(model, tmp_path):
    league = League()
    league.publish(10, model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    obs = batch()
    obs_actions = [0] * len(obs)
    slots = [1, 2, 3, 4, 5, 6]
    lp, v, _ = model.evaluate_routed(obs, obs_actions, slots)
    (v.square().mean() - lp.mean()).backward()
    opt.step()
    original = {
        "attention": model.config,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "league": league.state(10),
        "rng": torch.get_rng_state(),
    }
    new = SampledHandPolicy(
        width=16, layers=1, decoder_layers=2, strategy_film=True
    ).eval()
    ck = fork_film(original, new)
    assert "strategy_film" not in original["attention"]
    assert ck["rng"].equal(original["rng"])
    new.load_state_dict(ck["model"])
    restored = League()
    restored.load_models(ck["league"]["models"], new)
    for a, b in [(model, new), (league.models[10], restored.models[10])]:
        torch.testing.assert_close(
            a.evaluate_routed(obs, obs_actions, slots),
            b.evaluate_routed(obs, obs_actions, slots),
            atol=0,
            rtol=0,
        )
    opt2 = torch.optim.Adam(new.parameters())
    opt2.load_state_dict(ck["optimizer"])
    for name, p in model.named_parameters():
        target = dict(new.named_parameters())[name]
        torch.testing.assert_close(opt.state.get(p), opt2.state.get(target))
    assert all(p not in opt2.state for p in new.decoder.film.parameters())
    joint, value, _ = new.evaluate_routed(obs, obs_actions, slots)
    value.sum().backward(retain_graph=True)
    assert all(p.grad is None for p in new.decoder.film.parameters())
    opt2.zero_grad()
    (-joint.mean()).backward()
    assert new.decoder.film.affine.weight.grad.norm() > 0
    assert new.critic.weight.grad is None
    opt2.step()
    assert not new.decoder.film.affine.weight.equal(
        restored.models[10].decoder.film.affine.weight
    )
    path = tmp_path / "film.pt"
    torch.save({"attention": new.config, "model": new.state_dict()}, path)
    torch.testing.assert_close(
        load(path).evaluate(obs, obs_actions), new.evaluate(obs, obs_actions)
    )
    with pytest.raises(ValueError, match="matching Decoder"):
        fork_film(ck, new)


def test_film_reads_selected_strategy_even_with_frozen_memory():
    with pytest.raises(ValueError, match="submission decoder"):
        SampledHandPolicy(strategy_film=True)
    model = SampledHandPolicy(
        width=16, layers=1, decoder_layers=2, strategy_film=True
    ).eval()
    x = model._inputs(batch()[:2])
    routes = model._routes(x)
    a, pad, g1 = model._conditional(routes, [1, 1])
    _, _, g2 = model._conditional(routes, [2, 2])
    with torch.no_grad():
        model.decoder.film.affine.weight[:16].copy_(torch.eye(16))
    p1 = model.action_scores((a, pad, g1), x).softmax(-1)
    p2 = model.action_scores((a, pad, g2), x).softmax(-1)
    assert (p1 - p2).abs().max() > 1e-5
    assert not p2[x.ids < 0].any()
    with pytest.raises(ValueError, match="selected slot"):
        model.action_scores((a, pad), x)
    regular = probabilities(model, batch()[:2])[0]
    torch.testing.assert_close(regular, model(x)[0].softmax(-1))


@torch.inference_mode()
def test_gate_controls_keep_actor_and_setup(model):
    obs = batch()
    controls, info = gate_controls(model, {"play": obs[:2]}, list(openings(8, 10)))
    assert info["prior"][0] == 0 and sum(info["prior"]) == pytest.approx(1)
    assert info["play"]["gate"]["decisions"] == 2
    x = model._inputs(obs)
    routes = model._routes(x)
    slot = info["slot"]
    forced = model.action_scores(model._conditional(routes, [slot] * len(obs)), x)
    expected = model.sampled_logits(obs, [Random(i) for i in range(len(obs))])
    for name, actor in controls.items():
        logits = actor.sampled_logits(obs, [Random(i) for i in range(len(obs))])
        assert logits[x.ids < 0].isneginf().all()
        torch.testing.assert_close(logits[4:], expected[4:])
        if name == "single":
            torch.testing.assert_close(logits[:4], forced[:4])
    assert not model.towers.gate.ready


@torch.inference_mode()
def test_within_slot_interventions_keep_the_direct_inputs(model):
    a = batch()[0]
    b = replace(a, scores=tuple(v + 1 for v in a.scores))
    obs = [a, b]
    x = model._inputs(obs)
    _, pad, state, gate, candidates = model._routes(x)
    bank, slot = slot_bank(model, obs)
    assert slot == gate.probs.mean(0).argmax()
    torch.testing.assert_close(bank, candidates)

    def read(h, mask, g):
        return model.action_scores(model.actor_output(h, mask, g[:, None]), x)

    current = bank[:, slot]
    ref = read(state, pad, current).softmax(-1)
    report = matched_context(model, {"lead": obs}, slot)["lead"]
    assert report["decisions"] == 2
    for name, alt in [
        ("g", read(state, pad, current.flip(0))),
        ("state", read(state.flip(0), pad.flip(0), current)),
        ("both", read(state.flip(0), pad.flip(0), current.flip(0))),
    ]:
        tv = (ref - alt.softmax(-1)).abs().sum(-1).mean().item() * 0.5
        assert report[name]["mean_tv"] == pytest.approx(tv, abs=1e-6)
    fixed = ReplaceStrategy(model, bank, slot)
    torch.testing.assert_close(
        fixed.sampled_logits(obs, [Random(1), Random(2)]),
        read(state, pad, current.mean(0).expand_as(current)),
    )
    donor = ReplaceStrategy(model, bank[:1], slot, donor=True)
    torch.testing.assert_close(
        donor.sampled_logits(obs, [Random(1), Random(2)]),
        read(state, pad, current[:1].expand_as(current)),
    )


def test_full_memory_and_critic_isolation(model):
    x = model._inputs(batch()[:2])
    routes = model._routes(x)
    memory, pad = model._conditional(routes, [1, 2])
    memory.retain_grad()
    assert memory.size(1) == 1 + 2 + 8 + x.hand.size(1)
    logits = model.action_scores((memory, pad), x)
    logits.log_softmax(-1)[:, 0].sum().backward()
    # Every non-padding source participates, including the hand beyond the gate.
    assert (memory.grad.norm(dim=-1)[~pad] > 0).all()
    assert (memory.grad[pad] == 0).all()
    model.zero_grad()
    model.critic(model.encode(x)).sum().backward()
    assert all(p.grad is None for p in model.decoder.parameters())
    assert model.towers.slots.grad is None


@torch.inference_mode()
def test_permutation_batch_padding_and_setup(model):
    obs = batch()
    x = model._inputs(obs)
    pred, value = model(x)
    for i, o in enumerate(obs):
        reversed_obs = replace(o, hand=o.hand[::-1], choices=o.choices[::-1])
        out, v = model(model._inputs([reversed_obs]))
        torch.testing.assert_close(pred[i, : len(o.choices)], out[0].flip(0))
        torch.testing.assert_close(value[i], v[0])
        assert pred[i, len(o.choices) :].isneginf().all()
    memory, pad = model._conditional(model._routes(x), [1] * len(obs))
    changed = memory.masked_fill(pad[..., None], 1000.0)
    original = model.action_scores((memory, pad), x)
    torch.testing.assert_close(model.action_scores((changed, pad), x), original)
    assert torch.isfinite(model.guided_log_prob(obs, [0] * len(obs))).all()
    with pytest.raises(ValueError, match="legality loss"):
        model.invalid_loss(obs)


@torch.inference_mode()
@pytest.mark.parametrize("depth", [0, 2])
def test_swap_keeps_receiving_hand_and_action_order(depth):
    model = SampledHandPolicy(width=16, layers=1, decoder_layers=depth).eval()
    a, b = batch()[:2]
    other = replace(
        a, sizes=tuple(v - 1 if i != a.seat else v for i, v in enumerate(a.sizes))
    )
    assert matched_indices([a, a, other, b]) == [(0, 2), (2, 0)]
    regular, swapped, _, _ = probabilities(model, [a, other])
    torch.testing.assert_close(swapped, regular.flip(0))
    regular, swapped, _, _ = probabilities(model, [a, b])
    torch.testing.assert_close(regular, model(model._inputs([a, b]))[0].softmax(-1))
    torch.testing.assert_close(swapped.sum(1), torch.ones(2))
    assert swapped[1, len(b.choices) :].count_nonzero() == 0


def test_decoder_league_ppo_reuses_exact_routes_and_old_likelihoods(model):
    league = League()
    league.publish(0, model)
    paths = collect(model, 201, 2, skip_passes=True, league=league)
    steps = [s for path in paths for s in path.steps]
    old = [s.log_prob for s in steps]
    obs = [s.obs for s in steps]
    action = [s.action for s in steps]
    slots = [s.slot for s in steps]
    assert all(1 <= s <= 8 for s in slots)
    torch.testing.assert_close(
        model.evaluate_routed(obs, action, slots)[0], torch.tensor(old)
    )
    rng = torch.get_rng_state()
    update_policy(
        model, torch.optim.Adam(model.parameters(), lr=3e-4), paths, 1, epochs=2
    )
    assert torch.equal(torch.get_rng_state(), rng)
    assert old == [s.log_prob for s in steps]
    assert not torch.equal(
        model.decoder.wild.weight, league.models[0].decoder.wild.weight
    )
    assert not model.towers.gate.ready


def test_fixed_table_recovers_pair_ratios_with_different_legal_masks():
    ids = torch.tensor([[2, 4, -1], [4, 5, -1], [5, 4, 2]])
    table = torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0, -0.5], dtype=torch.float64)
    targets = fixed_logits(table, ids).softmax(-1)
    fitted = fixed_logits(fit_table(ids, targets), ids).softmax(-1)
    torch.testing.assert_close(fitted, targets, atol=2e-6, rtol=2e-6)
    assert fitted[0, 0] != fitted[2, 2]
    torch.testing.assert_close(fitted[0, 0] / fitted[0, 1], fitted[2, 2] / fitted[2, 1])


@torch.inference_mode()
def test_static_action_control_has_support_and_ignores_state(model):
    openings = list(support_hands())
    assert {a for o in openings for a in o.choices} == set(PLAYS) - {PASS}
    assert all(len(o.hand) == 20 and o.hand.count(JESTER) == 2 for o in openings)
    a = decision((1, 2, 9), (3,))
    b = decision((1, 2, 12, 12), (3,))
    obs = [a, b, *batch()[4:]]
    table = torch.linspace(-1, 1, len(PLAYS))
    policy = StaticPlays(model, table)
    scores = policy.sampled_logits(obs, [Random(i) for i in range(len(obs))])
    torch.testing.assert_close(scores[0], scores[1])
    setup = model.sampled_logits(obs[2:], [Random(2), Random(3)])
    torch.testing.assert_close(scores[2:, : setup.size(1)], setup)
    fixed = StaticPlays(None, table, torch.linspace(-2, 2, len(SETUP)))
    logits = fixed.sampled_logits(obs, [])
    torch.testing.assert_close(logits[:2], scores[:2])
    for o, row in zip(obs, logits, strict=True):
        assert row[: len(o.choices)].isfinite().all()
        assert row[len(o.choices) :].isneginf().all()


def test_matching_legal_mask_and_pass_diagnostics():
    a = decision((1, 2, 9), (3,))
    b = decision((1, 2, 12, 12), (3,))
    c = decision((1, 3), (3,))
    assert a.choices == b.choices and c.choices != a.choices
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.7, 0.2, 0.1], [0.4, 0.6, 0.0]])
    result = identical_masks([a, b, c], probs.log())
    assert result["n"] == result["changed"] == 2
    assert result["mean_tv"] == pytest.approx(0.6)
    fixed = torch.tensor([[0.1, 0.3, 0.6], [0.2, 0.5, 0.3], [0.8, 0.2, 0.0]])
    assert response_changes(probs.log(), fixed.log()) == {
        "only_decoder_passes": 1,
        "only_table_passes": 1,
        "both_submit_different": 1,
        "multiple_plays": 2,
        "changed_if_submitting": 1,
    }


def test_epsilon_is_conditional_on_slot_and_uniform_over_legal_moves_only(model):
    obs = batch()
    x = model._inputs(obs)
    slots = list(range(1, 7))
    _, route, base, value = model._joint(x, slots)
    opponents = model.sampled_logits(obs, [Random(i) for i in slots])
    with model.exploration(0.05):
        _, gate, mixed, v = model._joint(x, slots)
        torch.testing.assert_close(route, gate)
        torch.testing.assert_close(value, v)
        expected = base.probs.clone()
        for i in (0, 1, 2, 3):
            n = len(obs[i].choices)
            expected[i, :n] = 0.95 * base.probs[i, :n] + 0.05 / n
        torch.testing.assert_close(mixed.probs, expected, atol=1e-7, rtol=1e-6)
        assert not mixed.probs[x.ids < 0].any()
        assert mixed.probs[2, 0] == 1
        assert torch.equal(mixed.logits[4:], base.logits[4:])
        torch.testing.assert_close(
            model.sampled_logits(obs, [Random(i) for i in slots]), opponents
        )
        actions, old, _, drawn = zip(*model.act_routed_batch(obs), strict=True)
        lp, _, ent = model.evaluate_routed(obs, actions, drawn)
        torch.testing.assert_close(lp, torch.tensor(old))
        (lp + 0.01 * ent).sum().backward()
        assert all(
            p.grad is None or p.grad.isfinite().all() for p in model.parameters()
        )
    assert torch.equal(model._joint(x, slots)[2].logits, base.logits)


def test_epsilon_floor_and_exception_cleanup(model):
    ids = torch.tensor([[0, 1, 2, -1]])
    scores = torch.tensor([[0.0, -1000.0, -10.0, -torch.inf]], requires_grad=True)
    with pytest.raises(RuntimeError, match="interrupted"), model.exploration(0.05):
        logits = model._move_logits(scores, ids)
        probs = logits.softmax(1)
        assert probs[0, 1].item() == pytest.approx(0.05 / 3)
        assert probs[0, 3] == 0
        logits[0, 1].backward()
        assert scores.grad.isfinite().all()
        raise RuntimeError("interrupted")
    assert model._move_logits(scores, ids) is scores
    for invalid in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="epsilon"), model.exploration(invalid):
            pass


def test_from_scratch_film_has_identical_initial_rollout_rng_and_shared_weights(model):
    rng = torch.get_rng_state()
    torch.manual_seed(201)
    film = SampledHandPolicy(
        width=16, layers=1, decoder_layers=2, strategy_film=True
    ).eval()
    assert torch.equal(torch.get_rng_state(), rng)
    for k, v in model.state_dict().items():
        assert torch.equal(v, film.state_dict()[k])
    with model.exploration(0.05), film.exploration(0.05):
        a = model.act_routed_batch(batch())
        torch.set_rng_state(rng)
        b = film.act_routed_batch(batch())
    assert a == b


def test_large_leads_include_other_ranks_and_exclude_tax_response_and_joker():
    from experiments.dalmuti_goals import large_leads
    from vlm_rl.rollout import PolicyStep, Rollout

    lead = decision((3,) + (12,) * 6)
    response = decision(lead.hand, (5,))
    joker = decision(lead.hand + (13,))
    tax = replace(lead, choices=(Action("tax", (3,)), Action("tax", (12,))))
    steps = tuple(
        PolicyStep(obs, action, 0, 0, 0)
        for obs, action in [
            (lead, 0),
            (lead, 6),
            (lead, 5),
            (joker, 0),
            (response, 1),
            (tax, 0),
        ]
    )
    assert large_leads([Rollout(steps, 0, True, False)]) == {
        "opportunities": 3,
        "max_played": 1,
    }
