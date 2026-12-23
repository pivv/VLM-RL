from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_rank_eval import GATED_ARMS, evaluation_paths
from vlm_rl.envs.dalmuti import DalmutiGame

CONFIG = {
    "architecture": "gated",
    "width": 16,
    "layers": 1,
    "play_features": True,
    "seat_features": True,
    "learned_slots": 8,
    "action_order": "rank-first",
}


@pytest.fixture(scope="module", autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def opening(players, plays=0):
    game = DalmutiGame(players, seed=173)
    while game.choices[0].kind != "play":
        game.play(0)
    for _ in range(plays):
        game.play(len(game.choices) - 1)
    return game.observe(game.turn)


def test_same_initial_policy_value_and_sampling_rng():
    states = [opening(4), opening(8, 4)]
    results = []
    for reread in (False, True):
        torch.manual_seed(201)
        m = TableAttention(**CONFIG, reread_hand=reread).eval()
        assert len(m.first) == 5 and not m.fusion and m.attend is None
        assert (m.gated.reread is not None) == reread
        logits, value = m(m._inputs(states))
        results.append((logits, value, torch.get_rng_state()))
    torch.testing.assert_close(*results, rtol=0, atol=0)


def test_shared_hand_memory_independent_encoders_and_gated_sum():
    m = TableAttention(**CONFIG).eval()
    obs = [opening(8, 3), opening(4)]
    inputs = m._inputs(obs)
    mem, mask, actions, _ = m._memory(inputs)
    _, lengths, _ = inputs
    start = 1 + sum(lengths[:2])
    cards = slice(start, start + lengths[2])
    hand, pad = mem[:, cards], mask[:, cards]
    assert (~pad).sum(1).tolist() == [len(o.hand) for o in obs]
    # Perturb only the game stream. Neither the hand nor other streams can
    # receive this information before the summary MLP.
    modified = inputs[0].clone()
    modified[:, 0, 5] += 1
    new = m._memory((modified, *inputs[1:]))[0]
    assert not torch.equal(mem[:, 0], new[:, 0])
    torch.testing.assert_close(mem[:, 2:], new[:, 2:], atol=0, rtol=0)
    state = mem[:, 0]
    q = m.gated.query(m.gated.slots + state[:, None])
    slots = m.gated.read(q, hand, hand, key_padding_mask=pad, need_weights=False)[0]
    gate = m.gated.gate(state)
    assert gate.shape == (2, 8)
    expected = (gate[..., None] * slots).sum(1)
    torch.testing.assert_close(m.gated.strategy(state, hand, pad), expected)
    # Only the action path reads again, with the same encoded hand and mask.
    seen = []

    def capture(module, args, kwargs):
        seen.append(
            (
                args[0].size(1),
                args[1].data_ptr(),
                args[2].data_ptr(),
                kwargs["key_padding_mask"],
            )
        )

    for read in (m.gated.read, m.gated.reread):
        read.register_forward_pre_hook(capture, with_kwargs=True)
    _, value = m._head_inputs(mem, mask, actions, lengths)
    assert [x[0] for x in seen] == [8, lengths[-1]]
    for _, k, v, padding in seen:
        assert k == v == hand.data_ptr()
        assert torch.equal(padding, pad)
    torch.testing.assert_close(
        value, m.critic(torch.cat((state, expected), -1)).squeeze(-1)
    )
    value.sum().backward()
    assert all(p.grad is None for p in m.gated.reread.parameters())
    assert m.gated.gate[-2].weight.grad.norm() > 0


def test_ppo_trains_reread_and_preserves_padding_invariance(tmp_path):
    torch.manual_seed(201)
    m = TableAttention(**CONFIG).eval()
    paths = collect(m, 201, 2, skip_passes=True)
    update_policy(m, torch.optim.Adam(m.parameters(), lr=3e-4), paths, 2)
    assert m.gated.reread.out_proj.weight.norm() > 0
    assert m.gated.reread.in_proj_weight.grad.norm() > 0
    assert m.gated.slots.grad.norm() > 0
    assert all(next(stream.parameters()).grad.norm() > 0 for stream in m.first)
    obs = [opening(8, 3), opening(4)]
    scores, values = m(m._inputs(obs))
    for i, o in enumerate(obs):
        rev = replace(o, hand=o.hand[::-1], choices=o.choices[::-1])
        s, v = m(m._inputs([rev]))
        torch.testing.assert_close(s[0].flip(0), scores[i, : len(o.choices)])
        torch.testing.assert_close(v[0], values[i])
        assert scores[i, len(o.choices) :].isneginf().all()
    path = tmp_path / "policy.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, path)
    loaded = load(path)
    torch.testing.assert_close(
        loaded(loaded._inputs(obs)), (scores, values), rtol=0, atol=0
    )


def test_evaluation_uses_matching_f_checkpoint(tmp_path):
    args = SimpleNamespace(
        out=tmp_path, compare_gated=tmp_path / "F", seed=2, scratch_update=80
    )
    dest, paths = evaluation_paths(args)
    assert dest == tmp_path / "paired-00000080"
    assert tuple(paths) == GATED_ARMS
    assert paths["slots-rank"] == tmp_path / "F/slots-rank-2/update-00000080.pt"
    assert paths["gated-skip"] == tmp_path / "gated-skip-2/update-00000080.pt"
    assert paths["gated"] == tmp_path / "gated-2/update-00000080.pt"


@torch.inference_mode()
def test_frozen_hand_ablations_are_isolated_and_ignore_padding():
    from experiments.dalmuti_hand_dependency import shared_read, variants

    torch.manual_seed(201)
    model = TableAttention(**CONFIG).eval()
    # Exercise a nonzero residual, as learned in the checkpoint.
    model.gated.reread.out_proj.weight.copy_(torch.eye(CONFIG["width"]))
    states = [opening(8, 4), opening(4)]
    x = model._inputs(states)
    baseline = model(x)
    arms = variants(model)
    torch.testing.assert_close(model(x), baseline, rtol=0, atol=0)
    for key in ("no_reread", "shared_reread"):
        z, v = arms[key](x)
        torch.testing.assert_close(v, baseline[1], rtol=0, atol=0)
        assert not torch.equal(z, baseline[0])
        for j, state in enumerate(states):
            logits, _ = arms[key](model._inputs([state]))
            torch.testing.assert_close(z[j, : len(state.choices)], logits[0])
    out, _ = shared_read(
        (torch.tensor([[[1.0], [3.0], [99.0]]]), None),
        torch.tensor([[True, True, False]]),
    )
    assert out.item() == 2
    # Replace only embedded physical card inputs, keeping counts and legal moves unchanged.
    data, lengths, paths = x
    changed = data.clone()
    start = sum(lengths[:2])
    changed[:, start : start + lengths[2], 5:] += 1
    for key, m in arms.items():
        a, b = m(x), m((changed, lengths, paths))
        if key == "no_hand_paths":
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            assert not torch.equal(a[0], b[0])
    torch.testing.assert_close(model(x), baseline, rtol=0, atol=0)


@torch.inference_mode()
def test_actor_still_sees_context_after_gates_and_reread_are_off():
    from experiments.dalmuti_action_concentration import policies

    torch.manual_seed(203)
    model = TableAttention(**CONFIG).eval()
    model.gated.reread.out_proj.weight.copy_(torch.eye(CONFIG["width"]))
    arms = policies(model)
    x = model._inputs([opening(4), opening(8, 4)])
    masked, value = arms["actor_gate_off"](x)
    torch.testing.assert_close(value, model(x)[1], atol=0, rtol=0)
    torch.testing.assert_close(masked, arms["no_slots"](x)[0], atol=0, rtol=0)
    data, lengths, paths = x
    perturbed = data.clone()
    # Change only state features and preserve every candidate action and mask.
    perturbed[:, : -lengths[-1], 5:] += 1
    different = (perturbed, lengths, paths)
    for k in ("sum_only", "no_hand_paths"):
        assert not torch.equal(arms[k](x)[0], arms[k](different)[0])
    legal = arms["legal_only"]
    assert legal.encode(x).count_nonzero() == 0
    torch.testing.assert_close(legal(x)[0], legal(different)[0], atol=0, rtol=0)
    probabilities = legal(x)[0].softmax(-1)
    assert probabilities[0].max() > probabilities[0, : len(opening(4).choices)].min()


def test_strategy_hand_no_direct_action_or_context_after_ppo(tmp_path):
    from experiments.dalmuti_factors import ConditionalActor

    torch.manual_seed(201)
    m = TableAttention(**CONFIG, strategy_hand=True).eval()
    paths = collect(m, 201, 2, skip_passes=True)
    update_policy(m, torch.optim.Adam(m.parameters(), lr=3e-4), paths, 2)
    assert m.gated.action[0].weight.grad.norm() > 0
    assert m.gated.reread.in_proj_weight.grad.norm() > 0
    assert m.gated.gate[-2].weight.grad.norm() > 0
    obs = [opening(4), opening(8, 4)]
    x = m._inputs(obs)
    scores, values = m(x)
    saved = tmp_path / "j.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, saved)
    loaded = load(saved)
    torch.testing.assert_close(loaded(x), (scores, values), rtol=0, atol=0)
    assert m.actor[0].normalized_shape == (32,)
    # With every gate closed, the actor can still read cards but has no context shortcut.
    with m.gated.gate.register_forward_hook(
        lambda module, args, out: torch.zeros_like(out)
    ):
        mem, pad, queries, invalid, actor, _ = m.head_features(x)
        assert actor[..., :16].count_nonzero() == 0
        assert actor[..., 16:].count_nonzero() > 0
        perturbed = mem.detach().clone()
        perturbed[:, 0] += 100
        other, _ = m._head_inputs(perturbed, pad, queries, x[1])
        torch.testing.assert_close(other, actor, rtol=0, atol=0)
        m.gated.reread = None
        actor = m.head_features(x)[4]
        assert actor.count_nonzero() == 0
        empty, _ = m(x)
        # Even after training, only the balanced tree's legal-child prior survives.
        prior = ConditionalActor(16, "balanced")(
            torch.zeros_like(queries), torch.zeros_like(empty), x[-1]
        ).masked_fill(invalid, -torch.inf)
        torch.testing.assert_close(empty, prior, rtol=0, atol=0)
        assert not torch.equal(empty, scores)


def test_strategy_hand_evaluation_keeps_h_results_separate(tmp_path):
    args = SimpleNamespace(
        out=tmp_path, compare_strategy_hand=True, seed=1, scratch_update=20
    )
    folder, paths = evaluation_paths(args)
    assert folder == tmp_path / "strategy-00000020"
    assert paths["strategy-hand"] == tmp_path / "strategy-hand-1/update-00000020.pt"
    assert paths["gated"] == tmp_path / "gated-1/update-00000020.pt"


def test_slot_pair_matches_common_weights_rng_and_separate_paths(tmp_path):
    models = []
    for n in (1, 2):
        torch.manual_seed(201)
        m = TableAttention(**CONFIG, slot_cross=n)
        models.append((m.state_dict(), torch.get_rng_state()))
    (k, rng_k), (l, rng_l) = models
    assert torch.equal(rng_k, rng_l)
    assert l.keys() - k.keys() == {
        "gated.slot_read.in_proj_weight",
        "gated.slot_read.out_proj.weight",
    }
    assert all(torch.equal(tensor, l[name]) for name, tensor in k.items())
    args = SimpleNamespace(
        out=tmp_path, compare_slot_cross=True, seed=2, scratch_update=20
    )
    folder, paths = evaluation_paths(args)
    assert folder == tmp_path / "cross-00000020"
    for name in ("slot-once", "slot-twice"):
        assert paths[name] == tmp_path / f"{name}-2/update-00000020.pt"


@torch.inference_mode()
@pytest.mark.parametrize("n", [1, 2])
def test_frozen_slot_interventions_keep_context_and_queries(n):
    from experiments.dalmuti_hand_dependency import slot_variants

    m = TableAttention(**CONFIG, slot_cross=n).eval()
    context, hand = torch.randn(2, 16), torch.randn(2, 3, 16)
    pad = torch.zeros(2, 3, dtype=torch.bool)
    x, g = m.gated(context, hand, pad)
    arms = slot_variants(m)
    _, no_skip = arms["no_skip"].gated(context, hand, pad)
    torch.testing.assert_close(g - no_skip, m.gated.gate(context) @ m.gated.slots)
    no_final, intact = arms["no_final_read"].gated(context, hand, pad)
    torch.testing.assert_close(no_final[:, 0], g)
    torch.testing.assert_close(intact, g)
    assert ("no_slot_read" in arms) == (n == 2)
    if n == 2:
        assert arms["no_slot_read"].gated.slot_read is None
        assert m.gated.slot_read is not None
    torch.testing.assert_close(m.gated(context, hand, pad), (x, g), atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 2])
def test_residual_bypasses_context_and_both_updates(n):
    m = TableAttention(**CONFIG, slot_cross=n).gated
    context = torch.randn(2, 16, requires_grad=True)
    hand = torch.randn(2, 5, 16)
    pad = torch.zeros(2, 5, dtype=torch.bool)
    with torch.no_grad():
        m.update[-1].weight.zero_()
        m.update[-1].bias.zero_()
        if m.slot_read is not None:
            m.slot_read.out_proj.weight.zero_()
    slots = m.strategies(context, hand, pad)
    torch.testing.assert_close(slots, m.slots.expand_as(slots), rtol=0, atol=0)
    slots.sum().backward()
    assert context.grad.count_nonzero() == 0
    torch.testing.assert_close(m.slots.grad, torch.full_like(m.slots, 2))
    g = (m.gate(context).unsqueeze(-1) * m.slots).sum(1)
    x, actual = m(context, hand, pad)
    torch.testing.assert_close(actual, g)
    read = m.final_read(
        g[:, None], hand, hand, key_padding_mask=pad, need_weights=False
    )[0]
    torch.testing.assert_close(x, g[:, None] + read)


@pytest.mark.parametrize("n", [1, 2])
def test_shared_strategy_query_ppo_and_setup_choices(n, tmp_path):
    from vlm_rl.envs.dalmuti import DECLARE, DECLINE

    torch.manual_seed(201)
    m = TableAttention(**CONFIG, slot_cross=n).eval()
    paths = collect(m, 201, 3, skip_passes=True)
    update_policy(m, torch.optim.Adam(m.parameters(), lr=3e-4), paths, 2)
    for weight in (
        m.gated.slots,
        m.gated.update[-1].weight,
        m.gated.gate[-2].weight,
        m.gated.final_read.in_proj_weight,
        m.conditional.heads.weight,
    ):
        assert weight.grad.norm() > 0
    if n == 2:
        assert m.gated.slot_read.in_proj_weight.grad.norm() > 0
    game = DalmutiGame(4, seed=173)
    if game.choices[0] == DECLINE:
        game.play(0)
    tax = game.observe(game.turn)
    game.play(0)
    other_tax = game.observe(game.turn)
    obs = [
        opening(4),
        opening(8, 4),
        tax,
        other_tax,
        replace(tax, choices=(DECLINE, DECLARE)),
    ]
    inputs = m._inputs(obs)
    seen = []
    for module in (m.gated.slot_read, m.gated.final_read):
        if module is not None:
            module.register_forward_pre_hook(
                lambda _, args: seen.append(args[0].shape[1])
            )
    _, _, queries, invalid, actor, _ = m.head_features(inputs)
    assert seen == ([8, 1] if n == 2 else [1])
    assert queries is None and actor.shape == (len(obs), 1, 16)
    logits, values = m(inputs)
    assert logits[invalid].isneginf().all() and logits[~invalid].isfinite().all()
    assert all(
        logits[i, : len(o.choices)].std() > 0 for i, o in enumerate(obs) if i >= 2
    )
    for i, o in enumerate(obs):
        z, v = m(m._inputs([o]))
        torch.testing.assert_close(z[0], logits[i, : len(o.choices)])
        torch.testing.assert_close(v[0], values[i])
    # Changing the output vocabulary cannot change the features of a fixed state.
    data, lengths, paths = inputs
    altered = data.clone()
    altered[:, -lengths[-1] :, 0] = 0
    again = m.head_features((altered, lengths, paths))[4]
    torch.testing.assert_close(actor, again, atol=0, rtol=0)
    saved = tmp_path / "slots.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, saved)
    torch.testing.assert_close(load(saved)(inputs), (logits, values), rtol=0, atol=0)
