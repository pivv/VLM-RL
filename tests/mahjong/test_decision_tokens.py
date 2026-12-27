"""WU. Actor previews use only the acting seat and are frozen during optimization."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_aux_replay import AuxiliaryReplay, Example, expand
from experiments.mahjong_changes import ChangeReview
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_mixed import load, policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_parallel import View
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import (
    call_heads,
    call_preview,
    decision_tokens,
    table_context,
    wt_batch,
)
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND, YAKUS
from vlm_rl.envs.mahjong.draw_recovery import RINSHAN
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE

from .test_action_critic import batch
from .test_call_heads import offered_views
from .test_grouped_responses import chi_table, nine
from .test_open_yaku import pon_offer
from .test_riichi_kan import READY, added_kan, after_riichi, deal
from .test_t_inputs import policy
from .test_tile_heads import capture


@pytest.fixture(scope="module")
def model():
    return policy("WU")


def two_kans():
    return deal([1] * 4 + [3] * 4 + [5, 6, 17, 21, 30], [33])


def children(row, i):
    return row.outcomes[row.outcomes[:, yd.PARENT] == i + 1]


def plan(row, i):
    rows = row.choice_draws
    return rows[row.outcomes[rows[:, 0] - 1, yd.PARENT] == i + 1, 1:].reshape(-1, 34, 4)


def test_actor_selects_one_continuation_per_distinct_meld(model, monkeypatch):
    tables = [chi_table(), pon_offer(31)]
    observations = [t.observation for t in tables]
    seen = []

    def track(inputs):
        seen.append(len(inputs))
        return original(inputs)

    original = model.greedy_previews
    monkeypatch.setattr(model, "greedy_previews", track)
    with wt_batch.feature_backend("cpu", check=True):
        rows = wt_batch.encode_batch(View(model), observations)
    assert seen == [4]  # three chi + one pon across two tables
    for obs, t, row in zip(observations, tables, rows, strict=True):
        assert not children(row, 0)[:, yd.FOLLOWUP].any()
        assert len(plan(row, 0)) == 1
        for i, a in enumerate(obs.choices[1:], 1):
            if not row.choices[i, 0]:
                continue
            actual = deepcopy(t)
            actual.play(i)
            assert actual.observation == call_preview.after_meld(obs, a)
            post = model.encode(actual.observation)
            j = int(model.action_logits([post])[0].argmax())
            cut = actual.choices[j].tiles[0]
            result = children(row, i)
            assert set(result[:, yd.FOLLOWUP]) == {FACE[cut]}
            for col in [
                yd.SHANTEN,
                yd.IMPROVING,
                yd.IMPROVING + 1,
                yd.FURITEN,
                yd.YAKUHAI,
                yd.POINTS,
                yd.MODE,
                yd.HAN,
            ]:
                np.testing.assert_array_equal(result[:, col], children(post, j)[:, col])
            assert len(plan(row, i)) == 1
            np.testing.assert_array_equal(plan(row, i), plan(post, j))
    x = model._inputs(rows)
    assert x[-5][0].tolist() == [1, 2, 3, 4]
    assert not call_heads.marked(x[1]).any()
    assert not decision_tokens.HandInput.flags(x[2])[..., 0].any()
    assert seen == [4]


@torch.no_grad()
def test_permutation_padding_and_plain_discard_no_pass(model):
    o = chi_table().observation
    swap = replace(o, choices=(o.choices[0], *reversed(o.choices[1:])))
    plain = Table((), 65, 169).observation
    data = model._inputs([o, swap, plain, two_kans().observation])
    logits, v, q = model(data, action_values=True)
    assert torch.equal(logits.isfinite(), data[2][..., 0] > 0)
    assert q[~logits.isfinite()].eq(0).all()
    for t in [logits, q]:
        torch.testing.assert_close(t[0, :4], t[1, [0, 3, 2, 1]])
    torch.testing.assert_close(v[0], v[1])
    one = model._inputs([plain])
    assert one[-5].shape == (1, 0)
    for t, solo in zip((logits, v, q), model(one, action_values=True), strict=True):
        torch.testing.assert_close(t[2], solo[0])


@torch.no_grad()
def test_offer_identity_stays_on_each_option_without_a_phantom_tile(model):
    kinds = set()
    for obs in offered_views():
        row = model.encode(obs)
        assert (row.tokens[:PAD_HAND, 0] != 0).sum() == len(obs.hand)
        assert not (row.choices[:, 2:6] > len(obs.hand)).any()
        faces = PLAIN_FACE if obs.game_type & 2 else FACE
        for i, choice in enumerate(obs.choices):
            if i == 0 or not row.choices[i, 0]:
                continue
            kinds.add(choice.kind)
            (offer,) = set(choice.tiles).difference(obs.hand)
            assert row.candidates[i, :2].tolist() == [faces[offer], 3]
    assert {"chi", "pon", "ron"} <= kinds


def test_pass_and_individual_response_rows_for_both_towers(model):
    offers = batch()[:-1] + [
        two_kans().observation,
        added_kan().observation,
        after_riichi(20).observation,
    ]
    x = model._inputs(offers)
    tape = []
    hooks = capture(
        [model.response_decoder.output, model.critic_features.q.response], tape
    )
    try:
        logits, _, q = model(x, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    for i, o in enumerate(offers):
        for j in range(1, len(o.choices)):
            if not logits[i, j].isfinite():
                continue
            left, right = [
                torch.autograd.grad(t[i, j] - t[i, 0], heads, retain_graph=True)[0]
                for t, heads in zip((logits, q), tape, strict=True)
            ]
            torch.testing.assert_close(left, right)
            assert left.abs().sum() == 2
            assert left[i, 0, call_heads.INCOMING_ACTIONS.index("pass")] == -1
            assert left[i, j].sum() == 1
    assert x[-5][-3, :3].tolist() == [1, 2, 3]
    assert decision_tokens.HandInput.flags(x[2])[-3, :, 2].sum() == 8


def test_rinshan_only_without_an_extra_discard_and_no_ippatsu(model, monkeypatch):
    def reject(*_):
        pytest.fail("forced discard must not run another actor")

    monkeypatch.setattr(model, "greedy_previews", reject)
    t = after_riichi(27)
    obs = t.observation
    assert obs.seats[0].ippatsu
    row = model.encode(obs)
    assert set(children(row, 0)[:, yd.FOLLOWUP]) == {FACE[obs.hand[-1]]}
    win = children(row, 1)
    assert not win[:, yd.FOLLOWUP].any() and (win[:, yd.MODE] == yd.TSUMO).all()
    assert win[:, yd.TYPES + YAKUS.index("rinshan kaihou")].all()
    assert not win[:, yd.TYPES + YAKUS.index("ippatsu")].any()
    assert not row.ippatsu_quotes.any()
    draws = plan(row, 1)[0]
    assert (draws[:, 3] & RINSHAN).all()
    assert np.flatnonzero(draws[:, 2]).tolist() == [20]
    assert draws[20, 1] == win[0, yd.POINTS] * win[0, yd.UNSEEN]
    t.play(1)
    assert t.choices[1].kind == "tsumo"
    assert not t.observation.seats[0].ippatsu
    assert win[0, yd.FU] == t.observation.win.fu
    ron = model.encode(after_riichi(31, north_draw=20).observation)
    assert children(ron, 0)[:, yd.FURITEN].all()
    assert not children(ron, 0)[:, yd.FOLLOWUP].any()


def test_decline_own_draw_offers_preview_only_pass(model):
    for o in [
        deal(READY, [20]).observation,
        nine(),
        added_kan().observation,
        two_kans().observation,
    ]:
        row = model.encode(o)
        cuts = np.unique(children(row, 0)[:, yd.FOLLOWUP])
        assert len(cuts) == 1 and cuts[0] in {FACE[t] for t in o.hand}
        assert not row.outcomes[row.outcomes[:, 0] > 1, yd.FOLLOWUP].any()


def test_riichi_first_probability_q_and_frozen_cuts(model, monkeypatch):
    obs = deal(READY, [31]).observation
    row = model.encode(obs)
    cuts = row.declaration_cuts.astype(int) - 1
    assert row.choices[cuts[0], 1] != 1 and row.choices[cuts[1], 1] == 1

    def reject(*_):
        pytest.fail("PPO must reuse the rollout's selected cuts")

    monkeypatch.setattr(model, "greedy_previews", reject)
    x = model._inputs([row])
    assert x[-5].numel() == (row.choices[:, 1] == 1).sum() + 1
    tape = []
    hooks = capture(
        [model.discard, model.critic_features.q.discard, model.actions.readout], tape
    )
    try:
        logits, _, q = model(x, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    tiles, options, gate, qtiles, qoptions = tape
    group = gate[0, cuts, 0].log_softmax(0)
    for declared in (False, True):
        mask = (x[2][0, :, 0] == 1) & ((x[2][0, :, 1] == 1) == declared)
        slots = x[2][0, mask, 2] - 1
        scores = options[0, mask, 1] if declared else tiles[0, slots, 0]
        torch.testing.assert_close(
            logits[0, mask], group[int(declared)] + scores.log_softmax(0)
        )
        torch.testing.assert_close(
            q[0, mask], qoptions[0, mask, 1] if declared else qtiles[0, slots, 0]
        )
    i = int(cuts[1])
    grad = torch.autograd.grad(logits[0, i], gate)[0]
    assert set(grad[0, :, 0].nonzero().flatten().tolist()) == set(cuts)
    assert np.any(row.ippatsu_quotes)
    for outcome, bonus in zip(row.outcomes, row.ippatsu_quotes, strict=True):
        if bonus[0]:
            assert row.choices[outcome[yd.PARENT] - 1, 1] == 1
            assert bonus[0] == outcome[yd.HAN] + 1 and bonus[1] >= outcome[yd.POINTS]
    for compact in (True, False):
        buf = AuxiliaryReplay(2, 19, compact=compact)
        buf.add(Example(row, np.zeros(model.opponents.target_shape, np.int8), None))
        restored = AuxiliaryReplay.restore(buf.state_dict()).rows[0]
        restored = expand(restored) if compact else restored
        np.testing.assert_array_equal(
            restored.obs.declaration_cuts, row.declaration_cuts
        )
        torch.testing.assert_close(logits, model.action_logits([restored.obs]))


def test_greedy_evaluation_obeys_checkpoint_branch_order(model):
    obs = deal(READY, [31]).observation
    ids = [i for i, c in enumerate(obs.choices) if c.kind == "riichi"]
    scores = torch.full((len(obs.choices),), -torch.inf)
    scores[0] = 0.4
    scores[ids[:2]] = 0.0
    assert choose_greedy(obs.choices, scores, model) == ids[0]
    assert choose_greedy(obs.choices, scores) == 0


def test_q_and_actor_have_independent_preview_gradients(model):
    x = model._inputs([chi_table().observation, deal(READY, [31]).observation])
    model.zero_grad(set_to_none=True)
    logits, _, q = model(x, action_values=True)
    q.square().sum().backward()
    assert all(
        k.startswith("critic")
        for k, p in model.named_parameters()
        if p.grad is not None
    )
    assert model.critic_features.actions.draw_encoder.face.grad.norm() > 0
    assert model.critic_features.actions.draw_encoder.query.weight.grad[:-1].norm() > 0
    model.zero_grad(set_to_none=True)
    (-logits.log_softmax(-1)[:, 0].mean()).backward()
    assert model.actions.draw_encoder.face.grad.norm() > 0
    assert model.actions.draw_encoder.query.weight.grad[:-1].norm() > 0
    assert model.actions.draw_encoder.ippatsu.weight.grad.norm() > 0
    assert model.hand_input.legal.weight.grad.norm() > 0
    for k, p in model.named_parameters():
        if k.startswith(
            ("critic", "public_inputs.token_input", "opponents.tiles.token_input")
        ):
            assert p.grad is None, k
    model.zero_grad(set_to_none=True)


def test_real_ippatsu_exercises():
    for seed in range(128, 160):
        t, name, (a, b) = decision_table(seed, 169, "ippatsu_drill", seed // 8 * 8)
        assert name.startswith("ippatsu_") and a == 0
        obs = t.observation
        assert obs.seats[3].ippatsu and not obs.seats[3].double_riichi
        assert sorted(t._state.game.mahjong_tiles) == list(range(136))
        assert obs.choices[b].kind in ("chi", "pon")
        expected = call_preview.after_meld(obs, obs.choices[b])
        t.play(b)
        assert t.observation == expected and not any(s.ippatsu for s in expected.seats)
        assert all(c.kind == "discard" for c in t.choices)


def test_checkpoint_baseline_and_fleet_view(model, tmp_path):
    old = policy("WT")
    assert not old.decision_tokens and not hasattr(old, "hand_input")
    assert View(model, remote=True).greedy_previews is None
    path = tmp_path / "wu.pt"
    torch.save({"config": wk_config("WU"), "policy": model.state_dict()}, path)
    restored = load(path)
    assert (
        restored.decision_tokens
        and restored.critic_inputs.hand_input is not restored.hand_input
    )
    obs = [chi_table().observation, deal(READY, [31]).observation]
    torch.testing.assert_close(model.action_logits(obs), restored.action_logits(obs))


def test_pending_declaration_uses_no_discard_or_private_counts(model, monkeypatch):
    from vlm_rl.envs.mahjong.constants import PAD_HAND
    from vlm_rl.envs.mahjong.policy import KINDS

    row = model.encode(deal(READY, [31]).observation)
    state, tokens, choices, _, _, flags, _, rows, *_ = model._inputs([row])
    snapshots = []
    public_memory = model._public_memory

    def capture_public(s, t, **kw):
        snapshots.append(
            (s.clone(), t.clone(), kw["flags"].clone(), kw["pending"].clone())
        )
        return public_memory(s, t, **kw)

    monkeypatch.setattr(model, "_public_memory", capture_public)
    v = model._visibility(state, tokens, choices, None, flags, rows)
    s, public, info, pending = snapshots[0]
    assert pending.sum() == 1 and (choices[0, :, 1] == 1).sum() > 1
    assert not public[:, :PAD_HAND].any() and not s[:, 20:88].any()
    assert torch.equal(
        public[pending, :-1], tokens.masked_fill((tokens[..., 0] == 1)[..., None], 0)
    )
    assert not public[pending, -1].any()
    assert torch.equal(s[pending, :20], state[:, :20]) and torch.equal(
        info[pending], flags
    )
    declared = (public[..., 0] == KINDS.index("riichi")).any(1)
    assert declared.any() and not (declared & pending).any()
    assert s[declared, 4].eq(1).all()
    assert s[declared, 18].eq(state[0, 18] + 0.25).all()
    assert info[declared, 0, 1].eq(1).all()
    parent = rows[0, :, yd.PARENT] - 1
    is_reach = choices[0, parent, 1] == 1
    assert torch.equal(v[0, :, 3].bool(), is_reach)
    assert not v[0, ~is_reach, 4].any()
    # The same pre-discard public distribution is indexed by the private
    # wait only after inference, even if the declaration discard changes.
    hidden = tokens.clone()
    hidden[:, :PAD_HAND, 1] = 12
    alt = state.clone()
    alt[:, 20:88] = 0.25
    other = model._visibility(alt, hidden, choices, None, flags, rows)
    torch.testing.assert_close(v[..., 3:], other[..., 3:])
    assert v[0, :, 4].max() > 0
    assert not torch.allclose(v[..., 2], other[..., 2])
    assert not v.requires_grad


def test_announcement_learns_from_real_riichi_without_a_second_tile(model):
    from vlm_rl.envs.mahjong.constants import PAD_HAND
    from vlm_rl.envs.mahjong.policy import KINDS
    from vlm_rl.envs.mahjong.response_decoder import GROUP

    t, _, (_, call) = decision_table(129, 169, "ippatsu_drill", 128)
    t.play(call)
    x = model._inputs([t.observation])
    visible = x[1][:, PAD_HAND:]
    reach = visible[0, :, 0] == KINDS.index("riichi")
    meld = visible[0, :, 0] == KINDS.index("pon")
    assert reach.sum() == 1 and meld.sum() == 3
    assert (visible[0, reach, GROUP] == visible[0, meld, GROUP]).all()
    assert visible[0, reach, 6].item() == 2 and visible[0, meld, 6].eq(1).all()
    assert visible[0, meld, 8].eq(3).all()
    ann = model.public_inputs.announcements
    _, pad, _ = ann(model.public_inputs, visible, KINDS.index("riichi"), None)
    assert (~pad).tolist() == [[False, False, False, True]]
    mem, (_, counts) = model._public_memory(x[0], x[1], details=True, flags=x[5])
    assert mem.size(1) == visible.size(1) + 5
    assert (
        counts.sum().item() * 4 == 5 + 2 + 1
    )  # five discards, two extra members, one indicator
    public = model(x, public_predictions=True)[-1]
    grad = torch.autograd.grad(public[0, 3, 0], ann.event)[0]
    assert grad.norm() > 0


def test_summary_per_seat_separate_face_counts_and_gradients(model):
    x = model._inputs([deal(READY, [31]).observation])
    reader = model.opponents.tiles
    seen = []
    hooks = [
        layer.self_attn.register_forward_pre_hook(
            lambda m, a: seen.append((a[0].size(1), a[1].size(1)))
        )
        for layer in reader.joint_encoder.layers
    ]
    try:
        extra, public, counts, waits, _ = model(x, observer_only=True)
    finally:
        for hook in hooks:
            hook.remove()
    length = 4 * 35 + 5 + 1 + 14
    assert seen == [(length, length), (4 * 35, length)]
    assert reader.private_read is None
    assert counts.shape == (1, 4, 34, 5)
    assert waits.shape_logits.shape[1:3] == (4, 34)
    for scalar in (
        extra[0, 0, 0],
        waits.local_ready_wait[0, 0, 0],
        waits.whole_logits[0, 0, 0],
    ):
        grad = torch.autograd.grad(scalar, reader.seat_summary, retain_graph=True)[0]
        assert grad.norm() > 0
    # A change of concealed tiles must not modify the public self summary.
    alt = model._inputs([deal(READY, [30]).observation])
    _, public2, counts2, waits2, _ = model(alt, observer_only=True)
    for a, b in [
        (public, public2),
        (counts[:, 0], counts2[:, 0]),
        (waits.whole_logits[:, 0], waits2.whole_logits[:, 0]),
    ]:
        torch.testing.assert_close(a, b)


def test_critic_value_is_a_separate_query_and_never_an_actor_input(model, monkeypatch):
    from vlm_rl.envs.mahjong import table_context as tc

    t = chi_table()
    obs = t.observation
    t.play(1)
    x = model._inputs([obs, t.observation])
    layout = tc.full_hand(x[1], model.opponents.tiles)
    assert not call_heads.marked(layout.tokens).any()
    assert (layout.tokens[..., 0] != 0).sum(1).tolist() == [13, 14]
    sizes = []
    books = []
    original = tc.read_prefix

    def save(layer, tokens, padding, count, **kwargs):
        if layer not in model.opponents.tiles.joint_encoder.layers:
            sizes.append((tokens.size(1), count))
        return original(layer, tokens, padding, count, **kwargs)

    monkeypatch.setattr(tc, "read_prefix", save)
    hooks = capture([model.critic_table, model.critic_decoder], books)
    try:
        logits, v, q = model(x, action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    n = tc.HAND_CAPACITY + 4
    b = books[0].bias.size(1)
    expected = []
    for rows in (n, n + 1):
        expected.extend([(rows + b, rows + b)] * 5 + [(rows + b, rows)])
    assert sizes == expected
    rows = books[1][0]
    dv = torch.autograd.grad(v.sum(), rows, retain_graph=True)[0]
    assert dv[:, 0].norm() > 0 and not dv[:, 1:].any()
    dq = torch.autograd.grad(q.sum(), rows, retain_graph=True)[0]
    assert not dq[:, 0].any() and dq[:, 1:].norm() > 0
    token = model.critic_value_token
    assert torch.autograd.grad(v.sum(), token, retain_graph=True)[0].norm() > 0
    assert torch.autograd.grad(logits[:, 1].sum(), token, allow_unused=True)[0] is None
    visible = books[0].bias[:, 5:-34].isfinite()
    assert torch.equal(visible, x[1][:, PAD_HAND:, 0] != 0)


def test_first_draw_queries_can_read_each_board_family(model):
    data = model._inputs([chi_table().observation])
    boards, queries = [], []
    hooks = capture([model.actor_table, model.critic_table], boards)
    for tower in (model.actions, model.critic_features.actions):
        hooks.append(
            tower.draw_encoder.query.register_forward_pre_hook(
                lambda _, args: queries.append(args[0])
            )
        )
    try:
        model(data, action_values=True)
    finally:
        for h in hooks:
            h.remove()
    assert len(queries) == len(boards) == 2
    for board, query in zip(boards, queries, strict=True):
        gradient = torch.autograd.grad(query[0, 1, 0], board.memory)[0][0].norm(dim=-1)
        assert gradient[0] > 0 and gradient[1:5].min() > 0
        assert gradient[5:-34].sum() > 0 and gradient[-34:].min() > 0
        assert not gradient[~board.bias[0].isfinite()].any()


def test_draw_gates_can_ignore_every_face_or_prefer_one_and_preserve_mass():
    encoder = decision_tokens.DrawEncoder(4, dim=2)
    tokens = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]])
    faces = torch.zeros(1, 2, 34, 2)
    faces[..., 0, 0] = faces[..., 1, 1] = 1
    mass = torch.zeros(1, 2, 34)
    mass[..., 0], mass[..., 1] = 0.25, 0.75
    initial = encoder.weights(tokens, faces, mass)
    torch.testing.assert_close(initial, mass * torch.tensor(-3.0).sigmoid())
    assert not encoder.weights(tokens, faces, mass * 0).any()
    with torch.no_grad():
        encoder.query.weight[0, 0] = 40
    gated = encoder.weights(tokens, faces, mass)
    assert gated[0, 0, 0] > 0.249 and gated[0, 0, 1] < 0.001
    assert gated[0, 1, 1] > 0.749 and gated[0, 1, 0] < 0.001
    assert not gated[..., 2:].any()
    with torch.no_grad():
        encoder.query.bias[-1] = -100
    assert encoder.weights(tokens, faces, mass).sum() < 1e-20


def test_draw_slots_separate_discards_decline_kan_and_padding(model):
    rows = [
        model.encode(o)
        for o in (
            deal(READY, [31]).observation,
            two_kans().observation,
            chi_table().observation,
        )
    ]
    indices, plans, slots, branches, _ = model._inputs(rows)[-5:]
    n = table_context.HAND_CAPACITY
    for b, o in enumerate(rows):
        for j, plan_row in enumerate(o.choice_draws):
            i = int(o.outcomes[plan_row[0] - 1, yd.PARENT]) - 1
            if o.choices[i, 0] == 1 and o.choices[i, 1] != 1:
                assert slots[b, j] == o.choices[i, 2]
            else:
                assert indices[b, slots[b, j] - n - 1] == i + 1
        assert not plans[b, slots[b] == 0].any()
    cut = int(branches[0, 0]) - 1
    plain = int(rows[0].choices[cut, 2])
    decline = n + int((indices[0] != 0).sum())
    torch.testing.assert_close(
        plans[0, slots[0] == plain], plans[0, slots[0] == decline]
    )
    assert (slots[0] == plain).sum() == (slots[0] == decline).sum() == 1
    # Only the matching chi candidate receives the modified draw evidence.
    tokens = torch.zeros(
        1, n + indices.size(1), model.actions.draw_encoder.out.out_features
    )
    draw = model.actions.draw_encoder

    def read(p):
        return draw(tokens, p, slots[2:], torch.tensor(rows[2].state[None]).float())

    changed = plans[2:].clone()
    changed[0, 1, :, 0] ^= 1
    delta = (read(changed) - read(plans[2:])).abs().sum(-1)
    assert delta.nonzero().tolist() == [[0, n + 1]]


def test_wu_preserves_prism_switch_with_gated_draws(model):
    tiles = [19 if f == 18 else 21 if f == 19 else f for f in READY]
    table = deal(tiles, [22])
    row = model.encode(table.observation)
    cuts = {
        c.tiles[0] // 4: i
        for i, c in enumerate(table.choices)
        if c.kind == "discard" and row.choices[i, 0]
    }
    review = ChangeReview(1, break_ready=True)
    review.mix_common = True
    review.observe(table, row, cuts[19])
    root = review.replace_width(SimpleNamespace(kind="tactics_wide"), set(), Counter())
    assert root.kind == "change_widen" and root.actions == (cuts[22], cuts[19])
    assert root.obs_id == id(row)
    # A nonzero test gap checks loss routing, without claiming which discard wins.
    pair = cf.Comparison(*root.actions, gap=1000)
    logits, _, q = model(model._inputs([row]), action_values=True)
    for loss, tower in [
        (cf.preference_sum(logits, [pair]), model.actions),
        (cf.q_gap_sum(q, [pair], scale=10000), model.critic_features.actions),
    ]:
        grad = torch.autograd.grad(loss, tower.draw_encoder.query.weight)[0]
        assert grad[:-1].norm() > 0


@pytest.mark.parametrize("layer", [1, 2])
def test_wu_complete_token_adapters_before_gate_and_checkpoint_layer(model, layer):
    cfg = wk_config("WU")
    cfg["wu_arch"].update(draw_gate_layer=layer, critic_draw_gate_layer=layer)
    m = policy_from_config(cfg).eval()
    m.load_state_dict(model.state_dict())
    observed = []
    hooks = []
    for encoder, decoder, actions, hand in [
        (m.encoder, m.actor_decoder.decoder, m.actions, m.hand_input),
        (
            m.critic_encoder,
            m.critic_decoder,
            m.critic_features.actions,
            m.critic_inputs.hand_input,
        ),
    ]:
        for block, label in [
            (hand.adapt, "hand"),
            (decoder.alternatives.board, "board"),
            (decoder.alternatives.option, "options"),
            (encoder.layers[0].self_attn, "1"),
            (decoder.layers[0].self_attn, "2"),
            (decoder.layers[1].self_attn, "3"),
            (actions.draw_encoder, "gate"),
        ]:
            hooks.append(
                block.register_forward_hook(
                    lambda mod, args, out, label=label: observed.append(
                        (label, args[0])
                    )
                )
            )
    try:
        x = m._inputs(
            [m.encode(chi_table().observation), m.encode(deal(READY, [31]).observation)]
        )
        observed.clear()
        m(x, action_values=True)
    finally:
        for hook in hooks:
            hook.remove()
    order = ["hand", "options", "board", "1", "2", "3"]
    order.insert(3 + layer, "gate")
    assert [label for label, _ in observed] == order * 2
    for offset, actions, local in [
        (0, m.actions, m),
        (7, m.critic_features.actions, m.critic_features),
    ]:
        inputs = observed[offset][1]
        grads = torch.autograd.grad(
            inputs.square().sum(),
            (
                actions.outcomes.project.weight,
                local.neighborhood.weight,
                local.tile_beliefs.weight,
            ),
        )
        assert all(g.norm() > 0 for g in grads)


def test_exact_member_links_from_layer_one_and_no_incoming_slot(model, monkeypatch):
    from vlm_rl.envs.mahjong import action_tokens as at
    from vlm_rl.envs.mahjong.constants import PAD_HAND

    def reject(*args):
        pytest.fail("WU never pools proposed meld members")

    monkeypatch.setattr(at, "selected_tiles", reject)
    views = [
        chi_table().observation,
        after_riichi(31, north_draw=20).observation,
        two_kans().observation,
    ]
    data = model._inputs(views)
    assert not call_heads.marked(data[1]).any()
    active = data[1][:, :PAD_HAND, 0] != 0
    assert active.sum(1).tolist() == [len(o.hand) for o in views]
    links = decision_tokens.member_links(data[-5], data[2][..., 2:6], PAD_HAND)
    assert links[0].sum(1).tolist() == [0, 2, 2, 2]
    assert links[0, 1:].unique(dim=0).size(0) == 3
    assert not links[1].any()
    assert links[2].sum(1).tolist() == [0, 4, 4, 0]
    assert not (links[2, 1] & links[2, 2]).any()
    scores, _, q = model(data, action_values=True)
    for decoder, loss in [
        (model.actor_decoder.decoder, scores[0, 1]),
        (model.critic_decoder, q[0, 1]),
    ]:
        grad = torch.autograd.grad(
            loss, decoder.alternatives.member_bias, retain_graph=True
        )[0]
        assert grad.norm() > 0


def test_fixed_followup_keeps_quotes_and_standing_table(model, monkeypatch):
    post = pon_offer(31).observation

    def preview(rows):
        return [
            [int(np.flatnonzero(row.candidates[:, 0] == 9)[0]), 0, [0.0] * 12]
            for row in rows
        ]

    monkeypatch.setattr(model, "greedy_previews", preview)
    row = model.encode(post)
    assert set(children(row, 1)[:, yd.FOLLOWUP]) == {9}
    forecast = model(model._inputs([row]), forecast_predictions=True)[-1]
    assert forecast.features[0, 1, 3] > 0
    obs = nine()
    normal = model.encode(next(call_preview.requests(obs))[1], followups={})
    declined = model.encode(obs)
    assert not (children(declined, 0)[:, yd.FOLLOWUP] == FACE[obs.hand[-1]]).any()
    assert normal.draw_faces.any()
    np.testing.assert_array_equal(normal.draw_faces, declined.draw_faces)


def test_wu_shared_blocks_and_separate_weights(model):
    assert len(model.encoder.layers) == len(model.critic_encoder.layers) == 1
    assert (
        len(model.actor_decoder.decoder.layers) == len(model.critic_decoder.layers) == 5
    )
    assert (
        model.actions.draw_encoder.layer
        == model.critic_features.actions.draw_encoder.layer
        == 2
    )
    assert len(model.public_encoder.layers) == 2
    for a, b in (
        (model.encoder, model.critic_encoder),
        (model.actor_decoder.decoder, model.critic_decoder),
        (model.actor_table, model.critic_table),
        (model.hand_input, model.critic_inputs.hand_input),
        (model.actions.outcomes, model.critic_features.actions.outcomes),
        (model.actions.draw_encoder, model.critic_features.actions.draw_encoder),
        (model.actor_decoder.forecast, model.critic_forecast.early),
        (model.token_roles, model.critic_inputs.token_roles),
        (model.discard, model.critic_features.q.discard),
        (model.response_decoder.output, model.critic_features.q.response),
    ):
        assert type(a) is type(b)
        weights = dict(b.named_parameters())
        assert weights.keys() == dict(a.named_parameters()).keys()
        for name, param in a.named_parameters():
            assert weights[name].shape == param.shape
            assert weights[name].data_ptr() != param.data_ptr()

    # The value query changes attention, so compare source tables and
    # membership information before the first block, not the final latents.
    x = model._inputs([chi_table().observation, deal(READY, [31]).observation])
    tape = []
    hooks = capture([model.actor_table, model.critic_table], tape)
    try:
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(*tape)
    assert model.actions.joint_options and model.critic_features.actions.joint_options


def test_riichi_branch_checks_on_restore(model):
    row = model.encode(deal(READY, [31]).observation)
    with pytest.raises(ValueError, match="discard pair"):
        model._inputs([replace(row, declaration_cuts=row.declaration_cuts[::-1])])
    with pytest.raises(ValueError, match="ippatsu"):
        model._inputs([replace(row, ippatsu_quotes=None)])


@torch.no_grad()
def test_post_call_risk_matches_engine_and_ippatsu_for_both_towers(model):
    from contextlib import ExitStack

    from vlm_rl.envs.mahjong import calculated_hand as calc

    tables = [decision_table(i, 169, "ippatsu_drill", 128)[0] for i in (128, 129)]
    views = [t.observation for t in tables]
    assert {v.choices[1].kind for v in views} == {"chi", "pon"}
    rows = wt_batch.encode_batch(View(model), views)
    for t in tables:
        t.play(1)
        assert not any(seat.ippatsu for seat in t.observation.seats)
    post = model._inputs([t.observation for t in tables])
    scores, _, risks = model(post, actor_only=True, return_discard_risks=True)
    chosen = risks[torch.arange(2), scores.argmax(1)]
    assert chosen[..., :2].sum() > 0
    seen = {}

    def record(key):
        def save(module, inputs):
            seen[key] = inputs[0].detach()

        return save

    with ExitStack() as hooks:
        for label, change, projection, advice in [
            (
                "actor",
                model.response_decoder.change,
                model.actor_decoder.forecast.project,
                model.opponents.advice,
            ),
            (
                "critic",
                model.critic_features.change,
                model.critic_forecast.early.project,
                model.critic_forecast.risk,
            ),
        ]:
            for k, layer in [
                ("change", change),
                ("facts", projection),
                ("risk", advice),
            ]:
                hooks.enter_context(layer.register_forward_pre_hook(record((label, k))))
        _, _, actual = model(model._inputs(rows), return_discard_risks=True)
    torch.testing.assert_close(actual[:, 1], chosen)
    assert not actual[:, 0].any()  # pass on another player's discard
    start = len(calc.SCALES) + 4 + 3
    for label in ("actor", "critic"):
        x = seen[label, "change"]
        assert x[:, 1, -1].eq(1).all() and not x[:, 0, -1].any()
        torch.testing.assert_close(seen[label, "risk"][:, 1, 6:9], chosen[..., 0])
        torch.testing.assert_close(
            seen[label, "facts"][:, 1, start : start + 9], chosen[..., 1:].flatten(1)
        )
    for row in rows:
        assert not row.followup_risk[0].any()
        assert row.followup_risk[1, 0] == 0


@torch.no_grad()
def test_preview_risk_drives_actor_and_critic_is_frozen_and_survives_replay(
    model, monkeypatch
):
    row = model.encode(chi_table().observation)
    normal = model.encode(Table((), 65, 169).observation)

    def reject(*args):
        pytest.fail("stored PPO observations must not reselect the discard")

    monkeypatch.setattr(model, "greedy_previews", reject)
    baseline = model(model._inputs([row]), action_values=True)
    for col in range(4):
        # Vary one rival's probability, ron cost or either liability scenario.
        changed = row.followup_risk.copy()
        changed[1, 1 + col] += 0.25
        x = model._inputs([replace(row, followup_risk=changed)])
        modified = model(x, action_values=True)
        assert all(
            (a - b).abs().max() > 1e-7 for a, b in zip(modified, baseline, strict=True)
        )
    for compact in (True, False):
        buf = AuxiliaryReplay(2, 19, compact=compact)
        for o in [normal, row]:
            buf.add(Example(o, np.zeros(model.opponents.target_shape, np.int8), None))
        restored = AuxiliaryReplay.restore(buf.state_dict()).rows
        first, second = [(expand(r) if compact else r).obs for r in restored]
        assert first.followup_risk is None
        np.testing.assert_array_equal(second.followup_risk, row.followup_risk)
        torch.testing.assert_close(
            model(model._inputs([second]), action_values=True), baseline
        )


@torch.no_grad()
def test_passing_draw_and_forced_riichi_cut_use_their_own_tile(model):
    views = [nine(), two_kans().observation, after_riichi(27).observation]
    rows = wt_batch.encode_batch(model, views)
    _, _, actual = model(model._inputs(rows), return_discard_risks=True)
    for index, obs in enumerate(views):
        _, post = next(call_preview.requests(obs))
        scores, _, cost = model(model._inputs([post]), return_discard_risks=True)
        torch.testing.assert_close(actual[index, 0], cost[0, scores.argmax(1).item()])
        assert not actual[index, 1:].any()
    assert rows[-1].followup_risk[0, 0] == len(views[-1].hand)
