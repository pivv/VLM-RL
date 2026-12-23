from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_compare import collect, update_policy
from experiments.dalmuti_count_probe import activations
from experiments.dalmuti_factors import ConditionalActor, action_paths
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_rank_eval import (
    F_ARMS,
    append_f,
    conditional_config,
    evaluation_arms,
    evaluation_paths,
)
from vlm_rl.envs.dalmuti import DECLARE, DECLINE, JESTER, Action, DalmutiGame, plays

CONFIG = {
    "architecture": "split",
    "width": 16,
    "layers": 2,
    "play_features": True,
    "seat_features": True,
    "hand_pool": "both",
}


@pytest.fixture(scope="module", autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def decision(hand=(6, 9, 9), table=()):
    game = DalmutiGame(seed=93)
    while game.choices[0].kind != "play":
        game.play(0)
    obs = game.observe(game.turn)
    return replace(
        obs,
        hand=hand,
        table=table,
        last_player=obs.order[-1] if table else None,
        choices=plays(hand, table),
    )


@pytest.mark.parametrize(
    "order,prior,expected",
    [
        ("rank-first", "balanced", [0.5, 0.25, 0.25]),
        ("size-first", "balanced", [0.25, 0.25, 0.5]),
        ("rank-first", "matched", [1 / 3] * 3),
        ("size-first", "matched", [1 / 3] * 3),
    ],
)
def test_tree_probabilities_with_equal_logits(order, prior, expected):
    # 6, 9, 99. The two possible 1-card plays share the first size branch.
    batch = action_paths([decision()], order, 3, "cpu")
    actor = ConditionalActor(8, prior)
    logp = actor(torch.zeros(1, 3, 8), torch.zeros(1, 3), batch)
    torch.testing.assert_close(logp[0].exp(), torch.tensor(expected))


@pytest.mark.parametrize("order", ["size-first", "rank-first"])
def test_pass_fixed_size_and_joker_choice(order):
    o = decision((8, 8, 12, JESTER), (10, 10))
    assert [a.cards for a in o.choices] == [(), (8, 8), (8, JESTER)]
    paths = action_paths([o], order, 3, "cpu")
    actor = ConditionalActor(8, "balanced")
    h = torch.zeros((1, 3, 8))
    x = torch.zeros((1, 3))
    with torch.no_grad():
        actor.heads.bias[30] = torch.log(torch.tensor(3.0))
    logs = actor.log_conditionals(h, x, paths)
    # Both number and size are forced, and the two joker counts have odds 1:3.
    assert logs[:, :, 1:3].eq(0).all()
    torch.testing.assert_close(logs.sum(-1).exp()[0], torch.tensor([0.5, 0.125, 0.375]))
    logs[0, 1].sum().backward()
    assert actor.heads.bias.grad[2:29].eq(0).all()
    assert actor.heads.bias.grad[30].abs() > 0


@pytest.mark.parametrize("order", ["size-first", "rank-first"])
def test_matched_subtree_masses_and_finite_gradients(order):
    # Includes all-joker plays, a 14-card set, a forced pass and batch padding.
    states = [
        decision((12,) * 12 + (JESTER, JESTER)),
        decision((8, 9, 9, JESTER)),
        decision((11,), (1,)),
    ]
    N = max(len(o.choices) for o in states)
    p = action_paths(states, order, N, "cpu")
    actor = ConditionalActor(8, "matched").double()
    torch.manual_seed(81)
    h = torch.randn(len(states), N, 8, dtype=torch.float64)
    raw = (torch.randn(len(states), N, dtype=torch.float64) * 50).requires_grad_()
    joint = actor(h, raw, p)
    for i, o in enumerate(states):
        n = len(o.choices)
        torch.testing.assert_close(joint[i, :n], raw[i, :n].log_softmax(-1))
    with torch.no_grad():
        actor.heads.weight.normal_()
    joint = actor(h, raw, p)
    for i, o in enumerate(states):
        torch.testing.assert_close(
            joint[i, : len(o.choices)].exp().sum(), raw.new_tensor(1.0)
        )
    joint[:, 0].sum().backward()
    assert raw.grad.isfinite().all()
    assert actor.heads.weight.grad.isfinite().all()


@pytest.mark.parametrize(
    "slots,order",
    [(0, "rank-first"), (0, "size-first"), (8, "size-first"), (8, "rank-first")],
)
def test_matched_initial_policy_ppo_and_roundtrip(slots, order, tmp_path):
    torch.manual_seed(207)
    b = TableAttention(**CONFIG, group_attention=True).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(207)
    m = TableAttention(
        **CONFIG,
        group_attention=not slots,
        learned_slots=slots,
        action_order=order,
        factor_prior="matched",
    ).eval()
    assert torch.equal(rng, torch.get_rng_state())
    o = decision((6, 8, 8, 12, 12, JESTER, JESTER))
    obs = [
        o,
        decision((4, 4, 5), (10,)),
        replace(o, choices=(DECLARE, DECLINE)),
        replace(o, choices=(Action("tax", (6, 8)), Action("tax", (8, 8)))),
    ]
    old, v = b(b._inputs(obs))
    l, w = m(m._inputs(obs))
    torch.testing.assert_close(l.softmax(-1), old.softmax(-1), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(w, v)
    for i in (2, 3):
        torch.testing.assert_close(l[i], old[i])
    paths = collect(m, 89, 4, skip_passes=True)
    steps = [s for p in paths for s in p.steps]
    lp, _, ent = m.evaluate([s.obs for s in steps], [s.action for s in steps])
    torch.testing.assert_close(lp, torch.tensor([s.log_prob for s in steps]))
    assert ent.isfinite().all()
    update_policy(m, torch.optim.Adam(m.parameters(), lr=3e-4), paths, 2)
    assert m.conditional.heads.weight.grad.norm() > 0
    if slots:
        assert m.learned_groups.slots.grad.norm() > 0
        assert m.groups is None
    perm = replace(o, hand=o.hand[::-1], choices=o.choices[::-1])
    logits, val = m(m._inputs([perm]))
    l, w = m(m._inputs(obs))
    torch.testing.assert_close(l[0, : len(o.choices)], logits[0].flip(0))
    torch.testing.assert_close(w[0], val[0])
    torch.testing.assert_close(
        activations(m, [o])["logit"][:, 0], l[0, : len(o.choices)]
    )
    assert l[1, len(obs[1].choices) :].isneginf().all()
    path = tmp_path / "checkpoint.pt"
    torch.save({"attention": m.config, "model": m.state_dict()}, path)
    loaded = load(path)
    torch.testing.assert_close(loaded(loaded._inputs(obs)), (l, w), rtol=0, atol=0)


def test_slot_assignment_competes_over_slots_and_ignores_padding():
    m = TableAttention(**CONFIG, learned_slots=8)
    x = m._inputs([decision(), decision((6, 9, 9, 12, JESTER))])
    memory, mask, _, _ = m._memory(x)
    start = 1 + sum(x[1][:2])
    h = slice(start, start + x[1][2])
    _, weights = m.learned_groups.assign(memory[:, 0], memory[:, h], mask[:, h])
    assert weights.shape == (2, 8, 5)
    torch.testing.assert_close(weights.sum(1), (~mask[:, h]).float())
    torch.testing.assert_close(weights[0, :, 1], weights[0, :, 2])
    assert not weights[0, :, 3:].count_nonzero()
    with pytest.raises(ValueError):
        TableAttention(**CONFIG, learned_slots=8, group_attention=True)


def test_conditional_evaluation_pairs_all_arms(tmp_path):
    args = SimpleNamespace(
        out=tmp_path,
        seed=3,
        scratch_update=20,
        compare_orders=[tmp_path / "A", tmp_path / "B"],
    )
    out, paths = evaluation_paths(args)
    assert out == tmp_path / "paired-00000020"
    assert len(paths) == 8
    assert paths["groups"] == tmp_path / "B/groups-3/update-00000020.pt"
    assert paths["slots-matched"] == tmp_path / "slots-matched-3/update-00000020.pt"


@pytest.mark.parametrize("order", ["rank-first", "size-first"])
def test_perturb_count_head_changes_only_its_conditional(order):
    decisions = [decision((6, 8, 8, 12, 12, 12, JESTER))]
    length = len(decisions[0].choices)
    x = action_paths(decisions, order, length, "cpu")
    actor = ConditionalActor(8, "matched")
    hidden = torch.randn(1, length, 8)
    raw = torch.randn(1, length)
    before = actor.log_conditionals(hidden, raw, x)
    with torch.no_grad():
        actor.heads.bias[16] += 1  # count = 2
    diff = actor.log_conditionals(hidden, raw, x) - before
    k = 2 if order == "rank-first" else 1
    assert diff[..., k].abs().max() > 0.1
    assert diff[..., [j for j in range(4) if j != k]].abs().max() == 0


@pytest.mark.parametrize(
    "features",
    [
        [
            "--gated-actor",
            "read",
            "--learned-slots",
            "8",
            "--action-order",
            "rank-first",
        ],
        ["--group-attention", "--action-order", "rank-first"],
        ["--learned-slots", "8", "--action-order", "rank-first"],
        [
            "--learned-slots",
            "8",
            "--action-order",
            "size-first",
            "--factor-prior",
            "matched",
        ],
    ],
)
def test_conditional_resume_keeps_training_and_league_identical(
    tmp_path, monkeypatch, features
):
    import sys

    from experiments.dalmuti_goals import main

    def run(dir_name, updates):
        path = tmp_path / dir_name
        args = [
            "train",
            "--goals",
            "0",
            "--width",
            "8",
            "--hand-pool",
            "none" if "--gated-actor" in features else "both",
            "--threads",
            "1",
            "--episodes",
            "2",
            "--microbatch",
            "2",
            "--evaluate",
            "1",
            "--snapshot-every",
            "1",
            "--interval",
            "1",
            "--updates",
            str(updates),
            "--out",
            str(path),
            *features,
        ]
        monkeypatch.setattr(sys, "argv", args)
        main()
        return torch.load(path / f"update-{updates:08d}.pt", weights_only=True)

    run("resume", 1)
    resumed = run("resume", 2)
    full = run("whole", 2)
    for k in ("rng", "model", "league", "optimizer"):
        torch.testing.assert_close(resumed[k], full[k], rtol=0, atol=0)


@pytest.mark.parametrize("order", ["rank-first", "size-first"])
def test_initial_evaluation_and_fixed_lead_sizes(tmp_path, order):
    from experiments.dalmuti_size_probe import measure, sizes

    args = SimpleNamespace(
        out=tmp_path,
        seed=1,
        scratch_update=0,
        compare_orders=[tmp_path / "a", tmp_path / "b"],
    )
    _, paths = evaluation_paths(args)
    assert evaluation_arms(args, paths) == ("base", "rank", "size")
    args.scratch_update = 20
    assert evaluation_arms(args, paths) == tuple(paths)

    obs = [decision(), decision((6,)), decision((8, 8, 8, JESTER))]
    length, pairs = sizes(obs)
    # No pairs formed between different joker counts or between different ranks.
    assert len(pairs) == 1 + 3 + 3
    results = []
    for feature in ({"group_attention": True}, {"learned_slots": 8}):
        torch.manual_seed(201)
        model = TableAttention(**CONFIG, **feature, action_order=order).eval()
        probs, stats = measure(model, obs, length, pairs)
        assert stats["p2"] == pytest.approx(
            (probs[0, 2] + probs[2, length[2] >= 2].sum()).item() / 2
        )
        assert stats["p3"] == pytest.approx(probs[2, length[2] >= 3].sum().item())
        assert "p5" not in stats
        results.append(probs)
    torch.testing.assert_close(*results)


def test_live_report_separates_training_from_completed_evaluation(tmp_path):
    import json

    from scripts.dalmuti_standings import summarize, training_counts

    folder = tmp_path / "paired-00000080"
    folder.mkdir()
    for replica in (1, 2):
        rows = [
            {
                "seed": 2**56 + 2**32 + replica * 2**22 + i,
                "players": 4,
                "arms": {"base": {"place": replica + i}},
            }
            for i in range(3 - replica)
        ]
        (folder / f"partial-{replica}-0.json").write_text(json.dumps(rows))
    assert not summarize(folder)
    partial = summarize(folder, (1, 2))
    assert partial[0]["games"] == 2
    assert partial[4]["arms"]["base"]["first"] == 0.5
    assert partial[4]["arms"]["base"]["mean"] == 1.5
    (tmp_path / "rank-1").mkdir()
    (tmp_path / "rank-1/update-00000080.pt").touch()
    (tmp_path / "rank-1.log").write_text('{"update": 90}\n{"update": 100')
    assert training_counts(tmp_path, tmp_path, tmp_path)["rank"] == [900, 0, 0]


def test_rank_first_slots_eval_uses_distinct_files_and_same_capacity(tmp_path):
    args = SimpleNamespace(
        out=tmp_path,
        seed=2,
        scratch_update=80,
        add_f=True,
        compare_orders=(tmp_path / "a", tmp_path / "b"),
    )
    directory, paths = evaluation_paths(args)
    assert directory == tmp_path / "factorial-00000080"
    assert len(paths) == 10
    assert (
        paths["slots-rank-matched"]
        == tmp_path / "slots-rank-matched-2/update-00000080.pt"
    )
    for name in F_ARMS:
        config = conditional_config(name)
        assert config == {
            **conditional_config(name.replace("slots-rank", "slots")),
            "action_order": "rank-first",
        }
        assert config["learned_slots"] == 8
        assert config["factor_prior"] == (
            "matched" if name.endswith("matched") else "balanced"
        )


def test_pairing_f_rejects_changed_deals_and_different_reference_behavior():
    anchor = {
        "place": 2,
        "large": 1,
        "opportunities": 1,
        "common": [[0.5, 1.5, 0.5]],
        "first_value": 2.25,
    }
    old = {
        "seed": 5,
        "players": 6,
        "start": 2,
        "arms": {"base": anchor, "slots": {"place": 1}},
    }
    new = {**old, "arms": {"base": anchor, **{k: {"place": 4} for k in F_ARMS}}}
    merged = append_f(old, new)
    assert merged["arms"]["slots"] == old["arms"]["slots"]
    assert merged["arms"]["slots-rank"]["place"] == 4
    assert "slots-rank" not in old["arms"]
    with pytest.raises(ValueError, match="mismatched"):
        append_f(old, {**new, "seed": 3})
    for field, value in [("place", 4), ("common", []), ("first_value", 3.0)]:
        swapped = {**new, "arms": {**new["arms"], "base": {**anchor, field: value}}}
        with pytest.raises(ValueError, match="did not reproduce"):
            append_f(old, swapped)
