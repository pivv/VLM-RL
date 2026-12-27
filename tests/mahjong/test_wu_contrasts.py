from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_parallel import infer
from experiments.mahjong_wu_compat import response_views
from experiments.mahjong_wu_schedule import TrialSchedule
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wu_contrasts
from vlm_rl.envs.mahjong.policy import MahjongPolicy, encode

from .test_wu_schedule import setup_rows


def proposal(choices, shape=None, safety=None, outcomes=None):
    shape = shape if shape is not None else torch.zeros(1, 14, 6)
    safety = safety if safety is not None else torch.zeros(1, 14, 3)
    outcomes = outcomes if outcomes is not None else torch.zeros(1, 0, 232)
    return wu_contrasts.hints(choices, shape, safety, outcomes, torch.tensor([0]))[
        0
    ].tolist()


def test_pass_all_chis_even_if_red_or_second_mask_word():
    choices = torch.zeros((1, 40, 11), dtype=torch.long)
    choices[0, 0, 0] = 2
    choices[0, [1, 2, 3, 28], 0] = 3
    table = SimpleNamespace(
        choices=[SimpleNamespace(kind="pass" if i == 0 else "chi") for i in range(40)]
    )
    root = cf.Root(1, 2, "chi", (2, 0), table, 12)
    wu_contrasts.expand(root, proposal(choices))
    assert root.actions == (2, 0, 1, 3, 28)


def test_real_chi_choices_skip_interchangeable_copies():
    o = next(
        o
        for o in response_views()
        if len(o.choices) == 4 and o.choices[1].kind == "chi"
    )
    choices = torch.as_tensor(encode(o).choices).unsqueeze(0)
    assert choices[0, :, 0].tolist() == [2, 3, 0, 3]
    root = cf.Root(1, 2, "chi", (0, 1), o, 12)
    wu_contrasts.expand(root, proposal(choices))
    assert root.actions == (0, 1, 3)


def test_tempo_blends_each_gap_with_its_own_frozen_prior():
    class Policy:
        def _inputs(self, obs):
            return obs

        def __call__(self, obs, *, action_values):
            assert len(obs) == 1 and action_values
            return torch.zeros(1, 3), None, torch.tensor([[0.5, 0.25, 1.0]])

    obs = object()
    path = SimpleNamespace(steps=[SimpleNamespace(obs=obs)])
    pair = cf.Comparison(0, 1, 6000, additional=(cf.Comparison(0, 2, -4000),))
    labels = {("branch", id(obs)): pair}
    cf.review_before(Policy(), [path], labels, tempo_gain=0.25, scale=8000)
    targets = labels["branch", id(obs)].contrasts()
    assert [(c.gap, c.q_target_gap) for c in targets] == [(6000, 0), (-4000, 2000)]


def test_discard_contrasts_use_public_evidence_and_do_not_expand_riichi():
    choices = torch.zeros((1, 6, 11), dtype=torch.long)
    choices[0, :, 0] = 1
    choices[0, :, 2] = torch.arange(1, 7)
    choices[0, 5, 1] = 1
    table = SimpleNamespace(
        choices=[
            SimpleNamespace(kind="riichi" if i == 5 else "discard", tiles=[4 * i])
            for i in range(6)
        ]
    )
    baseline = cf.Root(1, 2, "discard", (0, 1), table, 12)
    shape = torch.zeros(1, 14, 6)
    shape[0, 2, 4] = 3 / 32
    safety = torch.zeros(1, 14, 3)
    safety[0, 3, 0] = 1
    outcomes = torch.zeros(1, 1, 232)
    outcomes[0, 0, [0, 3, 22, 23]] = torch.tensor([5.0, 1.0, 1.0, 8000.0])
    for features, want in [
        ({}, None),
        ({"shape": shape}, 2),
        ({"safety": safety}, 3),
        ({"outcomes": outcomes}, 4),
    ]:
        root = replace(baseline)
        hint = proposal(choices, **features)
        wu_contrasts.expand(root, hint)
        assert root.actions == ((0, 1) if want is None else (0, 1, want))
        locked = replace(baseline, actions=(0, 5))
        wu_contrasts.expand(locked, hint)
        assert locked.actions == (0, 5)


def test_mixed_actions_reuse_anchor_across_walls():
    engine, tables = setup_rows(14)
    roots = [
        cf.Root(10, 1, "chi", (0, 2, 1, 3), tables[0, None], 1),
        cf.Root(12, 2, "discard", (0, 1, 2), tables[1, None], 2),
    ]
    it = iter(tables.values())
    lanes = [
        (i, j, k, next(it), None)
        for i, r in enumerate(roots)
        for j in range(2)
        for k in range(len(r.actions))
    ]
    run = TrialSchedule(engine, lanes, roots, lambda *_: None)
    assert run.arm_jobs(roots)[:, 3].tolist() == [0, 2, 1, 3] * 2 + [0, 1, 2] * 2
    engine.states[run.slot, 4 + run.seats] = 250 + torch.arange(
        14, dtype=engine.states.dtype
    )
    _, gaps = run.outcomes(None, False, None, 2, Counter())
    assert gaps == [[100, 100], [200, 200], [300, 300], [100, 100], [200, 200]]


def test_wide_pair_deltas_match_separate_frozen_rollouts():
    torch.manual_seed(208)
    table = Table((), 1222, 169)
    policy = MahjongPolicy(16, 1).eval()
    root = cf.Root(1222, 1, "discard", (0, 1, 2), table, 99)

    def settle(actions):
        targets, counts = {}, Counter()
        cf.evaluate(
            [replace(root, actions=actions)],
            2,
            lambda *_: policy,
            infer,
            targets,
            counts,
            paired_walls=True,
        )
        return targets["branch", 1], counts

    combined, counts = settle(root.actions)
    assert counts["branch_rollouts"] == 6 and counts["branch_pairs"] == 1
    assert counts["branch_wide_roots"] == 1 and counts["branch_extra_actions"] == 1
    for actual in combined.contrasts():
        single, _ = settle((0, actual.alternative))
        assert replace(actual, additional=()) == single


def test_losses_average_per_decision_including_ties_and_temporal_targets():
    base = cf.Comparison(0, 1, 6000, q_target_gap=3000)
    more = cf.Comparison(0, 2, -4000, q_target_gap=-2000)
    pair = replace(base, additional=(more,))
    values = torch.tensor([[1.0, 2.0, 4.0], [-torch.inf, 3.0, 4.0]], requires_grad=True)
    table, n = cf._pack_comparisons([(0, pair)], 2, values.device)
    assert n == 1
    for loss in (cf.preference_sum, lambda x, c: cf.q_gap_sum(x, c, scale=8000)):
        actual = loss(values, table)
        expected = (loss(values, [base, None]) + loss(values, [more, None])) / 2
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, loss(values, [pair, None]))
        (grad,) = torch.autograd.grad(actual, values)
        assert grad.isfinite().all() and not grad[1].any() and grad[0, 2] != 0
